"""ADR-139 D-4: a workflow plan is refused when the dispatch would refuse its
run for the project's GPU-hour budget, and the budget check counts what the
step lane's ledger writes charge.

- The plan route makes the dispatch's own advisory check
  (``grant_admission.check_service_run_budget``) for a run on the platform
  login's HPC lane, with the dispatch's typed answers. It admits nothing: the
  commit is checked again at the dispatch, which still answers a repeated
  commit from the run it already started.
- A step that does not run on the HPC lane writes no ledger row and is not
  counted.
- A step with typed resources is priced for its whole allocation, on the
  partition the topology lane takes, and every node of an exclusive
  partition is reserved by the binding write too.
- A step is counted once for each attempt its retry policy allows: a retry
  is a new allocation. The plan and the dispatch count the same.

Nothing here reaches a cluster.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from test_gated_trigger import _audit_sink
from test_hpc_user_work_workflows import (  # noqa: F401 — fixtures
    LISTED,
    _service_pricing_site,
    hpc,
)
from test_workflow_plans import CODE, _commit, _h, wf  # noqa: F401 — fixture
from umrs.hpc_accounts import usage_ledger as ul
from umrs.orchestrator.site_config import PartitionProfile
from umrs.server import grant_admission, intent_proposal
from umrs.server.step_executor import EXECUTOR_TOPOLOGY_METADATA_KEY
from umrs.server.step_ledger import LEDGER_METADATA_KEY, service_pending
from umrs.shared import hpc_user_work_access as access

OVER = (403, "hpcaccess.budget_exceeded")
INVALID = (422, "hpcaccess.intent_invalid")
WIDE = {"node_count": 2, "gpus_per_node": 4}
#: A platform step: its module is not in the workflow's source tree.
TEMPLATE = {
    "name": "t1",
    "entrypoint": "umrs.pipeline_sdk.none:Publish",
    "timeout_seconds": 1800,
    "routing_hints": {"gpu": True},
}


@pytest.fixture
def priced(hpc, monkeypatch):  # noqa: F811 — the HPC lane tests' fixture
    """The HPC lane open for ``proj-listed`` on a site that can price a
    service job: step s1 asks one GPU for 1800 s, half a GPU hour."""
    monkeypatch.setattr(access, "current_site", _service_pricing_site)
    return hpc


def _cap(hours: float) -> None:
    ul.get_usage_ledger().tables["budgets"][LISTED] = hours


def _plan(client: Any) -> Any:
    return client.post(
        "/umrs/workflows/relax/plan",
        json={"parameters": {"steps": 3}},
        headers=_h(project=LISTED),
    )


def _code(response: Any) -> tuple[int, str | None]:
    return response.status_code, response.headers.get(CODE)


def _rewrite(tmp_path: Any, change: Any) -> None:
    """The registered workflow's document on disk, with *change* applied."""
    path = tmp_path / "relax" / "workflow.json"
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


# ── the plan route ────────────────────────────────────────────────────────


def test_a_plan_of_an_over_budget_project_is_refused_as_the_dispatch_does(priced):
    client, store, _ = priced
    _cap(0.4)
    r = _plan(client)
    assert (_code(r), store.jobs) == (OVER, {})
    assert "budget" in r.json()["detail"]


def test_a_capped_project_without_a_pricing_context_fails_closed_when_planned(hpc):  # noqa: F811
    client, store, _ = hpc
    _cap(0.4)
    assert _code(_plan(client)) == (503, "hpcaccess.ledger_unavailable")


def test_an_uncapped_project_and_one_under_budget_are_planned_as_before(priced):
    client, _store, _ = priced
    uncapped = _plan(client)
    _cap(10)
    under = _plan(client)
    assert (uncapped.status_code, under.status_code) == (200, 200), under.text
    assert under.json()["max_gpu_hours"] == uncapped.json()["max_gpu_hours"]


def test_a_run_off_the_hpc_lane_is_planned_without_a_budget_check(priced, monkeypatch):
    client, _store, tmp_path = priced
    (tmp_path / "relax" / "m.py").unlink()  # platform code only: in-process
    _cap(0.01)

    def forbidden(*_args: Any) -> None:
        raise AssertionError("a run off the HPC lane is not checked")

    monkeypatch.setattr(grant_admission, "check_service_run_budget", forbidden)
    assert _plan(client).status_code == 200


def test_resources_no_partition_gives_are_a_typed_plan_refusal(priced, monkeypatch):
    """The check raises an invalid-intent error outside its own handling."""
    client, _store, tmp_path = priced
    hints = {"gpu": True, "gpu_count": 64}
    _rewrite(tmp_path, lambda doc: doc["steps"][0].update(routing_hints=hints))
    _cap(10)
    sink = _audit_sink(monkeypatch)
    r = _plan(client)
    assert _code(r) == INVALID
    assert "64 GPUs" in r.json()["detail"]
    (event,) = sink.events()
    found = (event["details"]["reason"], event["details"]["stage"])
    assert found == ("intent_invalid", "plan")


def test_the_dispatch_answers_the_same_typed_refusal_as_the_plan(priced, monkeypatch):
    """It was a 500 without a code: the admission caught only the budget's
    own two refusals."""
    client, store, tmp_path = priced
    hints = {"gpu": True, "gpu_count": 64}
    _rewrite(tmp_path, lambda doc: doc["steps"][0].update(routing_hints=hints))
    _cap(10)
    sink = _audit_sink(monkeypatch)
    r = client.post(
        "/umrs/workflows/relax/trigger",
        json={"parameters": {}},
        headers=_h(project=LISTED),
    )
    assert (_code(r), store.jobs) == (INVALID, {})
    (event,) = sink.events()
    found = (event["details"]["reason"], event["details"]["stage"])
    assert found == ("intent_invalid", "run")


def test_a_budget_refusal_of_a_plan_writes_no_step_refusal_event(priced, monkeypatch):
    """As at the dispatch: that stream is for lane, image and HPC-identity
    refusals."""
    client, _store, _ = priced
    _cap(0.4)
    sink = _audit_sink(monkeypatch)
    assert (_code(_plan(client)), sink.events()) == (OVER, [])


def test_every_chunk_of_a_chunked_selection_is_counted_when_planned(priced, monkeypatch):
    """One run of half a GPU hour fits a cap of one hour; three do not."""
    from umrs.api import workflow_selection

    client, _store, _ = priced
    _cap(1.0)
    once = _plan(client)
    manifest = {"digest": "d" * 64, "chunks": [1, 1, 1], "items": []}
    monkeypatch.setattr(workflow_selection, "frozen_manifest", lambda *_a, **_k: manifest)
    thrice = _plan(client)
    assert (once.status_code, _code(thrice)) == (200, OVER)
    assert "1.50" in thrice.json()["detail"]


def test_a_plan_under_the_callers_own_account_is_not_checked_here(priced, monkeypatch):
    """Its budget is checked from the signed intent or the grant."""
    from umrs.server import hpc_user_work

    client, _store, _ = priced
    _cap(0.01)
    own = SimpleNamespace(mode="user_account", site="cluster-a", login="alice")
    monkeypatch.setattr(hpc_user_work, "workflow_user_work_identity", lambda *_a, **_k: own)
    monkeypatch.setattr(hpc_user_work, "is_user_account", lambda _identity: True)
    monkeypatch.setattr(grant_admission, "covering_grant_id", lambda *_a: None)

    def forbidden(*_args: Any) -> None:
        raise AssertionError("an own-account plan is not checked by the service budget")

    monkeypatch.setattr(grant_admission, "check_service_run_budget", forbidden)
    r = _plan(client)
    assert (r.status_code, r.json().get("requires_intent")) == (200, True), r.text


def test_an_unreadable_ledger_fails_closed_when_planned_even_uncapped(priced, monkeypatch):
    client, _store, _ = priced

    def broken(_project: str) -> float:
        raise RuntimeError("database is down")

    monkeypatch.setattr(ul.get_usage_ledger(), "max_gpu_hours", broken)
    assert _code(_plan(client)) == (503, "hpcaccess.ledger_unavailable")


# ── the commit: checked at the dispatch, replay kept ──────────────────────


def test_a_budget_that_ran_out_after_the_plan_refuses_the_commit(priced):
    client, store, _ = priced
    _cap(10)
    plan = _plan(client).json()
    _cap(0.4)
    r = _commit(client, plan, project=LISTED)
    assert (_code(r), store.jobs) == (OVER, {})


def test_a_repeated_commit_answers_its_run_after_the_budget_ran_out(priced):
    client, store, _ = priced
    _cap(10)
    plan = _plan(client).json()
    first = _commit(client, plan, project=LISTED)
    _cap(0.4)
    again = _commit(client, plan, project=LISTED)
    assert (first.status_code, again.status_code) == (200, 200), again.text
    assert again.json()["execution_id"] == first.json()["execution_id"]
    assert len(store.jobs) == 1


# ── what the check counts ─────────────────────────────────────────────────


def test_a_platform_step_off_the_hpc_lane_is_not_counted_as_gpu_work(priced):
    """Uploaded code goes to Slurm, the platform step stays in the server's
    process and writes no ledger row: one GPU step of 0.5 h, not two."""
    client, _store, tmp_path = priced
    _rewrite(tmp_path, lambda doc: doc["steps"].append(TEMPLATE))
    _cap(0.6)
    r = _plan(client)
    assert r.status_code == 200, r.text
    lanes = {step["name"]: step["lane"] for step in r.json()["steps"]}
    assert (lanes["s1"], lanes["t1"]) == ("slurm", "inproc")


def test_a_platform_step_on_the_slurm_lane_is_still_counted(priced):
    client, _store, tmp_path = priced
    (tmp_path / "relax" / "m.py").unlink()  # platform code only
    _rewrite(tmp_path, lambda doc: doc.update(execution_mode="slurm"))
    _cap(0.4)
    assert _code(_plan(client)) == OVER


def _two_partition_site() -> Any:
    """``small`` cannot run a step of two nodes; ``big`` can, and is
    allocated by whole nodes of four GPUs."""
    site = _service_pricing_site()
    site.step_executor.partition = "small,big"
    site.partition_profiles = {
        "small": PartitionProfile(gpus=4),
        "big": PartitionProfile(
            gpus=4,
            exclusive=True,
            step_max_nodes=2,
            step_launchers=["srun"],
            step_parallelism=["mpi"],
            step_rank_network="host",
        ),
    }
    return site


def test_a_typed_step_is_priced_for_its_whole_allocation_when_planned(priced, monkeypatch):
    """Two nodes on ``big``, the partition that can run them. It gives whole
    nodes of four GPUs, so a step asking two per node holds eight for
    1800 s: four GPU hours. One GPU, as before, was half an hour; ``small``,
    which cannot run it, would have priced the four it asks for (two hours)."""
    client, _store, tmp_path = priced
    monkeypatch.setattr(access, "current_site", _two_partition_site)
    pair = {"node_count": 2, "gpus_per_node": 2}
    _rewrite(tmp_path, lambda doc: doc["steps"][0].update(resources=pair))
    _cap(3.0)
    r = _plan(client)
    assert _code(r) == OVER
    assert "this 4.00" in r.json()["detail"]


def test_a_typed_step_no_partition_can_run_is_priced_on_the_first_candidate(priced):
    """The site's one partition has no profile, so it cannot give four GPUs
    per node and the step lane would refuse the step. The budget check does
    not name that refusal: it prices the eight GPUs asked for on the first
    candidate (four GPU hours), and the budget refuses the plan."""
    client, _store, tmp_path = priced
    _rewrite(tmp_path, lambda doc: doc["steps"][0].update(resources=WIDE))
    _cap(1.0)
    r = _plan(client)
    assert _code(r) == OVER
    assert "this 4.00" in r.json()["detail"]


def _request(monkeypatch, tmp_path: Any, steps: list[dict[str, Any]]) -> Any:
    monkeypatch.setattr(access, "current_site", _two_partition_site)
    target = SimpleNamespace(
        entry={}, workflow_json={"steps": steps}, source_path=str(tmp_path / "relax")
    )
    identity = SimpleNamespace(login="operator", slurm_account="acct")
    run = {"workflow": "relax", "version": "1.0", "project": LISTED, "principal": "a"}
    return grant_admission._proposal_request(target, identity, run, {}, None, service_pricing=True)


def test_a_typed_step_is_priced_on_the_partition_the_topology_lane_takes(priced, monkeypatch):
    _client, _store, tmp_path = priced
    typed = {"name": "s1", "entrypoint": "m:S1", "timeout_seconds": 1800}
    req = _request(monkeypatch, tmp_path, [{**typed, "resources": WIDE}, TEMPLATE])
    (row,) = intent_proposal.resource_estimates(req)
    found = (row["partition"], row["cpus"], row["gpus"], row["nodes"], row["time"])
    assert found == ("big", 2, 8, 2, 1800)
    body = {"project": LISTED, "steps": [row]}
    assert grant_admission.run_estimate_seconds(body, req.profile) == 8 * 1800


def test_the_dispatch_check_does_not_count_a_step_off_the_hpc_lane(priced, monkeypatch):
    """One uploaded GPU step of 0.5 h fits a cap of 0.6 h; the platform step
    beside it runs in the server's process and reserves nothing."""
    _client, _store, tmp_path = priced
    step = {"name": "s1", "entrypoint": "m:S1", "timeout_seconds": 1800}
    steps = [{**step, "routing_hints": {"gpu": True}}, TEMPLATE]
    req = _request(monkeypatch, tmp_path, steps)
    monkeypatch.setattr(grant_admission, "_proposal_request", lambda *_a, **_k: req)
    _cap(0.6)
    run = {"project": LISTED}
    assert grant_admission.check_service_run_budget(None, None, run, {}) is None
    _cap(0.4)
    with pytest.raises(ul.BudgetExceeded):
        grant_admission.check_service_run_budget(None, None, run, {})


# ── retries: every attempt is a new allocation ────────────────────────────


def _retry_s1(tmp_path: Any, retries: int) -> None:
    """Step s1 (one GPU for 1800 s, half a GPU hour) may be retried."""
    _rewrite(tmp_path, lambda doc: doc["steps"][0].update(max_retries=retries))


def _trigger(client: Any) -> Any:
    return client.post(
        "/umrs/workflows/relax/trigger",
        json={"parameters": {"steps": 3}},
        headers=_h(project=LISTED),
    )


def test_a_step_whose_attempts_exceed_the_budget_is_refused_when_planned(priced):
    """One pass of half a GPU hour fits a cap of one hour; the three
    attempts the step's policy allows are an hour and a half."""
    client, store, tmp_path = priced
    _cap(1.0)
    once = _plan(client)
    _retry_s1(tmp_path, 2)
    r = _plan(client)
    assert (once.status_code, _code(r), store.jobs) == (200, OVER, {})
    assert "this 1.50" in r.json()["detail"]


def test_the_plan_and_the_dispatch_count_the_same_attempts(priced):
    """Both make one check over the same rows: what the plan refuses the
    trigger refuses, and what the plan admits the trigger starts."""
    client, store, tmp_path = priced
    _retry_s1(tmp_path, 2)
    _cap(1.4)
    refused = (_code(_plan(client)), _code(_trigger(client)), len(store.jobs))
    _cap(1.5)
    plan = _plan(client)
    admitted = (plan.status_code, _trigger(client).status_code, len(store.jobs))
    assert (refused, admitted) == ((OVER, OVER, 0), (200, 200, 1))
    assert plan.json()["steps"][0]["attempts"] == 3  # the quote names the multiplier


def test_a_plan_that_counted_its_retries_commits(priced):
    client, store, tmp_path = priced
    _retry_s1(tmp_path, 2)
    _cap(1.5)
    r = _commit(client, _plan(client).json(), project=LISTED)
    assert (r.status_code, len(store.jobs)) == (200, 1), r.text


def _priced_rows(monkeypatch, tmp_path: Any, extra: dict[str, Any]) -> tuple[int, int]:
    """(attempts of the one row, the run's K4 GPU seconds) for step s1."""
    step = {"name": "s1", "entrypoint": "m:S1", "timeout_seconds": 1800}
    steps = [{**step, "routing_hints": {"gpu": True}, **extra}]
    req = _request(monkeypatch, tmp_path, steps)
    (row,) = intent_proposal.resource_estimates(req)
    body = {"project": LISTED, "steps": [row]}
    return row["attempts"], grant_admission.run_estimate_seconds(body, req.profile)


def test_a_step_without_retries_is_priced_once_and_a_retried_one_per_attempt(priced, monkeypatch):
    _client, _store, tmp_path = priced
    found = (
        _priced_rows(monkeypatch, tmp_path, {}),
        _priced_rows(monkeypatch, tmp_path, {"max_retries": 2}),
    )
    assert found == ((1, 1800), (3, 3 * 1800))


def test_a_row_without_attempts_is_priced_once(priced, monkeypatch):
    """A signed intent's or a grant's step has no such key."""
    _client, _store, tmp_path = priced
    step = {"name": "s1", "entrypoint": "m:S1", "timeout_seconds": 1800}
    req = _request(monkeypatch, tmp_path, [{**step, "routing_hints": {"gpu": True}}])
    (row,) = intent_proposal.resource_estimates(req)
    row.pop("attempts")
    body = {"project": LISTED, "steps": [row]}
    assert grant_admission.run_estimate_seconds(body, req.profile) == 1800


def test_the_attempts_of_a_step_are_one_more_than_its_retries():
    from umrs.workflow_plans import step_attempts

    gate = {"gate": True, "max_retries": 5}
    found = (step_attempts({}), step_attempts({"max_retries": 2}), step_attempts(gate))
    assert found == (1, 3, 1)


def _refused_quote(*_args: Any) -> Any:
    from umrs.workflow_plans import WorkflowQuote

    return WorkflowQuote(None, None, None, (), "no lane")


def _unreadable_quote(*_args: Any) -> Any:
    raise ValueError("an endpoint policy the run handler refuses by name")


@pytest.mark.parametrize("quote", [_refused_quote, _unreadable_quote])
def test_without_a_quote_the_dispatch_check_counts_every_step(priced, monkeypatch, quote):
    """The lanes are unknown, so the platform step is counted with the
    uploaded one, as before: one GPU hour against a cap of 0.6."""
    from umrs import workflow_plans

    _client, _store, tmp_path = priced
    step = {"name": "s1", "entrypoint": "m:S1", "timeout_seconds": 1800}
    steps = [{**step, "routing_hints": {"gpu": True}}, TEMPLATE]
    req = _request(monkeypatch, tmp_path, steps)
    monkeypatch.setattr(grant_admission, "_proposal_request", lambda *_a, **_k: req)
    monkeypatch.setattr(workflow_plans, "quote_workflow", quote)
    _cap(0.6)
    with pytest.raises(ul.BudgetExceeded, match="this 1.00"):
        grant_admission.check_service_run_budget(None, None, {"project": LISTED}, {})


def test_an_untyped_step_is_priced_as_before(priced, monkeypatch):
    _client, _store, tmp_path = priced
    step = {"name": "s1", "entrypoint": "m:S1", "routing_hints": {"gpu": True}}
    req = _request(monkeypatch, tmp_path, [step])
    (row,) = intent_proposal.resource_estimates(req)
    assert (row["partition"], row["gpus"], "nodes" in row) == ("small", 1, False)


# ── the binding write of a step of several nodes ──────────────────────────


def _pending_gpus(topology: dict[str, Any] | None, cpus: int, gpus: int) -> int:
    """The GPUs the ledger reserves for one attempt on an exclusive
    partition whose nodes have four."""
    ledger = ul.InMemoryUsageLedger()
    ul.set_usage_ledger(ledger)
    metadata: dict[str, Any] = {LEDGER_METADATA_KEY: {"person": "alice", "project_id": "p1"}}
    if topology is not None:
        metadata[EXECUTOR_TOPOLOGY_METADATA_KEY] = topology
    job = SimpleNamespace(
        run_id="wf-wide",
        step="s1",
        attempt=1,
        dispatch_id="d",
        job_name="job",
        site_login="operator",
        slurm_account="acct",
    )
    profile = SimpleNamespace(exclusive=True, gpus=4, gres="")
    service_pending(job, SimpleNamespace(metadata=metadata), cpus, gpus, 60, partition=profile)
    (row,) = ledger.tables["rows"]
    return int(row["alloc_gpus"])


def test_a_step_of_two_exclusive_nodes_reserves_both(monkeypatch):
    monkeypatch.setattr(access, "current_site", lambda: None)
    assert (_pending_gpus(WIDE, 2, 8), _pending_gpus(None, 1, 1)) == (8, 4)


def test_one_node_and_a_shared_partition_keep_their_price():
    from umrs.server.step_ledger import whole_allocation

    whole = {"exclusive": True, "max_cpus": 8, "max_gpus": 4}
    shared = {"exclusive": False}
    found = (
        whole_allocation(whole, 1),
        whole_allocation(shared, 3),
        whole_allocation(whole, 3),
    )
    assert found == (whole, shared, {"exclusive": True, "max_cpus": 24, "max_gpus": 12})


def test_without_a_quote_the_retries_are_still_counted(priced, monkeypatch):
    """Two attempts of the uploaded step and one of the platform step, half
    a GPU hour each."""
    from umrs import workflow_plans

    _client, _store, tmp_path = priced
    step = {"name": "s1", "entrypoint": "m:S1", "timeout_seconds": 1800}
    steps = [{**step, "routing_hints": {"gpu": True}, "max_retries": 1}, TEMPLATE]
    req = _request(monkeypatch, tmp_path, steps)
    monkeypatch.setattr(grant_admission, "_proposal_request", lambda *_a, **_k: req)
    monkeypatch.setattr(workflow_plans, "quote_workflow", _refused_quote)
    _cap(0.6)
    with pytest.raises(ul.BudgetExceeded, match="this 1.50"):
        grant_admission.check_service_run_budget(None, None, {"project": LISTED}, {})


def test_every_chunk_and_every_attempt_are_priced_together(priced, monkeypatch):
    """Three chunks, three attempts of half a GPU hour each: four and a half."""
    from umrs.api import workflow_selection

    client, _store, tmp_path = priced
    _retry_s1(tmp_path, 2)
    manifest = {"digest": "d" * 64, "chunks": [1, 1, 1], "items": []}
    monkeypatch.setattr(workflow_selection, "frozen_manifest", lambda *_a, **_k: manifest)
    _cap(4.4)
    over = _plan(client)
    _cap(4.5)
    fits = _plan(client)
    assert (_code(over), fits.status_code) == (OVER, 200), fits.text
    assert "this 4.50" in over.json()["detail"]


@pytest.mark.parametrize("attempts", [-1, 0, "x", "3", True, 2.9, None, [1]])
def test_a_malformed_attempts_value_prices_the_step_once(priced, monkeypatch, attempts):
    """Never at nothing, at less than nothing, and never a crash."""
    _client, _store, tmp_path = priced
    step = {"name": "s1", "entrypoint": "m:S1", "timeout_seconds": 1800}
    req = _request(monkeypatch, tmp_path, [{**step, "routing_hints": {"gpu": True}}])
    (row,) = intent_proposal.resource_estimates(req)
    body = {"project": LISTED, "steps": [{**row, "attempts": attempts}]}
    assert grant_admission.run_estimate_seconds(body, req.profile) == 1800
