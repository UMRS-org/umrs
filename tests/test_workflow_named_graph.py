"""Knowledge-sharing plan K5: a workflow run names the graph of its outputs.

The graph is checked when the run is accepted (trigger, plan, commit), is
part of what a plan signs, and is checked again by the jobs that write.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from test_selection_verify import OLD, _kinds, _verified, lane  # noqa: F401 (a fixture)
from test_workflow_plans import _commit, _h, _Store, wf  # noqa: F401 (a fixture)
from test_workflow_selection import (
    SHA_A,
    _ref,
    routes,  # noqa: F401 (a fixture)
    world,  # noqa: F401 (a fixture)
)
from test_workflow_selection import _commit as _sel_commit
from test_workflow_selection import _post as _sel_post
from umrs.jobs.models import JobType
from umrs.knowledge import run_graph
from umrs.knowledge.graph_registry import KnowledgeGraphMeta
from umrs.server.job_tracking_handler import DurableJobCommandBackend
from umrs.server.workflow_registry_handler import handle_workflow_command

CODE = "x-platform-error-code"
_RELAX = "/umrs/workflows/relax"


def _meta(graph_id: str, **fields: Any) -> KnowledgeGraphMeta:
    return KnowledgeGraphMeta(graph_id, **{"name": graph_id, "project_id": "proj-a", **fields})


@pytest.fixture
def graphs(monkeypatch) -> dict[str, KnowledgeGraphMeta]:
    """The registry, by graph id. A lookup takes an id or a name."""
    rows = [
        _meta("g-own", name="Results"),
        _meta("g-old", status="archived"),
        _meta("g-mine", project_id=None, kind="user", owner_id="alice"),
        _meta("g-bobs", project_id=None, kind="user", owner_id="bob"),
        _meta("g-other", name="Secret", project_id="proj-b"),
        _meta("g-system", project_id=None, kind="system"),
    ]
    made = {row.graph_id: row for row in rows}

    def candidates(_store: Any, ref: str) -> list[KnowledgeGraphMeta]:
        return [g for g in made.values() if ref in (g.graph_id, g.name)]

    monkeypatch.setattr(run_graph.GraphRegistryStore, "graph_candidates", candidates)
    monkeypatch.setattr(
        "umrs.shared.hpc_user_work_access.user_is_admin", lambda user: user == "root"
    )
    monkeypatch.delenv("UMRS_PROJECT_MEMBERSHIP", raising=False)
    return made


def _post(client: Any, route: str, graph_id: Any = None, **who: str) -> Any:
    body = {"parameters": {"steps": 3}}
    if graph_id is not None:
        body["graph_id"] = graph_id
    return client.post(f"{_RELAX}/{route}", json=body, headers=_h(**who))


def _specs(store: _Store) -> list[dict[str, Any]]:
    return [job.spec for job in store.jobs.values()]


@pytest.mark.parametrize("named", ["g-own", "Results"])
def test_a_trigger_records_the_id_of_the_graph_it_names(wf, graphs, named):  # noqa: F811
    client, store, _ = wf
    answer = _post(client, "trigger", named)
    assert answer.status_code == 200, answer.text
    assert [spec["graph_id"] for spec in _specs(store)] == ["g-own"]


def test_a_run_that_names_no_graph_has_the_spec_of_before(wf, graphs):  # noqa: F811
    client, store, _ = wf
    assert _post(client, "trigger").status_code == 200
    assert "graph_id" not in _specs(store)[0]


def test_a_personal_graph_takes_its_owners_run(wf, graphs):  # noqa: F811
    client, store, _ = wf
    assert _post(client, "trigger", "g-mine").status_code == 200
    assert _specs(store)[0]["graph_id"] == "g-mine"


@pytest.mark.parametrize("route", ["trigger", "plan"])
@pytest.mark.parametrize("user", ["alice", "root"])
def test_a_foreign_graph_reads_as_one_that_does_not_exist(wf, graphs, route, user):  # noqa: F811
    """An admin too: the outputs belong to the run's own project."""
    client, store, tmp_path = wf
    answers = []
    for named in ("g-other", "g-absent"):
        found = _as_owner(client, route, named, user, tmp_path)
        answers.append((found.status_code, found.headers[CODE], found.text.replace(named, "X")))
    assert answers[0] == answers[1]
    assert answers[0][:2] == (400, "workflows.unknown_graph")
    assert store.jobs == {}


def _as_owner(client: Any, route: str, named: str, user: str, tmp_path: Any) -> Any:
    from umrs.server.workflow_registry_handler import register_workflow

    register_workflow(
        workflow_name="relax",
        version="1.0",
        user_id=user,
        source_path=str(tmp_path / "relax"),
        workflow_json=json.loads((tmp_path / "relax" / "workflow.json").read_text()),
        scope="user",
    )
    return _post(client, route, named, user=user)


@pytest.mark.parametrize(
    ("named", "code"),
    [
        ("g-bobs", "unknown_graph"),
        ("g-system", "unknown_graph"),
        ("Secret", "unknown_graph"),
        ("g-old", "graph_not_active"),
    ],
)
def test_a_graph_the_person_may_not_write_is_refused(wf, graphs, named, code):  # noqa: F811
    client, store, _ = wf
    answer = _post(client, "trigger", named)
    assert (answer.status_code, answer.headers[CODE]) == (400, f"workflows.{code}")
    assert store.jobs == {}


def test_an_unreadable_registry_refuses_without_the_database_text(
    wf,  # noqa: F811
    graphs,
    monkeypatch,
):
    def broken(*_a: Any) -> Any:
        raise RuntimeError("password authentication failed")

    monkeypatch.setattr(run_graph.GraphRegistryStore, "graph_candidates", broken)
    answer = _post(wf[0], "trigger", "g-own")
    assert (answer.status_code, answer.headers[CODE]) == (503, "workflows.graph_unavailable")
    assert "password" not in answer.text


def test_a_plan_signs_the_graph_and_the_commit_runs_with_it(wf, graphs):  # noqa: F811
    client, store, _ = wf
    plan = _post(client, "plan", "Results").json()
    assert plan["signed"]["graph_id"] == "g-own"
    other = {**plan, "signed": {**plan["signed"], "graph_id": "g-mine"}}
    assert _commit(client, other).headers[CODE] == "workflows.plan_invalid"
    assert _commit(client, plan).status_code == 200
    assert _commit(client, plan).json()["existing_run"] is True
    assert [spec["graph_id"] for spec in _specs(store)] == ["g-own"]


def test_two_plans_for_two_graphs_are_two_runs(wf, graphs, monkeypatch):  # noqa: F811
    """The plan id is the run's idempotency key."""
    client, store, _ = wf
    monkeypatch.setattr(
        "umrs.workflow_plans.expires_at_iso", lambda _now, **_more: "2999-01-01T00:00:00Z"
    )
    plans = [_post(client, "plan", named).json() for named in ("g-own", "g-mine", None)]
    assert len({plan["plan_id"] for plan in plans}) == 3
    assert [_commit(client, plan).status_code for plan in plans] == [200] * 3
    assert len(store.jobs) == 3


def test_a_commit_checks_the_graph_again(wf, graphs):  # noqa: F811
    client, store, _ = wf
    plan = _post(client, "plan", "g-own").json()
    graphs["g-own"] = _meta("g-own", project_id="proj-b")
    assert _commit(client, plan).headers[CODE] == "workflows.unknown_graph"
    assert store.jobs == {}


def test_a_repeated_commit_answers_its_run_whatever_became_of_the_graph(wf, graphs):  # noqa: F811
    client, store, _ = wf
    plan = _post(client, "plan", "g-own").json()
    assert _commit(client, plan).status_code == 200
    for lost in ({"status": "archived"}, {"project_id": "proj-b"}):
        graphs["g-own"] = _meta("g-own", **lost)
        again = _commit(client, plan)
        assert (again.status_code, again.json().get("existing_run")) == (200, True), again.text
    assert len(store.jobs) == 1


@pytest.mark.parametrize("other", [{"user_id": "bob"}, {"graph": "g-mine"}])
def test_another_run_behind_the_plan_id_does_not_skip_the_check(wf, graphs, other):  # noqa: F811
    client, store, _ = wf
    plan = _post(client, "plan", "g-own").json()
    assert _commit(client, plan).status_code == 200
    (job,) = store.jobs.values()
    job.user_id = other.get("user_id", job.user_id)
    job.spec["graph_id"] = other.get("graph", "g-own")
    graphs["g-own"] = _meta("g-own", status="archived")
    assert _commit(client, plan).headers[CODE] == "workflows.graph_not_active"


def test_a_zmq_run_may_not_name_a_graph(wf, graphs):  # noqa: F811
    _, store, _ = wf
    payload = {
        "workflow_name": "relax",
        "params": {"project_id": "proj-a"},
        "graph_id": "g-own",
        "_identity_verified": True,
    }
    answer = handle_workflow_command(
        "RUN_WORKFLOW", "alice", json.dumps(payload), job_backend=DurableJobCommandBackend(store)
    )
    assert json.loads(answer)["code"] == "workflows.graph_not_supported"
    assert store.jobs == {}


def test_a_run_without_a_job_store_may_not_name_a_graph():
    with pytest.raises(run_graph.RunGraphRefused) as refused:
        run_graph.admitted_run_graph(None, "g-own", user_id="alice", project_id="proj-a")
    assert refused.value.code == "workflows.graph_not_supported"


def test_a_run_definition_may_not_name_a_graph(wf):  # noqa: F811
    body = {"name": "nightly", "workflow_name": "relax", "graph_id": "g-own"}
    answer = wf[0].put("/umrs/workflows/run-definitions", json=body, headers=_h())
    assert (answer.status_code, answer.headers[CODE]) == (409, "workflows.graph_not_supported")


def test_the_trigger_of_a_run_definition_may_not_name_one_either(wf, graphs):  # noqa: F811
    client, store, _ = wf
    body = {"name": "nightly", "workflow_name": "relax", "params": {"steps": 3}}
    saved = client.put("/umrs/workflows/run-definitions", json=body, headers=_h())
    assert saved.status_code == 200, saved.text
    route = "/umrs/workflows/run-definitions/nightly/trigger"
    answer = client.post(route, json={"graph_id": "g-own"}, headers=_h())
    assert (answer.status_code, answer.headers[CODE]) == (409, "workflows.graph_not_supported")
    assert store.jobs == {}
    for empty in ({}, {"json": {}}):
        assert client.post(route, headers=_h(), **empty).status_code == 200


def test_a_client_may_not_say_which_run_made_an_ingest():
    from umrs.knowledge.session_turns import client_spec_refusal

    refusal = client_spec_refusal({"sources": [], "produced_by": {"workflow": "wf"}})
    assert refusal and "produced_by" in refusal


@pytest.mark.parametrize("live", [True, False])
def test_enforced_membership_is_read_from_the_record(graphs, monkeypatch, live):
    monkeypatch.setenv("UMRS_PROJECT_MEMBERSHIP", "enforce")
    monkeypatch.setattr(
        "umrs.shared.storage.user_buckets.is_live_member", lambda *_a, pool: live and pool == "pool"
    )
    if live:
        assert _allowed("g-own") == "g-own"
        return
    for named in ("g-own", "g-mine"):
        with pytest.raises(run_graph.RunGraphRefused):
            _allowed(named)


def _allowed(named: str) -> str:
    return run_graph.writable_run_graph("pool", named, user_id="alice", project_id="proj-a")


def test_every_chunk_of_a_batch_carries_the_graph(monkeypatch):
    from umrs.server import workflow_batch

    monkeypatch.setattr(workflow_batch.selection, "chunk_params", lambda _p: [{"n": 1}, {"n": 2}])
    children = workflow_batch._chunk_jobs({"params": {}, "graph_id": "g-own"})
    assert [child["spec"]["graph_id"] for child in children] == ["g-own"] * 2


def test_the_ocr_job_of_a_document_keeps_the_graph_and_its_check(monkeypatch):
    from umrs.jobs import knowledge_ocr_chain as ocr

    sent: list[Any] = []
    service = SimpleNamespace(submit_job=lambda job: sent.append(job) or "job-2")
    monkeypatch.setattr("umrs.jobs.service.get_job_service", lambda: service)
    spec = {"graph_id": "g-own", "run_graph": True}
    job = SimpleNamespace(job_id="job-1", user_id="alice", priority=0, spec=spec)
    ocr._enqueue(job, "proj-a", {"artifact_id": "a1"})
    assert {k: sent[0].spec[k] for k in spec} == spec


def test_a_refused_graph_does_not_count_as_a_broken_backend():
    from umrs.jobs.scheduler import Scheduler

    async def refuse(_job: Any, _attempt: Any) -> str:
        raise run_graph.RunGraphRefused("unknown_graph", "workflows.unknown_graph: gone")

    failed: list[Any] = []
    store = SimpleNamespace(mark_attempt_failed=lambda *a, **kw: failed.append((a, kw)))
    scheduler = Scheduler(store, lambda _type: None)
    backend = SimpleNamespace(submit_job=refuse, backend_name="knowledge_ingest")
    asyncio.run(scheduler._submit_attempt("job-1", None, ("att-1", None), backend))
    assert failed == [(("att-1",), {"exit_reason": "workflows.unknown_graph: gone"})]


# ── with a selection of objects that are not verified yet (ADR-115 D-7) ────


def _selected(client: Any, action: str, key: str, graph_id: str) -> Any:
    body = {"parameters": {"videos": [_ref(key)]}, "graph_id": graph_id}
    return _sel_post(client, action, body)


@pytest.mark.parametrize("require_plan", [False, True])
@pytest.mark.parametrize("named", ["g-other", "g-old"])
def test_a_refused_graph_queues_no_verification(lane, graphs, named, require_plan):  # noqa: F811
    client, store, _world = lane
    store.db_pool.policies["proj-a"] = (None, require_plan)
    code = {"g-other": "unknown_graph", "g-old": "graph_not_active"}[named]
    answer = _selected(client, "trigger", OLD, named)
    assert (answer.status_code, answer.headers[CODE]) == (400, f"workflows.{code}")
    assert store.jobs == {}


def test_a_zmq_run_that_names_a_graph_queues_no_verification(lane, graphs):  # noqa: F811
    _client, store, _world = lane
    payload = {"workflow_name": "sel", "params": {"videos": [_ref(OLD)]}, "graph_id": "g-own"}
    answer = handle_workflow_command(
        "RUN_WORKFLOW", "alice", json.dumps(payload), job_backend=DurableJobCommandBackend(store)
    )
    assert json.loads(answer)["code"] == "workflows.graph_not_supported"
    assert store.jobs == {}


def test_a_commit_whose_graph_is_lost_queues_no_verification(lane, graphs):  # noqa: F811
    client, store, world = lane  # noqa: F811
    plan = _selected(client, "plan", "cam_a/v1.mp4", "g-own").json()
    world.put("cam_a/v1.mp4", "e1", 10, SHA_A, state="pending")
    graphs["g-own"] = _meta("g-own", status="archived")
    assert _sel_commit(client, plan).headers[CODE] == "workflows.graph_not_active"
    assert store.jobs == {}


def test_a_writable_graph_is_kept_through_the_verification(lane, graphs):  # noqa: F811
    client, store, world = lane  # noqa: F811
    first = _selected(client, "trigger", OLD, "Results")
    assert first.headers[CODE] == "selection.input_verifying"
    _verified(store, world)
    assert _selected(client, "trigger", OLD, "Results").status_code == 200
    assert _kinds(store) == [JobType.OBJECT_VERIFY, JobType.WORKFLOW_RUN]
    assert _specs(store)[1]["graph_id"] == "g-own"


def test_a_repeated_commit_with_a_selection_answers_its_run(lane, graphs):  # noqa: F811
    """The graph is gone since; the row is matched on the frozen inputs."""
    client, store, _world = lane
    plan = _selected(client, "plan", "cam_a/v1.mp4", "g-own").json()
    assert _sel_commit(client, plan).status_code == 200
    graphs["g-own"] = _meta("g-own", status="archived")
    again = _sel_commit(client, plan)
    assert (again.status_code, again.json().get("existing_run")) == (200, True), again.text
    assert len(store.jobs) == 1
