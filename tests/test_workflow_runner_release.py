"""The runner's interest in endpoints (ADR-123 slice 2, 2C/2D).

A run leases the rows it may use at its start (prelaunch), leases the row
each step is routed to (and routes around a row being released), and drops
its own dispatch's leases on every way out of the runner. Each dispatch
carries its own token, so a superseded dispatch never drops its successor's
leases.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus
from umrs.orchestrator.service_controller import DIGEST_KEY
from umrs.pipeline_sdk.step import Step, StepContext, StepResult
from umrs.pipeline_sdk.workflow import StepSpec
from umrs.server import run_endpoint_lease as lease_mod
from umrs.server import step_router as sr
from umrs.server.workflow_execution_registry import (
    ExecutionRecord,
    get_execution_registry,
    reset_execution_registry_for_tests,
)
from umrs.server.workflow_runner import run_workflow_record

PROJECT = "proj-a"
VISION = {"name": "hmae", "scope": "system", "model_type": "vision"}

#: What the probe step saw of the store while it ran.
SEEN: list[Any] = []


class _Probe(Step):
    name = "seg"

    def run(self, ctx: StepContext) -> StepResult:
        from umrs.orchestrator.endpoint_registry import get_registry

        store = get_registry().run_release
        SEEN.append([(lease.job_id, lease.execution_id) for lease in store.leases("j1")])
        return StepResult(extra={"api_base": ctx.config.get("api_base")})


class _Boom(Step):
    name = "seg"

    def run(self, _ctx: StepContext) -> StepResult:
        raise RuntimeError("step failed")


@pytest.fixture
def registry(monkeypatch) -> EndpointRegistry:
    import umrs.api.endpoints  # noqa: F401 - binds Depends(get_registry) first

    reg = EndpointRegistry()
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: reg)
    return reg


@pytest.fixture
def harness(monkeypatch, registry):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    monkeypatch.setenv("UMRS_ROUTER_UCB_WEIGHT", "0")
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_POLL_SEC", "0.01")
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_WAIT_SEC", "0.05")
    mod = types.ModuleType("_release_probe")
    mod._Probe = _Probe  # type: ignore[attr-defined]
    mod._Boom = _Boom  # type: ignore[attr-defined]
    sys.modules["_release_probe"] = mod
    SEEN.clear()
    reset_execution_registry_for_tests()
    yield registry
    sys.modules.pop("_release_probe", None)
    reset_execution_registry_for_tests()


def _row(registry: EndpointRegistry, job: str, status=EndpointStatus.READY, **meta: Any):
    registry.register(
        project_id=PROJECT,
        model="hmae",
        job_id=job,
        host="node",
        port=4000,
        backend="slurm",
        ttl_sec=0,
        metadata={"owner_id": "alice", **meta},
    )
    row = registry.get_by_job_id(job)
    row.status = status
    return row


def _run_started(registry: EndpointRegistry, job: str, run: str = "wf-earlier") -> None:
    registry.run_release.mark_run_started(job, run, "tok-e", "alice", PROJECT, "run")


def _step(entry: str = "_release_probe:_Probe", **extra: Any) -> dict[str, Any]:
    return {
        "name": "seg",
        "entrypoint": entry,
        "requires": ["vision"],
        "model_type": "vision",
        **extra,
    }


class _Rows:
    """Router callbacks answering the given job ids in turn (the last repeats)."""

    def __init__(self, *jobs: str) -> None:
        self.jobs = list(jobs)
        self.calls = 0

    def find_endpoint(self, *_a: Any) -> dict[str, Any] | None:
        job = self.jobs[min(self.calls, len(self.jobs) - 1)]
        self.calls += 1
        return {"litellm_url": f"http://{job}", "job_id": job}

    def router(self) -> sr.StepRouter:
        return sr.StepRouter(find_models=lambda *_a: [VISION], find_endpoint=self.find_endpoint)


def _run(router, *, steps=None, prelaunch=None, record=None) -> ExecutionRecord:
    record = record or get_execution_registry().create(workflow_name="w", user_id="alice")
    run_workflow_record(
        record,
        source_path="/nonexistent",
        workflow_json={"name": "w", "steps": steps or [_step()]},
        router=router,
        project_id=PROJECT,
        prelaunch=prelaunch,
    )
    return record


def _lease_own(record: Any, job: str = "j1") -> None:
    from umrs.orchestrator.endpoint_registry import get_registry

    get_registry().run_release.add_lease(job, record.execution_id, record.dispatch_token, PROJECT)


# ── the dispatch token ───────────────────────────────────────────────────


def test_each_dispatch_has_its_own_token(harness):
    registry = get_execution_registry()
    first = registry.create(workflow_name="w", user_id="u", execution_id="wf-1")
    again = registry.create(workflow_name="w", user_id="u", execution_id="wf-1")

    assert first.dispatch_token and again.dispatch_token
    assert first.dispatch_token != again.dispatch_token
    assert "dispatch_token" not in first.to_dict()  # not in the status


def test_dispatch_token_survives_the_durable_snapshot():
    import json

    from umrs.workflow.pg_registry import _record_from_payload, _record_json

    record = ExecutionRecord(execution_id="wf-1", workflow_name="w", user_id="u")
    loaded = _record_from_payload(json.loads(_record_json(record)))

    assert loaded.dispatch_token == record.dispatch_token


# ── run end drops the dispatch's leases ──────────────────────────────────


def test_run_end_drops_leases_on_success(harness):
    _row(harness, "j1")
    _run_started(harness, "j1")

    record = _run(_Rows("j1").router(), prelaunch=_lease_own)

    assert record.status == "succeeded", record.error
    assert harness.run_release.leases("j1") == []


def test_run_end_drops_leases_on_failure(harness):
    _row(harness, "j1")
    _run_started(harness, "j1")

    record = _run(_Rows("j1").router(), steps=[_step("_release_probe:_Boom")], prelaunch=_lease_own)

    assert record.status == "failed"
    assert harness.run_release.leases("j1") == []


def test_run_end_drops_leases_on_cancel(harness):
    _row(harness, "j1")
    _run_started(harness, "j1")

    def lease_then_cancel(record: Any) -> None:
        _lease_own(record)
        record.update(cancel_requested=True)

    record = _run(_Rows("j1").router(), prelaunch=lease_then_cancel)

    assert record.status == "cancelled"
    assert harness.run_release.leases("j1") == []


def test_run_end_drops_leases_on_prepare_error(harness):
    _row(harness, "j1")
    _run_started(harness, "j1")
    record = get_execution_registry().create(workflow_name="w", user_id="alice")
    _lease_own(record)
    cycle = [
        {**_step(), "name": "a", "depends_on": ["b"]},
        {**_step(), "name": "b", "depends_on": ["a"]},
    ]

    _run(_Rows("j1").router(), steps=cycle, record=record)

    assert record.status == "failed"
    assert harness.run_release.leases("j1") == []


def test_run_end_drops_leases_on_runner_raise(harness, monkeypatch):
    _row(harness, "j1")
    _run_started(harness, "j1")
    record = get_execution_registry().create(workflow_name="w", user_id="alice")
    _lease_own(record)

    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("runner crashed")

    monkeypatch.setattr("umrs.server.workflow_runner._run_workflow_record", boom)
    with pytest.raises(RuntimeError, match="runner crashed"):
        _run(_Rows("j1").router(), record=record)

    assert harness.run_release.leases("j1") == []


def test_superseded_dispatch_finally_keeps_new_dispatch_leases(harness):
    _row(harness, "j1")
    _run_started(harness, "j1")
    registry = get_execution_registry()
    old = registry.create(workflow_name="w", user_id="u", execution_id="wf-1")
    new = registry.create(workflow_name="w", user_id="u", execution_id="wf-1")
    _lease_own(old)
    _lease_own(new)

    assert lease_mod.release_run_endpoints(old) == ["j1"]

    assert [lease.dispatch_token for lease in harness.run_release.leases("j1")] == [
        new.dispatch_token
    ]


def test_a_store_error_at_run_end_never_raises(harness, monkeypatch):
    class _Broken:
        def drop_leases_of(self, *_a: Any) -> list[str]:
            raise RuntimeError("store down")

    monkeypatch.setattr(harness, "_run_release", _Broken())
    record = types.SimpleNamespace(execution_id="wf-1", dispatch_token="t")

    assert lease_mod.release_run_endpoints(record) == []


# ── routing leases the row ───────────────────────────────────────────────


def test_routing_adds_lease_for_reused_row(harness):
    """A row an earlier run started: the step's run leases it while it runs."""
    _row(harness, "j1")
    _run_started(harness, "j1")

    record = _run(_Rows("j1").router())

    assert record.status == "succeeded", record.error
    assert [[("j1", record.execution_id)]] == SEEN


def test_routing_leases_the_primary_of_a_co_row(harness):
    from umrs.orchestrator.co_serve import CO_SERVED_BY_KEY

    _row(harness, "j1")
    _row(harness, "co-1", co_served_by="j1")
    assert harness.get_by_job_id("co-1").metadata[CO_SERVED_BY_KEY] == "j1"
    _run_started(harness, "j1")

    record = _run(_Rows("co-1").router())

    assert [[("j1", record.execution_id)]] == SEEN


def test_lease_refused_after_routing_reresolves(harness):
    """The row chosen is being released: routing is asked again."""
    _row(harness, "j1")
    _row(harness, "j2")
    _run_started(harness, "j1")
    assert harness.run_release.claim("j1") is True  # the janitor won it
    rows = _Rows("j1", "j2")

    record = _run(rows.router())

    assert record.status == "succeeded", record.error
    assert record.results["_routing"]["seg"]["endpoint_id"] == "j2"
    assert rows.calls == 2


def test_a_row_released_on_every_try_fails_the_step_by_name(harness):
    _row(harness, "j1")
    _run_started(harness, "j1")
    harness.run_release.claim("j1")
    rows = _Rows("j1")

    record = _run(rows.router())

    assert record.status == "failed"
    assert "endpoint j1 is being stopped" in str(record.error)
    assert rows.calls == lease_mod.ROUTING_ATTEMPTS


def test_routing_never_returns_draining_row(harness, monkeypatch):
    """The claim marks the row DRAINING; registry routing never picks it."""
    _row(harness, "j1", status=EndpointStatus.DRAINING)
    _row(harness, "j2")
    router = sr.build_registry_backed_router(project_id=PROJECT, user_id="alice")
    router.find_models = lambda *_a: [VISION]
    step = StepSpec.from_dict(_step())

    assert router.resolve(step, project_id=PROJECT).endpoint_id == "j2"
    harness.get_by_job_id("j2").status = EndpointStatus.DRAINING
    with pytest.raises(sr.StepRoutingError):
        router.resolve(step, project_id=PROJECT)
    assert router.usable_job_ids(["hmae"], PROJECT) == []


# ── interest at run start ────────────────────────────────────────────────


def _prelaunch(router: sr.StepRouter, steps: list[dict[str, Any]]) -> Any:
    from umrs.server.workflow_registry_handler import _endpoint_prelaunch

    return _endpoint_prelaunch({"steps": steps}, router, "alice", PROJECT)


def _registry_router() -> sr.StepRouter:
    router = sr.build_registry_backed_router(project_id=PROJECT, user_id="alice")
    router.find_models = lambda *_a: [VISION]
    return router


def test_interest_lease_for_existing_row_at_run_start(harness):
    """Before slice 2 a run touched no row it did not start, so the janitor
    could stop a row an earlier run started while this run still needs it."""
    _row(harness, "j1", status=EndpointStatus.STARTING)
    _run_started(harness, "j1")
    record = types.SimpleNamespace(execution_id="wf-now", dispatch_token="tok-now", results={})

    _prelaunch(_registry_router(), [_step()])(record)

    assert [(le.execution_id, le.dispatch_token) for le in harness.run_release.leases("j1")] == [
        ("wf-now", "tok-now")
    ]


def test_interest_skips_model_only_steps_and_service_rows(harness):
    _row(harness, "svc", **{DIGEST_KEY: "sha256:x"})
    harness.run_release.mark_run_started("svc", "wf-e", "t", "alice", PROJECT, "run")
    _row(harness, "j1")
    _run_started(harness, "j1")
    record = types.SimpleNamespace(execution_id="wf-now", dispatch_token="t", results={})
    model_only = {"name": "m", "entrypoint": "x:Y", "model": "hmae"}

    answers = lease_mod.lease_run_interest(
        [model_only], _registry_router(), project_id=PROJECT, record=record
    )
    assert answers == {}

    answers = lease_mod.lease_run_interest(
        [_step()], _registry_router(), project_id=PROJECT, record=record
    )
    assert answers == {"j1": "ok"}
    assert harness.run_release.leases("svc") == []


def test_interest_on_a_releasing_row_is_refused(harness):
    _row(harness, "j1")
    _run_started(harness, "j1")
    harness.run_release.claim("j1")
    record = types.SimpleNamespace(execution_id="wf-now", dispatch_token="t", results={})

    answers = lease_mod.lease_run_interest(
        [_step()], _registry_router(), project_id=PROJECT, record=record
    )

    assert answers == {"j1": "releasing"}
    assert harness.run_release.leases("j1") == []


def test_usable_job_ids_without_a_lookup_uses_the_routing_rows():
    router = sr.StepRouter(
        find_endpoint=lambda *_a: {"job_id": "live"},
        find_pending=lambda *_a: {"job_id": "starting"},
    )

    assert router.usable_job_ids(["a", "b"], PROJECT) == ["live", "starting"]
