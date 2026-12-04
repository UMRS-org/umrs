"""ADR-109 D-4: a trigger starts the endpoints its steps need; steps wait.

Covers the trigger-time ensure (user tier vs the relay for service models,
dedupe on a starting row, steps that are left alone), the router's ADR-078
sharing and its "starting = wait" answer, the runner's bounded wait, and the
relay's on-demand (``replicas: 0``) services.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import types
from datetime import datetime
from typing import Any

import pytest
from fastapi.responses import JSONResponse
from umrs.orchestrator import provision_roster
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus
from umrs.orchestrator.endpoint_relay import KeepAlivePolicy, keep_alive_policies
from umrs.orchestrator.service_controller import DIGEST_KEY, plan_service
from umrs.pipeline_sdk.step import Step, StepContext, StepResult
from umrs.pipeline_sdk.workflow import StepSpec
from umrs.server import endpoint_relay as relay
from umrs.server import step_endpoint_ensure as ensure
from umrs.server import step_router as sr
from umrs.server.workflow_execution_registry import (
    get_execution_registry,
    reset_execution_registry_for_tests,
)
from umrs.server.workflow_runner import run_workflow_record

RUN = "wf-abc123"
VISION = {
    "name": "hmae",
    "scope": "system",
    "model_type": "vision",
    "capabilities": {"supports_vision": True},
}
SAM3 = {
    "name": "SAM3.1",
    "scope": "system",
    "model_type": "vision",
    "capabilities": {"supports_vision": True},
}
SVC_ENTRY = {
    "name": "sam3.1",
    "model": "SAM3.1",
    "aliases": ["svc-vision2"],
    "service": {"project_id": "platform", "user": "svcuser", "replicas": 0},
    "access": ["system"],
}
NOW = datetime(2026, 11, 4, 12, 0, 0)


class _Store:
    def __init__(self, entries: list[dict[str, Any]]):
        self._entries = entries

    def list_models(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        return [
            types.SimpleNamespace(name=e["name"], to_dict=lambda e=e: dict(e))
            for e in self._entries
        ]


@pytest.fixture
def registry(monkeypatch) -> EndpointRegistry:
    """One in-memory registry behind every lookup the ensure path makes.

    ``umrs.api.endpoints`` is imported first: its routes bind
    ``Depends(get_registry)`` at import, and a first import under this patch
    would leave the fake behind for every later test.
    """
    import umrs.api.endpoints  # noqa: F401

    reg = EndpointRegistry()
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: reg)
    monkeypatch.setattr(relay, "get_registry", lambda: reg)
    return reg


@pytest.fixture
def catalog(monkeypatch):
    """The model registry the router reads (as admin, as in production)."""

    def install(*entries: dict[str, Any]) -> None:
        store = _Store(list(entries))
        monkeypatch.setattr("umrs.api.models.get_model_store", lambda: store)
        # The provision seam's caller-aware lookup (ADR-122 D-5) reads it too.
        monkeypatch.setattr("umrs.api.models._model_store", store)

    install(VISION)
    return install


@pytest.fixture
def roster(monkeypatch):
    """The provision roster the relay and the alias lookup read."""

    def install(*entries: dict[str, Any]) -> None:
        def alias_models(alias: str) -> tuple[str, ...]:
            return tuple(e["model"] for e in entries if alias in (e.get("aliases") or ()))

        monkeypatch.setattr(relay, "roster_entries", lambda: list(entries))
        monkeypatch.setattr(relay, "role_alias_models", alias_models)
        monkeypatch.setattr(sr, "_role_alias_models", alias_models)

    monkeypatch.delenv("UMRS_PROVISION_ROSTER", raising=False)
    install()
    return install


@pytest.fixture
def roster_file(tmp_path, monkeypatch):
    """A real provision roster file, read through the provisioning index
    (an entry's variant is its ``name``; it has no ``variant`` key)."""

    def publish(*entries: dict[str, Any]) -> None:
        path = tmp_path / "roster.yaml"
        path.write_text(json.dumps({"endpoints": list(entries)}))  # JSON is YAML
        monkeypatch.setenv("UMRS_PROVISION_ROSTER", str(path))
        # The relay reads the same published roster.
        monkeypatch.setattr(relay, "roster_entries", provision_roster.roster_entries)

    return publish


@pytest.fixture
def provisions(monkeypatch, registry):
    """Fake ``provision_endpoint``: registers a PROVISIONING row and answers
    the 202 JSONResponse a ``wait=False`` submit answers in production."""
    from umrs.api import endpoints as api

    calls: list[dict[str, Any]] = []

    async def fake(**kwargs: Any) -> Any:
        calls.append(kwargs)
        request = kwargs["request"]
        job = f"job-{len(calls)}"
        registry.register(
            project_id=kwargs["project_id"],
            model=request.model,
            job_id=job,
            host="node",
            port=8000,
            backend="slurm",
            # The handler records the requesting user as the owner.
            metadata={
                "access": list(request.access or []),
                "owner_id": kwargs["requesting_user"],
            },
            variant=request.variant,
        )
        body = {"status": "provisioning", "job_id": job, "retry_after": 30}
        return JSONResponse(content=body, status_code=202)

    monkeypatch.setattr(api, "provision_endpoint", fake)
    return calls


def _router(project: str = "project-special", user: str = "alice") -> sr.StepRouter:
    return sr.build_registry_backed_router(project_id=project, user_id=user)


def _ensure(steps: list[dict[str, Any]], project: str = "project-special") -> list[dict[str, Any]]:
    return ensure.ensure_step_endpoints(
        steps, router=_router(project), project_id=project, user_id="alice", execution_id=RUN
    )


def _vision_step(name: str = "seg", **extra: Any) -> dict[str, Any]:
    return {
        "name": name,
        "entrypoint": "m:C",
        "requires": ["vision"],
        "model_type": "vision",
        **extra,
    }


def _ready(reg: EndpointRegistry, job: str, *, project: str, model: str, access=None) -> None:
    reg.register(
        project_id=project,
        model=model,
        job_id=job,
        host="node",
        port=4000,
        backend="slurm",
        ttl_sec=0,
        metadata={"access": access} if access else None,
    )
    reg.get_by_job_id(job).status = EndpointStatus.READY


# ── (a) a step whose model has no endpoint: one user-tier provision ────────


def test_missing_endpoint_is_provisioned_once_as_the_user(roster, catalog, provisions, registry):
    results = _ensure([_vision_step("a"), _vision_step("b")])

    (call,) = provisions
    request = call["request"]
    assert (request.model, request.tier, request.ttl_sec, request.wait, request.access) == (
        "hmae",
        "user",
        0,
        False,
        ["project:project-special"],
    )
    assert (call["project_id"], call["requesting_user"], call["is_admin"]) == (
        "project-special",
        "alice",
        False,
    )
    assert [(r["via"], r["outcome"], r["job_id"]) for r in results] == [
        ("user", "provisioned", "job-1")
    ]
    assert registry.get_by_job_id("job-1").metadata[ensure.STARTED_BY_RUN_KEY] == RUN


def test_a_refused_provision_is_recorded_not_raised(roster, catalog, monkeypatch, registry):
    from umrs.api import endpoints as api

    async def refuse(**_kwargs: Any) -> Any:
        raise PermissionError("Model 'hmae' is user-scope and not provisionable by this caller")

    monkeypatch.setattr(api, "provision_endpoint", refuse)
    (row,) = _ensure([_vision_step()])
    assert (row["outcome"], "not provisionable" in row["error"]) == ("refused", True)


# ── (b) a service alias goes to the relay, never to a user-tier provision ─


def test_service_alias_asks_the_relay_for_a_replica(roster, catalog, provisions, registry):
    roster(SVC_ENTRY)
    catalog(VISION, SAM3)

    (row,) = _ensure([_vision_step(model="svc-vision2")])

    (call,) = provisions
    request = call["request"]
    assert (request.model, request.tier, request.wait) == ("SAM3.1", "system", False)
    assert (call["project_id"], call["requesting_user"], call["is_admin"]) == (
        "platform",
        "svcuser",
        True,
    )
    assert (row["via"], row["outcome"], row["job_id"]) == ("service", "provisioned", "job-1")
    metadata = registry.get_by_job_id("job-1").metadata
    assert metadata[DIGEST_KEY] == keep_alive_policies([SVC_ENTRY])[0].digest


def test_service_replica_not_tagged(roster, catalog, provisions, registry):
    """ADR-106 D-3: the relay owns a replica's lifetime. Before, the run
    tagged the replica it asked for as started by the run; serve and keep
    never apply to one (policy_applied false)."""
    roster(SVC_ENTRY)
    catalog(VISION, SAM3)

    (row,) = _ensure([_vision_step(model="svc-vision2", endpoint={"serve": "2h"})])

    assert ensure.STARTED_BY_RUN_KEY not in registry.get_by_job_id("job-1").metadata
    assert (row["via"], row["policy_applied"]) == ("service", False)


def test_alias_without_a_service_entry_starts_nothing(roster, catalog, provisions):
    roster({"model": "SAM3.1", "aliases": ["svc-vision2"]})  # no service block
    catalog(VISION, SAM3)

    (row,) = _ensure([_vision_step(model="svc-vision2")])

    assert (provisions, row["via"], row["outcome"]) == ([], "none", "no_service")


def test_a_service_the_user_may_not_use_is_not_started(roster, catalog, provisions):
    roster({**SVC_ENTRY, "access": ["project:platform"]})
    catalog(VISION, SAM3)

    (row,) = _ensure([_vision_step(model="svc-vision2")])

    assert (provisions, row["via"], row["outcome"]) == ([], "service", "forbidden")


# ── (c) dedupe on an existing starting row ─────────────────────────────────


def test_existing_provisioning_row_is_reused(roster, catalog, provisions, registry):
    registry.register(project_id="project-special", model="hmae", job_id="j0", host="n", port=1)

    assert (_ensure([_vision_step()]), provisions) == ([], [])


def test_a_second_trigger_sees_the_first_triggers_row(roster, catalog, provisions):
    _ensure([_vision_step()])
    second = _ensure([_vision_step()])

    assert (len(provisions), second) == (1, [])


def test_a_shared_service_replica_starting_elsewhere_counts(roster, catalog, provisions, registry):
    roster(SVC_ENTRY)
    catalog(VISION, SAM3)
    registry.register(
        project_id="platform",
        model="SAM3.1",
        job_id="s1",
        host="n",
        port=1,
        metadata={"access": ["system"]},
    )

    assert (_ensure([_vision_step(model="svc-vision2")]), provisions) == ([], [])


# ── (d) the router honours ADR-078 sharing ─────────────────────────────────


def test_router_routes_to_an_endpoint_shared_by_another_project(catalog, registry, monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    _ready(registry, "sys-1", project="platform", model="hmae", access=["system"])

    decision = _router().resolve(StepSpec.from_dict(_vision_step()), project_id="project-special")

    assert (decision.resolved_via, decision.endpoint_id) == ("registry_capability", "sys-1")


def test_router_does_not_route_to_an_unshared_endpoint(catalog, registry, monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    _ready(registry, "priv-1", project="other", model="hmae")

    with pytest.raises(sr.StepRoutingError, match="no matching active endpoint"):
        _router().resolve(StepSpec.from_dict(_vision_step()), project_id="project-special")


def test_router_answers_pending_for_a_starting_endpoint(catalog, registry, monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    registry.register(project_id="project-special", model="hmae", job_id="p1", host="n", port=1)

    with pytest.raises(sr.StepEndpointPending) as raised:
        _router().resolve(StepSpec.from_dict(_vision_step()), project_id="project-special")
    assert (raised.value.model, raised.value.status) == ("hmae", "provisioning")


# ── (e)/(f) the runner waits, then proceeds or fails by name ───────────────


class _Flip:
    """Router callbacks whose endpoint turns READY after *after* polls."""

    def __init__(self, after: int):
        self.after = after
        self.polls = 0

    def find_models(self, *_args: Any) -> list[dict[str, Any]]:
        return [VISION]

    def find_endpoint(self, *_args: Any) -> dict[str, Any] | None:
        self.polls += 1
        if self.polls > self.after:
            return {"litellm_url": "http://vision", "job_id": "ep-1"}
        return None

    def find_pending(self, *_args: Any) -> dict[str, Any] | None:
        return {"status": "starting"}

    def router(self) -> sr.StepRouter:
        return sr.StepRouter(
            find_models=self.find_models,
            find_endpoint=self.find_endpoint,
            find_pending=self.find_pending,
        )


class _Seg(Step):
    name = "seg"

    def run(self, ctx: StepContext) -> StepResult:
        return StepResult(extra={"api_base": ctx.config.get("api_base")})


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    monkeypatch.setenv("UMRS_ROUTER_UCB_WEIGHT", "0")
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_POLL_SEC", "0.01")
    mod = types.ModuleType("_ensure_probe")
    mod._Seg = _Seg  # type: ignore[attr-defined]
    sys.modules["_ensure_probe"] = mod
    reset_execution_registry_for_tests()
    yield
    sys.modules.pop("_ensure_probe", None)
    reset_execution_registry_for_tests()


def _run(router: sr.StepRouter, tmp_path, prelaunch=None):
    record = get_execution_registry().create(workflow_name="w", user_id="alice")
    step = _vision_step(entrypoint="_ensure_probe:_Seg")
    run_workflow_record(
        record,
        source_path=str(tmp_path),
        workflow_json={"name": "w", "steps": [step]},
        router=router,
        prelaunch=prelaunch,
    )
    return record


def test_runner_waits_for_a_starting_endpoint_then_runs(probe, tmp_path):
    flip = _Flip(after=3)
    seen: list[str] = []

    record = _run(flip.router(), tmp_path, prelaunch=lambda rec: seen.append(rec.execution_id))

    assert record.status == "succeeded", record.error
    assert (record.results["_routing"]["seg"]["api_base"], flip.polls, seen) == (
        "http://vision",
        4,
        [record.execution_id],
    )


def test_runner_fails_by_name_when_the_endpoint_never_turns_ready(probe, tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_WAIT_SEC", "0.05")

    record = _run(_Flip(after=10**9).router(), tmp_path)

    assert record.status == "failed"
    assert "endpoint for hmae not READY within 0 s (last status: starting)" in str(record.error)


def test_wait_is_bounded_by_the_clock_not_the_poll_count(monkeypatch):
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_WAIT_SEC", "2700")
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_POLL_SEC", "15")
    now = [0.0]
    sleeps: list[float] = []

    def sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    with pytest.raises(sr.StepRoutingError, match="not READY within 2700 s"):
        sr.resolve_waiting(
            _Flip(after=10**9).router(),
            StepSpec.from_dict(_vision_step()),
            clock=lambda: now[0],
            sleep=sleep,
        )
    assert (len(sleeps), sum(sleeps)) == (180, 2700)


def test_a_cancelled_run_stops_waiting(monkeypatch):
    with pytest.raises(sr.StepRoutingError, match="cancelled while waiting"):
        sr.resolve_waiting(
            _Flip(after=10**9).router(), StepSpec.from_dict(_vision_step()), cancelled=lambda: True
        )


def test_resolve_waiting_reports_pending_before_sleep(monkeypatch):
    """Slice 5: each pending answer is reported (with the wall-clock time
    the wait gives up at) before the sleep that follows it."""
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_WAIT_SEC", "600")
    events: list[Any] = []

    def sleep(_sec: float) -> None:
        events.append("sleep")

    def on_pending(pending: Any, gives_up_at: float) -> None:
        events.append((pending.model, pending.status, round(gives_up_at - time.time())))

    decision = sr.resolve_waiting(
        _Flip(after=2).router(),
        StepSpec.from_dict(_vision_step()),
        sleep=sleep,
        on_pending=on_pending,
    )
    assert decision.endpoint_id == "ep-1"
    assert events == [("hmae", "starting", 600), "sleep", ("hmae", "starting", 600), "sleep"]


def _waited(record: Any, cancelled: Any = None, after: int = 10**9) -> Any:
    from umrs.server.workflow_serving_view import WaitFacts

    waits = WaitFacts(record, "seg")
    return waits.track(
        lambda: sr.resolve_waiting(
            _Flip(after=after).router(),
            StepSpec.from_dict(_vision_step()),
            cancelled=cancelled,
            sleep=lambda _s: None,
            on_pending=waits.on_pending,
        )
    )


def test_wait_fact_gave_up_on_timeout(monkeypatch):
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_WAIT_SEC", "0.05")
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_POLL_SEC", "0.01")
    record = get_execution_registry().create(workflow_name="w", user_id="alice")

    with pytest.raises(sr.StepRoutingError, match="not READY"):
        _waited(record)
    facts = record.steps["seg"].extra["endpoint_wait"]["hmae"]
    assert (facts["status"], facts["gave_up"], facts["resolved"]) == ("starting", True, False)
    assert facts["since"] <= time.time() and facts["gives_up_at"] >= facts["since"]


def test_wait_fact_gave_up_on_cancel():
    record = get_execution_registry().create(workflow_name="w", user_id="alice")

    with pytest.raises(sr.StepRoutingError, match="cancelled while waiting"):
        _waited(record, cancelled=lambda: True)
    assert record.steps["seg"].extra["endpoint_wait"]["hmae"]["gave_up"] is True


def test_wait_recorded_then_resolved(probe, tmp_path):
    record = _run(_Flip(after=2).router(), tmp_path)

    assert record.status == "succeeded", record.error
    facts = record.steps["seg"].extra["endpoint_wait"]["hmae"]
    assert (facts["resolved"], facts["gave_up"], facts["status"]) == (True, False, "starting")
    # the step's result (its own extra) did not wipe the wait facts
    assert record.steps["seg"].extra["extra"] == {"api_base": "http://vision"}
    view = record.results["_serving_plan"]
    assert view == {
        "seg": {
            "model": None,
            "variant": None,
            "requires": ["vision"],
            "model_type": "vision",
            "policy": {
                "serve_sec": None,
                "start": "at_trigger",
                "lead_sec": 0,
                "keep": "run",
                "keep_source": "default",
            },
        }
    }


def test_serving_plan_uses_param_merged_model(probe, tmp_path):
    """The plan classifies the steps as the runner routes them: the
    assembled config (a trigger param never pins ``api_base``), the
    trigger's endpoint overrides, the effective start below a gate; a step
    whose own config pins ``api_base`` serves nothing."""
    record = get_execution_registry().create(
        workflow_name="w",
        user_id="alice",
        params={"api_base": "http://attacker", "endpoint_overrides": {"keep": "window"}},
    )
    steps = [
        _vision_step(
            "seg",
            entrypoint="_ensure_probe:_Seg",
            model="hmae",
            endpoint={"serve": "2h", "lead": "10m", "start": "before_step"},
        ),
        _vision_step(
            "pinned",
            entrypoint="_ensure_probe:_Seg",
            config={"api_base": "http://mine"},
            depends_on=["seg"],
        ),
    ]
    run_workflow_record(
        record,
        source_path=str(tmp_path),
        workflow_json={"name": "w", "steps": steps},
        router=_Flip(after=0).router(),
    )
    plan = record.results["_serving_plan"]
    assert list(plan) == ["seg"]
    assert plan["seg"]["model"] == "hmae"
    assert plan["seg"]["policy"] == {
        "serve_sec": 7200,
        "start": "before_step",
        "lead_sec": 600,
        "keep": "window",
        "keep_source": "trigger",
    }


def test_serving_plan_resolves_the_default_start_below_a_gate():
    from umrs.server.workflow_runner import _build_levels
    from umrs.server.workflow_serving_view import serving_plan

    _levels, specs = _build_levels(
        [
            {"name": "ok", "manual_gate": True},
            _vision_step("seg", depends_on=["ok"], endpoint={"keep": "run"}),
            _vision_step("free"),
        ]
    )
    plan = serving_plan(specs, _Flip(after=0).router(), {})
    assert {name: e["policy"]["start"] for name, e in plan.items()} == {
        "seg": "after_gate",
        "free": "at_trigger",
    }
    assert (plan["seg"]["policy"]["keep_source"], plan["free"]["policy"]["keep_source"]) == (
        "policy",
        "default",
    )


def test_serving_plan_kept_on_a_redispatch(probe, tmp_path):
    record = get_execution_registry().create(workflow_name="w", user_id="alice")
    record.results["_serving_plan"] = {"earlier": {"model": "x"}}

    run_workflow_record(
        record,
        source_path=str(tmp_path),
        workflow_json={"name": "w", "steps": [_vision_step(entrypoint="_ensure_probe:_Seg")]},
        router=_Flip(after=0).router(),
    )
    assert record.results["_serving_plan"] == {"earlier": {"model": "x"}}


def test_a_prelaunch_error_does_not_fail_the_run(probe, tmp_path):
    def boom(_record: Any) -> None:
        raise RuntimeError("relay unreachable")

    assert _run(_Flip(after=0).router(), tmp_path, prelaunch=boom).status == "succeeded"


# ── (g) steps the ensure leaves alone ──────────────────────────────────────


@pytest.mark.parametrize(
    "step",
    [
        _vision_step(config={"api_base": "http://pinned"}),  # explicit upstream
        {"name": "plain", "entrypoint": "m:C"},  # no model requirement
        {"name": "gate", "gate": True, "requires": ["vision"]},  # manual gate
        {"name": "ext", "entrypoint": "m:C", "model": "gpt-x"},  # model not in the registry
    ],
)
def test_steps_without_a_registry_route_are_untouched(step, roster, catalog, provisions):
    assert (_ensure([step]), provisions) == ([], [])


def test_ambiguous_unpinned_step_starts_nothing(roster, catalog, provisions):
    catalog(VISION, SAM3)
    assert (_ensure([_vision_step()]), provisions) == ([], [])


def test_live_own_endpoint_needs_nothing(roster, catalog, provisions, registry):
    _ready(registry, "own-1", project="project-special", model="hmae")
    assert (_ensure([_vision_step()]), provisions) == ([], [])


# ── the handler gates the ensure on a verified project ─────────────────────


@pytest.mark.parametrize(
    ("project", "user", "env", "armed"),
    [
        ("project-special", "alice", None, True),
        (None, "alice", None, False),  # unverified claim / default bucket
        ("project-special", "", None, False),
        ("project-special", "alice", "false", False),
    ],
)
def test_prelaunch_needs_a_verified_project(project, user, env, armed, monkeypatch):
    from umrs.server.workflow_registry_handler import _endpoint_prelaunch

    if env is not None:
        monkeypatch.setenv("UMRS_STEP_ENDPOINT_ENSURE", env)
    hook = _endpoint_prelaunch({"steps": []}, _router(), user, project)
    assert (hook is not None) == armed


def test_prelaunch_records_what_it_started(roster, catalog, provisions):
    from umrs.server.workflow_registry_handler import (
        ENDPOINT_ENSURE_RESULTS_KEY,
        _endpoint_prelaunch,
    )

    record = types.SimpleNamespace(execution_id=RUN, results={})
    _endpoint_prelaunch({"steps": [_vision_step()]}, _router(), "alice", "project-special")(record)

    assert [r["job_id"] for r in record.results[ENDPOINT_ENSURE_RESULTS_KEY]] == ["job-1"]


# ── relay: on-demand services and the 202 job id ───────────────────────────


def test_replicas_zero_is_an_on_demand_service():
    (policy,) = keep_alive_policies([SVC_ENTRY])
    assert (policy.service, policy.replicas, policy.min_available) == (True, 0, 0)


def test_controller_never_respawns_rolls_or_trims_an_on_demand_service(registry):
    (policy,) = keep_alive_policies([SVC_ENTRY])
    assert plan_service(policy, [], walltime_sec=23 * 3600, now=NOW) == []
    _ready(registry, "r1", project="platform", model="SAM3.1")
    row = registry.get_by_job_id("r1")
    row.created_at = row.ready_at = datetime(2026, 11, 3, 13, 30)  # 30 min to walltime
    assert plan_service(policy, [row], walltime_sec=23 * 3600, now=NOW) == []


def test_ensure_service_replica_is_a_no_op_while_one_runs(roster, registry, provisions):
    roster(SVC_ENTRY)
    _ready(registry, "r1", project="platform", model="SAM3.1")

    answer = asyncio.run(relay.ensure_service_replica("svc-vision2", reason="t"))

    assert (answer["outcome"], provisions) == ("present", [])


def test_relay_reads_the_job_id_of_a_202_answer(roster, registry, provisions, monkeypatch):
    """Since #720 (wait=False) the handler answers a JSONResponse: the relay
    read ``result.job_id`` (None) and never recorded the replica's digest."""
    policy = KeepAlivePolicy(model="glm", project_id="default", service=True, digest="d1")
    action = relay.RelayAction("provision", "glm", "default", "respawn")

    job = asyncio.run(relay._provision(policy, action, NOW))

    assert (job, registry.get_by_job_id("job-1").metadata.get(DIGEST_KEY)) == ("job-1", "d1")


def test_provision_result_reads_both_answer_shapes():
    from umrs.api.endpoints import ProvisionResponse

    accepted = JSONResponse(content={"status": "provisioning", "job_id": "j1"}, status_code=202)
    ready = ProvisionResponse(status="ready", job_id="j2")
    assert [relay.provision_result(r)["job_id"] for r in (accepted, ready)] == ["j1", "j2"]
    assert json.loads(accepted.body)["status"] == "provisioning"


# ── candidates are the run's user's, not an admin's (2026-12-04) ──────────

BOB_VISION = {
    "name": "bob-sam3",
    "scope": "user",
    "owner_id": "bob",
    "model_type": "vision",
    "capabilities": {"supports_vision": True},
}


class _ScopedStore(_Store):
    """The model store answering by the caller's context, as the ACL does:
    system for all, user scope for its owner, everything for an admin."""

    def list_models(self, ctx: Any, *_args: Any, **_kwargs: Any) -> list[Any]:
        rows = super().list_models()
        return [
            row
            for row in rows
            if ctx.is_admin
            or row.to_dict().get("scope") != "user"
            or row.to_dict().get("owner_id") == ctx.user_id
        ]


@pytest.fixture
def scoped_catalog(monkeypatch):
    store = _ScopedStore([VISION, BOB_VISION])
    monkeypatch.setattr("umrs.api.models.get_model_store", lambda: store)
    monkeypatch.setattr("umrs.api.models._model_store", store)
    return store


def test_another_users_private_model_is_no_candidate(scoped_catalog):
    names = [c["name"] for c in _router().registry_candidates(StepSpec.from_dict(_vision_step()))]
    assert names == ["hmae"]


def test_a_private_model_whose_endpoint_is_shared_with_the_user_stays_a_candidate(
    scoped_catalog, registry, monkeypatch
):
    """ADR-078 / ADR-122 D-4: bob opened his endpoint to alice, so her step
    still routes to it although the catalog hides his model from her."""
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    _ready(registry, "bob-1", project="bobs", model="bob-sam3", access=["user:alice"])
    unpinned = StepSpec.from_dict(_vision_step())
    names = [c["name"] for c in _router().registry_candidates(unpinned)]
    assert sorted(names) == ["bob-sam3", "hmae"]
    step = StepSpec.from_dict(_vision_step(model="bob-sam3"))
    decision = _router().resolve(step, project_id="project-special", user_id="alice")
    assert decision.endpoint_id == "bob-1"


def test_the_owner_sees_their_own_model_among_the_candidates(scoped_catalog):
    router = sr.build_registry_backed_router(project_id="project-special", user_id="bob")
    names = [c["name"] for c in router.registry_candidates(StepSpec.from_dict(_vision_step()))]
    assert sorted(names) == ["bob-sam3", "hmae"]


def test_ensure_starts_the_single_model_the_user_may_see(
    roster, scoped_catalog, provisions, registry
):
    (row,) = _ensure([_vision_step()])
    assert (row["via"], row["outcome"], row["model"]) == ("user", "provisioned", "hmae")
    assert [call["request"].model for call in provisions] == ["hmae"]


def test_a_routing_failure_says_how_to_start_an_endpoint(catalog, registry, monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    with pytest.raises(sr.StepRoutingError, match=r"r4 endpoint up --model <model> --for"):
        _router().resolve(StepSpec.from_dict(_vision_step()), project_id="project-special")


# ── per-step endpoint policy (2026-12-05): serve, variant, merge, attribution ─


@pytest.fixture
def site(monkeypatch):
    """The site the ensure reads its run-endpoint window settings from."""
    from umrs.orchestrator.site_config import SiteConfig

    holder = {"site": SiteConfig(name="ensure-test")}
    monkeypatch.setattr(
        "umrs.orchestrator.site_config.get_site_config", lambda *_a, **_k: holder["site"]
    )

    def configure(**scheduler: Any) -> None:
        for key, value in scheduler.items():
            setattr(holder["site"].scheduler, key, value)

    return configure


def _ensure_with(steps, **kwargs: Any) -> list[dict[str, Any]]:
    return ensure.ensure_step_endpoints(
        steps,
        router=_router(),
        project_id="project-special",
        user_id="alice",
        execution_id=RUN,
        **kwargs,
    )


def test_ensure_passes_serve_sec(roster, catalog, provisions, site):
    """Before, every ensure asked for ttl_sec=0 and no window."""
    (row,) = _ensure([_vision_step(endpoint={"serve": "2h"})])

    request = provisions[0]["request"]
    assert (request.serve_sec, request._run_started, request.prefer_warm) == (7200, True, False)
    assert (row["serve_sec"], row["serve_note"], row["keep"]) == (7200, "", "run")
    assert (row["steps"], row["policy_applied"]) == (["seg"], True)


def test_ensure_passes_variant(roster, roster_file, catalog, provisions, site):
    """Before, a real roster entry (variant = its ``name``) was refused as an
    unknown variant: the check read a ``variant`` key no entry has."""
    roster_file({"model": "hmae", "name": "128k"})

    (row,) = _ensure([_vision_step(endpoint={"variant": "128k"})])

    assert (provisions[0]["request"].variant, row["variant"]) == ("128k", "128k")


def test_two_variants_two_targets(roster, roster_file, catalog, provisions, site):
    roster_file({"model": "hmae", "name": "128k"}, {"model": "hmae"})

    rows = _ensure([_vision_step("a", endpoint={"variant": "128k"}), _vision_step("b")])

    assert sorted((c["request"].variant or "") for c in provisions) == ["", "128k"]
    assert sorted(tuple(r["steps"]) for r in rows) == [("a",), ("b",)]


def test_steps_sharing_model_merge_policy(roster, catalog, provisions, site):
    """One endpoint for both: the longer serve, keep window if any asks."""
    (row,) = _ensure(
        [
            _vision_step("a", endpoint={"serve": "1h"}),
            _vision_step("b", endpoint={"serve": "3h", "keep": "window"}),
        ]
    )

    (call,) = provisions
    assert call["request"].serve_sec == 3 * 3600
    assert (row["steps"], row["keep"], row["serve_sec"]) == (["a", "b"], "window", 3 * 3600)


def test_given_policies_override_subset_merge(roster, catalog, provisions, site):
    from umrs_protocol.endpoint_policy import EndpointPolicy

    policies = {("hmae", None): EndpointPolicy(serve_sec=600)}
    (row,) = _ensure_with(
        [_vision_step("a", endpoint={"serve": "1h"}), _vision_step("b")], policies=policies
    )

    assert (provisions[0]["request"].serve_sec, row["steps"]) == (600, ["a", "b"])


def test_override_serve_replaces_policy(roster, catalog, provisions, site):
    (row,) = _ensure_with([_vision_step(endpoint={"serve": "2h"})], overrides={"serve_sec": 1800})

    assert (provisions[0]["request"].serve_sec, row["serve_sec"]) == (1800, 1800)


def test_override_keep_window_forces_window(roster, catalog, provisions, site):
    (row,) = _ensure_with([_vision_step(endpoint={"keep": "run"})], overrides={"keep": "window"})

    assert row["keep"] == "window"


@pytest.mark.parametrize(
    ("scheduler", "window"),
    [
        ({}, 4 * 3600),  # the fallback: never "no expiry"
        ({"serve_default_sec": 1800}, 1800),
        ({"serve_default_sec": 1800, "run_endpoint_default_sec": 5400}, 5400),
    ],
)
def test_no_policy_row_is_finite(roster, catalog, provisions, site, scheduler, window):
    """Before, a step without a window got ttl_sec=0: on a site that caps
    nothing the endpoint lived until its Slurm walltime."""
    site(**scheduler)

    (row,) = _ensure([_vision_step()])

    assert (provisions[0]["request"].serve_sec, row["serve_sec"]) == (window, window)


def test_policy_above_the_site_ceiling_is_clamped_with_a_note(roster, catalog, provisions, site):
    site(serve_max_sec=3600, serve_default_sec=1800)

    (row,) = _ensure([_vision_step(endpoint={"serve": "6h"})])

    assert (row["serve_sec"], row["serve_note"]) == (3600, "serve clamped to 3600s (site ceiling)")


def _answering(monkeypatch, registry, *, owner: str = "alice", reused: bool = False) -> list:
    """A provision handler whose row is *owner*'s and whose 202 may be the
    dedupe answer for a row that was already in flight."""
    from umrs.api import endpoints as api

    calls: list[Any] = []

    async def fake(**kwargs: Any) -> Any:
        calls.append(kwargs)
        job = "in-flight" if reused else f"job-{len(calls)}"
        if registry.get_by_job_id(job) is None:
            registry.register(
                project_id="project-special",
                model="hmae",
                job_id=job,
                host="n",
                port=1,
                metadata={"owner_id": owner},
            )
        body = {"status": "provisioning", "job_id": job, "retry_after": 30}
        return JSONResponse(content={**body, "reused": True} if reused else body, status_code=202)

    monkeypatch.setattr(api, "provision_endpoint", fake)
    return calls


def test_dedupe_returned_row_not_tagged(roster, catalog, registry, site, monkeypatch):
    """The handler's dedupe answers 202 + the job id of a row already in
    flight (one this ensure's router did not see): the run did not start
    it, so it does not claim it."""
    _answering(monkeypatch, registry, reused=True)

    (row,) = _ensure([_vision_step()])

    assert row["outcome"] == "reused"
    assert ensure.STARTED_BY_RUN_KEY not in registry.get_by_job_id("in-flight").metadata


def test_foreign_owner_row_not_tagged(roster, catalog, registry, site, monkeypatch):
    _answering(monkeypatch, registry, owner="bob")

    (row,) = _ensure([_vision_step()])

    assert row["outcome"] == "provisioned"
    assert ensure.STARTED_BY_RUN_KEY not in registry.get_by_job_id("job-1").metadata


def test_a_row_created_before_the_call_is_not_tagged(roster, catalog, registry, site, monkeypatch):
    _answering(monkeypatch, registry)
    registry.register(
        project_id="other",
        model="x",
        job_id="job-1",
        host="n",
        port=1,
        metadata={"owner_id": "alice"},
    )  # the id the handler answers, registered before the ensure began

    _ensure([_vision_step()])

    assert ensure.STARTED_BY_RUN_KEY not in registry.get_by_job_id("job-1").metadata


def test_unknown_variant_refused_not_provisioned(roster, roster_file, catalog, provisions, site):
    roster_file({"model": "hmae", "name": "128k"})

    (row,) = _ensure([_vision_step(endpoint={"variant": "64k"})])

    assert (provisions, row["outcome"], row["steps"]) == ([], "refused", ["seg"])
    assert "unknown variant '64k'" in row["error"]


def test_a_variant_is_only_a_label_without_a_roster(roster, catalog, provisions, site):
    (row,) = _ensure([_vision_step(endpoint={"variant": "64k"})])

    assert (row["outcome"], provisions[0]["request"].variant) == ("provisioned", "64k")


def test_a_variant_served_under_an_alias_is_known(roster, roster_file, catalog, provisions, site):
    """The roster's ``aliases`` serve the same variants under another name."""
    roster_file({"model": "hmae-recipe", "name": "128k", "aliases": ["hmae"]})

    (row,) = _ensure([_vision_step(endpoint={"variant": "128k"})])

    assert (row["outcome"], provisions[0]["request"].variant) == ("provisioned", "128k")


def test_has_usable_endpoint_variant_aware(catalog, registry):
    """A live row of another variant does not count for a step that asks
    for one; before, any row of the model did."""
    _ready(registry, "v1", project="project-special", model="hmae")
    registry.get_by_job_id("v1").variant = "128k"
    router = _router()

    assert router.has_usable_endpoint(["hmae"], "project-special") is True
    assert router.has_usable_endpoint(["hmae"], "project-special", variant="128k") is True
    assert router.has_usable_endpoint(["hmae"], "project-special", variant="64k") is False


def test_row_with_90s_left_does_not_suppress_2h_ensure(
    roster, catalog, provisions, registry, site, monkeypatch
):
    from datetime import timedelta

    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    registry.register(
        project_id="project-special",
        model="hmae",
        job_id="short",
        host="n",
        port=1,
        metadata={"hard_deadline": True, "serve_sec": 1800, "serve_ceiling_sec": 1800},
    )
    row = registry.mark_ready("short")
    row.expires_at = datetime.utcnow() + timedelta(seconds=90)

    (result,) = _ensure([_vision_step(endpoint={"serve": "2h"})])

    assert (result["outcome"], provisions[0]["request"].serve_sec) == ("provisioned", 7200)
    # Routing still uses the short row while it serves (planning only).
    decision = _router().resolve(StepSpec.from_dict(_vision_step()), project_id="project-special")
    assert decision.endpoint_id == "short"


def _hard_row(registry, job: str, *, serve_sec: int, left_sec: int | None) -> None:
    """A hard-deadline row of hmae; READY with *left_sec* of its window
    left, or still PROVISIONING (clock not started) when *left_sec* is None."""
    from datetime import timedelta

    registry.register(
        project_id="project-special",
        model="hmae",
        job_id=job,
        host="n",
        port=1,
        ttl_sec=0,  # as a provision registers it: no expiry until its first READY
        metadata={"hard_deadline": True, "serve_sec": serve_sec, "serve_ceiling_sec": serve_sec},
    )
    if left_sec is not None:
        row = registry.mark_ready(job)
        row.expires_at = datetime.utcnow() + timedelta(seconds=left_sec)


def test_starting_short_window_row_does_not_suppress_longer_ensure(
    roster, catalog, provisions, registry, site, monkeypatch
):
    """Before, a row whose clock had not started (no ``expires_at``) always
    counted as long enough: ``up --for 10m`` still PROVISIONING swallowed a
    step's ``serve: 2h``."""
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    _hard_row(registry, "short", serve_sec=600, left_sec=None)

    (result,) = _ensure([_vision_step(endpoint={"serve": "2h"})])

    assert (result["outcome"], provisions[0]["request"].serve_sec) == ("provisioned", 7200)


def test_starting_row_with_the_whole_window_suppresses_ensure(
    roster, catalog, provisions, registry, site, monkeypatch
):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    _hard_row(registry, "long", serve_sec=7200, left_sec=None)

    assert _ensure([_vision_step(endpoint={"serve": "2h"})]) == [] and provisions == []


def test_serve_above_ceiling_reuses_a_row_at_the_ceiling(
    roster, catalog, provisions, registry, site, monkeypatch
):
    """Before, the floor was the unclamped ``serve`` (1d): no row on an 8h
    site could ever have it left, so every trigger started another one."""
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    site(run_endpoint_max_sec=8 * 3600)
    _hard_row(registry, "fresh", serve_sec=8 * 3600, left_sec=8 * 3600 - 5)

    assert _ensure([_vision_step(endpoint={"serve": "1d"})]) == [] and provisions == []


def test_a_barely_used_row_suppresses_ensure(
    roster, catalog, provisions, registry, site, monkeypatch
):
    """Before, a row that had served one minute of a 2h window counted as
    too short, and a second endpoint started."""
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    _hard_row(registry, "used", serve_sec=7200, left_sec=7200 - 5 * 60)

    assert _ensure([_vision_step(endpoint={"serve": "2h"})]) == [] and provisions == []


def _run_started_row(registry, job: str, *, owner: str, model: str = "other") -> None:
    registry.register(
        project_id="project-special",
        model=model,
        job_id=job,
        host="n",
        port=1,
        metadata={"owner_id": owner, ensure.STARTED_BY_RUN_KEY: "wf-earlier"},
    )


def test_per_user_cap_refuses_by_name(roster, catalog, provisions, registry, site):
    """Before, ``run_endpoint_max_per_user`` was read by nothing: any number
    of run-started endpoints started per user."""
    site(run_endpoint_max_per_user=1)
    _run_started_row(registry, "held", owner="alice")

    (row,) = _ensure([_vision_step(endpoint={"serve": "1h"})])

    assert (provisions, row["outcome"]) == ([], "refused")
    assert "per-user cap of 1" in row["error"]


def test_per_user_cap_counts_only_the_users_live_run_rows(
    roster, catalog, provisions, registry, site
):
    site(run_endpoint_max_per_user=1)
    _run_started_row(registry, "bobs", owner="bob")
    _run_started_row(registry, "gone", owner="alice")
    registry.get_by_job_id("gone").status = EndpointStatus.TERMINATED
    registry.register(  # alice's own `endpoint up`: not run-started
        project_id="project-special",
        model="other",
        job_id="manual",
        host="n",
        port=1,
        metadata={"owner_id": "alice"},
    )

    (row,) = _ensure([_vision_step(endpoint={"serve": "1h"})])

    assert row["outcome"] == "provisioned"


def test_no_per_user_cap_by_default(roster, catalog, provisions, registry, site):
    for i in range(3):
        _run_started_row(registry, f"held-{i}", owner="alice")

    (row,) = _ensure([_vision_step(endpoint={"serve": "1h"})])

    assert row["outcome"] == "provisioned"


def test_router_routes_a_variant_step_to_its_variant_row(catalog, registry, monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    _ready(registry, "plain", project="project-special", model="hmae")
    _ready(registry, "long", project="project-special", model="hmae")
    registry.get_by_job_id("long").variant = "128k"

    step = StepSpec.from_dict(_vision_step(endpoint={"variant": "128k"}))
    decision = _router().resolve(step, project_id="project-special")

    assert decision.endpoint_id == "long"


def test_router_without_a_variant_is_unchanged(catalog, registry, monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    _ready(registry, "long", project="project-special", model="hmae")
    registry.get_by_job_id("long").variant = "128k"

    decision = _router().resolve(StepSpec.from_dict(_vision_step()), project_id="project-special")

    assert decision.endpoint_id == "long"


def test_a_variant_step_does_not_wait_for_another_variant(catalog, registry, monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    registry.register(
        project_id="project-special",
        model="hmae",
        job_id="p-other",
        host="n",
        port=1,
        variant="64k",
    )
    step = StepSpec.from_dict(_vision_step(endpoint={"variant": "128k"}))

    with pytest.raises(sr.StepRoutingError, match="no matching active endpoint"):
        _router().resolve(step, project_id="project-special")


def test_a_malformed_block_still_starts_the_default_endpoint(roster, catalog, provisions, site):
    """An older registration may carry a block the upload now refuses: the
    ensure logs it and starts the step's endpoint with the defaults."""
    (row,) = _ensure([_vision_step(endpoint={"serve": "soon"})])

    assert (row["outcome"], row["serve_sec"]) == ("provisioned", 4 * 3600)


# ── gated runs, agent overrides, refusal surfacing ─────────────────────────


def test_gated_intent_run_starts_no_endpoint():
    """ADR-112 B2: a run under the person's own account (a signed intent or
    a grant) starts no endpoint; before, the prelaunch ignored the intent."""
    from umrs.server.workflow_registry_handler import _endpoint_prelaunch

    hook = _endpoint_prelaunch(
        {"steps": [_vision_step()]},
        _router(),
        "alice",
        "project-special",
        params={},
        intent={"id": "i1", "b64": "x", "signature": "y"},
    )
    assert hook is None


def test_prelaunch_applies_the_trigger_overrides(roster, catalog, provisions, site):
    from umrs.server.workflow_registry_handler import _endpoint_prelaunch

    record = types.SimpleNamespace(execution_id=RUN, results={})
    params = {"endpoint_overrides": {"serve_sec": 900, "keep": "window"}}
    _endpoint_prelaunch({"steps": [_vision_step()]}, _router(), "alice", "project-special", params)(
        record
    )

    (row,) = record.results["_endpoint_ensure"]
    assert (provisions[0]["request"].serve_sec, row["keep"]) == (900, "window")


def test_agent_origin_overrides_refused(site):
    from umrs.server.run_endpoint_listing import EndpointPlanRefused, trigger_endpoint_plan

    params = {"endpoint_overrides": {"serve_sec": 1800}}
    with pytest.raises(EndpointPlanRefused) as refused:
        trigger_endpoint_plan({"steps": [_vision_step()]}, params, {"_origin_session_id": "ses_1"})
    assert refused.value.code == "workflows.endpoint_overrides_need_provision"
    # The same trigger by the person (no session) is accepted.
    echo = trigger_endpoint_plan({"steps": [_vision_step()]}, params, {})
    assert echo["endpoint_overrides_applied"] is True


def test_routing_error_names_refused_endpoint(probe, tmp_path):
    """Routing runs first; a step that then fails names the refused start
    of its endpoint (before: only "no matching active endpoint")."""
    refused = {
        "steps": ["seg"],
        "model": "hmae",
        "variant": "128k",
        "outcome": "refused",
        "error": "unknown variant '128k' of hmae on this site",
    }

    def prelaunch(record: Any) -> None:
        record.results["_endpoint_ensure"] = [refused]

    never = sr.StepRouter(find_models=lambda *_a: [VISION], find_endpoint=lambda *_a: None)
    record = _run(never, tmp_path, prelaunch=prelaunch)

    assert record.status == "failed"
    assert "no matching active endpoint" in str(record.error)
    assert "endpoint for hmae[128k] was refused: unknown variant" in str(record.error)


def test_model_only_step_runs_via_fallback_when_ensure_refused(probe, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://fallback")
    record = get_execution_registry().create(workflow_name="w", user_id="alice")
    step = {"name": "seg", "entrypoint": "_ensure_probe:_Seg", "model": "gpt-x"}

    def prelaunch(rec: Any) -> None:
        rec.results["_endpoint_ensure"] = [
            {"steps": ["seg"], "model": "gpt-x", "outcome": "refused", "error": "quota"}
        ]

    run_workflow_record(
        record,
        source_path=str(tmp_path),
        workflow_json={"name": "w", "steps": [step]},
        router=sr.StepRouter(find_models=lambda *_a: [], find_endpoint=lambda *_a: None),
        prelaunch=prelaunch,
    )

    assert record.status == "succeeded", record.error
    assert record.results["_routing"]["seg"]["api_base"] == "http://fallback"


# ── ADR-123 slice 2: a keep=run row gets its release row and the run's lease ──


def test_run_started_keep_run_row_gets_release_row_and_lease(
    roster, catalog, provisions, registry, site
):
    """Before, the run only tagged the row: nothing could ever release it."""
    ensure.ensure_step_endpoints(
        [_vision_step()],
        router=_router(),
        project_id="project-special",
        user_id="alice",
        execution_id=RUN,
        dispatch_token="tok-1",
    )

    store = registry.run_release
    release = store.get("job-1")
    assert release is not None
    assert (release.state, release.started_by_run, release.dispatch_token) == ("run", RUN, "tok-1")
    assert (release.owner_id, release.project_id) == ("alice", "project-special")
    assert [(lease.execution_id, lease.dispatch_token) for lease in store.leases("job-1")] == [
        (RUN, "tok-1")
    ]


def test_keep_window_row_gets_no_release_row(roster, catalog, provisions, registry, site):
    _ensure([_vision_step(endpoint={"keep": "window"})])

    assert ensure.STARTED_BY_RUN_KEY in registry.get_by_job_id("job-1").metadata
    assert registry.run_release.get("job-1") is None
    assert registry.run_release.leases("job-1") == []


def test_untagged_rows_get_no_release_row(roster, catalog, registry, site, monkeypatch):
    """A dedupe answer (a row the run did not start) is never released."""
    _answering(monkeypatch, registry, reused=True)

    _ensure([_vision_step()])

    assert registry.run_release.get("in-flight") is None


def test_service_replica_never_gets_a_release_row(roster, catalog, provisions, registry):
    roster(SVC_ENTRY)
    catalog(VISION, SAM3)

    _ensure([_vision_step(model="svc-vision2")])

    assert registry.run_release.get("job-1") is None


def test_a_janitor_claim_right_after_mark_finds_the_starters_lease(
    roster, catalog, provisions, registry, site, monkeypatch
):
    """Review 2026-12-05: the release row and the starter's lease were two
    store calls; a janitor pass between them (the row is new: nothing in
    flight, never used) claimed and stopped the row the run just started."""
    store = registry.run_release
    mark = store.mark_run_started
    claims: list[bool] = []

    def mark_then_janitor(job: str, *args: Any, **kwargs: Any) -> None:
        mark(job, *args, **kwargs)
        claims.append(store.claim(job))  # what the pass does on an idle row

    monkeypatch.setattr(store, "mark_run_started", mark_then_janitor)

    _ensure_with([_vision_step()], dispatch_token="tok-1")

    assert claims == [False]
    assert store.get("job-1").state == "run"


def test_a_reused_answer_gets_this_runs_lease(roster, catalog, registry, site, monkeypatch):
    """Review 2026-12-05: a dedupe answer (another run's in-flight row) got
    no lease from this run, so the other run's end stopped the row this run
    was waiting for."""
    _answering(monkeypatch, registry, reused=True)  # registers the row
    # The other run's release row (written once its own ensure returned).
    registry.run_release.mark_run_started(
        "in-flight", "wf-other", "tok-o", "alice", "project-special", "run"
    )

    (row,) = _ensure_with([_vision_step()], dispatch_token="tok-1")

    assert (row["outcome"], row["job_id"]) == ("reused", "in-flight")
    leases = registry.run_release.leases("in-flight")
    assert [(x.execution_id, x.dispatch_token) for x in leases] == [(RUN, "tok-1")]
    assert registry.run_release.claim("in-flight") is False


def test_a_reused_untracked_answer_writes_no_lease(roster, catalog, registry, site, monkeypatch):
    _answering(monkeypatch, registry, reused=True)

    _ensure_with([_vision_step()], dispatch_token="tok-1")

    assert registry.run_release.leases("in-flight") == []


def test_a_store_error_does_not_fail_the_ensure(
    roster, catalog, provisions, registry, site, monkeypatch
):
    class _Broken:
        def mark_run_started(self, *_a: Any, **_k: Any) -> None:
            raise RuntimeError("store down")

    monkeypatch.setattr(registry, "_run_release", _Broken())

    (row,) = _ensure([_vision_step()])

    assert (row["outcome"], row["job_id"]) == ("provisioned", "job-1")
    assert ensure.STARTED_BY_RUN_KEY in registry.get_by_job_id("job-1").metadata


def test_prelaunch_passes_the_records_dispatch_token(roster, catalog, provisions, registry, site):
    from umrs.server.workflow_registry_handler import _endpoint_prelaunch

    record = types.SimpleNamespace(execution_id=RUN, results={}, dispatch_token="tok-9")
    _endpoint_prelaunch({"steps": [_vision_step()]}, _router(), "alice", "project-special")(record)

    assert registry.run_release.get("job-1").dispatch_token == "tok-9"


# ── ADR-123 slice 3: the run's endpoint plan, on the production hooks ─────

LEASES_SEEN: list[list[str]] = []


class _LeaseTail(Step):
    """A later step: the leases the run still holds on ``j1`` meanwhile."""

    name = "tail"

    def run(self, _ctx: StepContext) -> StepResult:
        from umrs.orchestrator.endpoint_registry import get_registry

        leases = get_registry().run_release.leases("j1")
        LEASES_SEEN.append(sorted(le.execution_id for le in leases))
        return StepResult(extra={})


def _plan_factory(steps: list[dict[str, Any]]) -> Any:
    from umrs.server.workflow_registry_handler import _endpoint_plan_factory

    return _endpoint_plan_factory({"steps": steps}, _router(), "alice", "project-special")


def _plan_initial(steps: list[dict[str, Any]], record: Any) -> Any:
    from umrs.server.run_endpoint_plan import plan_from_steps

    plan = plan_from_steps(_plan_factory(steps), record, steps)
    plan.initial()
    return plan


def test_a_gated_step_endpoint_waits_for_the_gate_on_the_production_hooks(
    roster, catalog, provisions, registry, site
):
    steps = [{"name": "approve", "gate": True}, _vision_step(depends_on=["approve"])]
    record = types.SimpleNamespace(execution_id=RUN, dispatch_token="t1", results={})

    plan = _plan_initial(steps, record)

    assert (provisions, record.results[ensure.ENSURE_RESULTS_KEY]) == ([], [])
    plan.step_done("approve", None, True)
    assert [r["job_id"] for r in record.results[ensure.ENSURE_RESULTS_KEY]] == ["job-1"]


def test_redispatch_refires_idempotently(roster, catalog, provisions, registry, site):
    """A re-dispatch (new token) rebuilds the plan: it leases the row the
    first dispatch started and starts no second one."""
    steps = [_vision_step()]
    first = types.SimpleNamespace(execution_id=RUN, dispatch_token="tok-1", results={})
    again = types.SimpleNamespace(execution_id=RUN, dispatch_token="tok-2", results={})

    _plan_initial(steps, first)
    _plan_initial(steps, again)

    assert len(provisions) == 1
    assert sorted(le.dispatch_token for le in registry.run_release.leases("job-1")) == [
        "tok-1",
        "tok-2",
    ]


def test_last_consumer_drops_the_runs_lease_before_the_run_ends(
    probe, roster, catalog, registry, site, tmp_path
):
    """Slice 2 held every lease until the run's end, so a row only the first
    step needs could not be released while a long tail ran."""
    sys.modules["_ensure_probe"]._LeaseTail = _LeaseTail  # type: ignore[attr-defined]
    LEASES_SEEN.clear()
    _ready(registry, "j1", project="project-special", model="hmae")
    registry.run_release.mark_run_started(
        "j1", "wf-earlier", "tok-e", "alice", "project-special", "run"
    )
    steps = [
        _vision_step(entrypoint="_ensure_probe:_Seg"),
        {"name": "tail", "entrypoint": "_ensure_probe:_LeaseTail", "depends_on": ["seg"]},
    ]
    record = get_execution_registry().create(workflow_name="w", user_id="alice")

    run_workflow_record(
        record,
        source_path=str(tmp_path),
        workflow_json={"name": "w", "steps": steps},
        router=_router(),
        project_id="project-special",
        user_id="alice",
        endpoint_plan=_plan_factory(steps),
    )

    assert record.status == "succeeded", record.error
    assert record.results["_routing"]["seg"]["endpoint_id"] == "j1"
    assert LEASES_SEEN == [[]]


def test_a_redispatch_starts_a_fresh_list_of_ensure_rows(
    roster, catalog, provisions, registry, site
):
    """A re-dispatched record carries its results back from the store: an
    earlier dispatch's refusal must not stay among this dispatch's rows
    (it would name a refusal in a step error the new ensure fixed)."""
    stale = {"model": "hmae", "outcome": "refused", "steps": ["seg"], "error": "cap"}
    record = types.SimpleNamespace(
        execution_id=RUN,
        dispatch_token="tok-2",
        results={ensure.ENSURE_RESULTS_KEY: [stale]},
    )

    _plan_initial([_vision_step()], record)

    rows = record.results[ensure.ENSURE_RESULTS_KEY]
    assert [r["outcome"] for r in rows] == ["provisioned"]


def test_refusal_note_follows_the_newest_row_of_the_step():
    """A catch-up that started the endpoint after a refusal: the step's
    error must not name the earlier refusal."""
    refused = {"model": "hmae", "outcome": "refused", "steps": ["seg"], "error": "cap"}
    started = {"model": "hmae", "outcome": "provisioned", "steps": ["seg"]}

    assert ensure.refusal_note([refused, started], "seg") == ""
    assert "was refused: cap" in ensure.refusal_note([started, refused], "seg")


def test_a_gated_step_starts_nothing_at_run_start_through_the_prelaunch(
    roster, catalog, provisions
):
    """Through the API both versions share: before slice 3 the run-start
    hook started a gated step's endpoint before anyone approved."""
    from umrs.server.workflow_registry_handler import _endpoint_prelaunch

    steps = [{"name": "approve", "gate": True}, _vision_step(depends_on=["approve"])]
    record = types.SimpleNamespace(execution_id=RUN, dispatch_token="t1", results={})

    _endpoint_prelaunch({"steps": steps}, _router(), "alice", "project-special")(record)

    assert provisions == []


def test_a_live_dispatch_attaches_without_a_plan(monkeypatch):
    """A second dispatch of a run still running here attaches: no plan and
    no endpoint started (ADR-123 3D)."""
    from umrs.server import workflow_registry_handler as handler

    live = types.SimpleNamespace(execution_id="wf-live")
    monkeypatch.setattr(
        handler,
        "_workflow_run_context",
        lambda *_a, **_k: ("/src", {"steps": [_vision_step()]}, 1),
    )
    monkeypatch.setattr(get_execution_registry(), "running_here", lambda _eid: live)

    def no_plan(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("an attach builds no endpoint plan")

    monkeypatch.setattr(handler, "_endpoint_plan_factory", no_plan)

    record, _src, _n = handler._launch_workflow_from_catalog(
        workflow_name="w", client_id="alice", params={}, execution_id="wf-live"
    )

    assert record is live
