"""The janitor stops an endpoint its run no longer needs (ADR-123 slice 2, 2E/2F).

A row a workflow run started with ``endpoint.keep: run`` has a release row in
state ``run``. Runners only lease; the janitor's run-release pass settles the
leases through the run-state oracle, skips busy rows, claims the row and
stops it through ``service.deprovision`` (never ``backend.cleanup`` by the
surrogate id). Rows nobody started, kept rows, service replicas and rows a
person reused are never stopped.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.orchestrator.base import JobStatus
from umrs.orchestrator.co_serve import CO_SERVED_BY_KEY
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus
from umrs.orchestrator.janitor import Janitor, JanitorConfig
from umrs.orchestrator.run_release_pass import RunState
from umrs.orchestrator.service_controller import DIGEST_KEY

PROJECT = "proj-a"
RUN = "wf-run-1"
TOKEN = "tok-1"


class _Oracle:
    """``(execution_id, token) -> RunState``; unlisted runs are ACTIVE."""

    def __init__(self) -> None:
        self.states: dict[tuple[str, str], RunState] = {}

    def __call__(self, execution_id: str, token: str) -> RunState:
        return self.states.get((execution_id, token), RunState.ACTIVE)


class _Stopper:
    """Fake ``service.deprovision``: answers *outcome* (GONE removes the row)."""

    def __init__(self, registry: EndpointRegistry, outcome: str = "gone") -> None:
        self.registry = registry
        self.outcome = outcome
        self.calls: list[str] = []

    async def __call__(self, job_id: str) -> str:
        self.calls.append(job_id)
        self.registry.update_metadata(job_id, {"deprovision_requested_at": "now"})
        if self.outcome == "gone":
            self.registry.remove(job_id)
        return self.outcome


class _Backend:
    def __init__(self, status: JobStatus = JobStatus.RUNNING) -> None:
        self.status = status
        self.status_calls: list[str] = []
        self.cleanup_calls: list[str] = []

    async def get_job_status(self, job_id: str) -> Any:
        self.status_calls.append(job_id)
        return SimpleNamespace(job_id=job_id, status=self.status, endpoint=None)

    async def cleanup(self, job_id: str, **_kw: Any) -> None:
        self.cleanup_calls.append(job_id)
        self.status = JobStatus.STOPPED


def _config(**overrides: Any) -> JanitorConfig:
    off = {
        "enable_ttl_cleanup": False,
        "enable_orphan_cleanup": False,
        "enable_stuck_cleanup": False,
        "enable_liveness_cleanup": False,
        "enable_failed_retention": False,
        "enable_partition_move": False,
        "enable_engine_probe": False,
        "enable_ttl_auto_extend": False,
        "run_release_linger_sec": 300,
        "run_lease_unknown_grace_sec": 1800,
    }
    off.update(overrides)
    return JanitorConfig(**off)


@pytest.fixture
def registry() -> EndpointRegistry:
    return EndpointRegistry()


@pytest.fixture
def oracle() -> _Oracle:
    return _Oracle()


@pytest.fixture
def janitor(registry, oracle) -> Janitor:
    jan = Janitor(config=_config(), registry=registry, backend=_Backend())
    jan.set_run_state(oracle)
    jan.deprovision_fn = _Stopper(registry)
    return jan


def _row(
    registry: EndpointRegistry,
    job: str = "j1",
    *,
    status: EndpointStatus = EndpointStatus.READY,
    **metadata: Any,
) -> Any:
    registry.register(
        project_id=PROJECT,
        model="m",
        job_id=job,
        host="node",
        port=8000,
        backend="slurm",
        ttl_sec=0,
        metadata={"owner_id": "alice", **metadata},
    )
    row = registry.get_by_job_id(job)
    row.status = status
    return row


def _started(registry: EndpointRegistry, job: str = "j1", *, keep: str = "run") -> None:
    registry.run_release.mark_run_started(job, RUN, TOKEN, "alice", PROJECT, keep)


def _lease(registry, job="j1", run=RUN, token=TOKEN, project=PROJECT) -> str:
    return registry.run_release.add_lease(job, run, token, project)


def _pass(janitor: Janitor) -> int:
    return asyncio.run(janitor.run_once()).runs_released


# ── the release itself ──────────────────────────────────────────────────


def test_last_consumer_drops_lease_then_janitor_stops(janitor, registry):
    """Before slice 2 nothing ever stopped a keep=run row before its window."""
    _row(registry)
    _started(registry)
    _lease(registry)

    assert _pass(janitor) == 0  # the run still leases it
    assert registry.get_by_job_id("j1") is not None

    registry.run_release.drop_leases_of(RUN, TOKEN)  # the run ended
    assert _pass(janitor) == 1

    assert janitor.deprovision_fn.calls == ["j1"]
    assert registry.get_by_job_id("j1") is None
    assert registry.run_release.get("j1") is None


def test_keep_window_never_released(janitor, registry):
    _row(registry)
    _started(registry, keep="window")  # no release row at all

    assert _pass(janitor) == 0
    assert janitor.deprovision_fn.calls == []


def test_kept_row_never_released(janitor, registry):
    _row(registry)
    _started(registry)
    registry.run_release.keep("j1", "alice", "kept")

    assert _pass(janitor) == 0
    assert janitor.deprovision_fn.calls == []


def test_row_started_by_other_run_not_released(janitor, registry, oracle):
    """Another run of the project leasing the row keeps it, whoever started it."""
    _row(registry)
    _started(registry)
    _lease(registry, run="wf-other", token="tok-o")

    assert _pass(janitor) == 0
    assert janitor.deprovision_fn.calls == []


def test_untagged_row_never_released(janitor, registry):
    _row(registry)  # no release row: a person's, or another feature's

    assert _pass(janitor) == 0
    assert janitor.deprovision_fn.calls == []


def test_service_replica_never_released_or_leased(janitor, registry):
    _row(registry, **{DIGEST_KEY: "sha256:abc"})

    assert _lease(registry) == "untracked"  # no lease is written
    registry.run_release.mark_run_started("j1", RUN, TOKEN, "alice", PROJECT, "run")
    assert _pass(janitor) == 0  # even a (wrong) release row never stops it
    assert janitor.deprovision_fn.calls == []


@pytest.mark.parametrize(
    "status",
    [EndpointStatus.FAILED, EndpointStatus.EXPIRED, EndpointStatus.TERMINATED],
)
def test_ended_row_left_to_retention_not_drained(janitor, registry, status):
    """Review 2026-12-05: an ended run-started row was flipped to DRAINING,
    deprovisioned and removed at once, bypassing the ended-row retention."""
    _row(registry, status=status, error="boom")
    _started(registry)  # the run ended: no lease

    assert _pass(janitor) == 0

    assert janitor.deprovision_fn.calls == []
    row = registry.get_by_job_id("j1")
    assert row is not None and row.status == status
    assert registry.run_release.get("j1") is None  # nothing left to release


def test_co_row_lease_blocks_primary_release(janitor, registry):
    from umrs.orchestrator.run_release_store import physical_job_id

    _row(registry, "prim")
    co = _row(registry, "co-1", **{CO_SERVED_BY_KEY: "prim"})
    _started(registry, "prim")
    _lease(registry, physical_job_id(co))  # the step routed to the co row

    assert _pass(janitor) == 0
    assert janitor.deprovision_fn.calls == []


def test_other_project_lease_does_not_block(janitor, registry):
    _row(registry)
    _started(registry)
    _lease(registry, run="wf-x", token="t", project="proj-b")

    assert _pass(janitor) == 1


# ── leases of runs that ended or are unknown ─────────────────────────────


def test_ended_run_lease_is_pruned_then_row_stopped(janitor, registry, oracle):
    _row(registry)
    _started(registry)
    _lease(registry)
    oracle.states[(RUN, TOKEN)] = RunState.TERMINAL

    assert _pass(janitor) == 1


def test_unknown_run_keeps_lease_within_grace(janitor, registry, oracle):
    """A run the oracle cannot find may still come back (durable requeue)."""
    _row(registry)
    _started(registry)
    _lease(registry)
    oracle.states[(RUN, TOKEN)] = RunState.UNKNOWN

    assert _pass(janitor) == 0
    (lease,) = registry.run_release.leases("j1")
    assert lease.unknown_since is not None
    assert _pass(janitor) == 0  # still within the grace
    assert janitor.deprovision_fn.calls == []


def test_unknown_run_pruned_after_grace(janitor, registry, oracle):
    _row(registry)
    _started(registry)
    _lease(registry)
    oracle.states[(RUN, TOKEN)] = RunState.UNKNOWN
    old = datetime.now(timezone.utc) - timedelta(seconds=1801)
    registry.run_release.set_unknown_since("j1", RUN, TOKEN, old)

    assert _pass(janitor) == 1


def test_active_again_clears_unknown_since(janitor, registry, oracle):
    _row(registry)
    _started(registry)
    _lease(registry)
    registry.run_release.set_unknown_since("j1", RUN, TOKEN, datetime.now(timezone.utc))

    assert _pass(janitor) == 0
    (lease,) = registry.run_release.leases("j1")
    assert lease.unknown_since is None


def test_no_oracle_leaves_leases_alone(registry):
    jan = Janitor(config=_config(), registry=registry, backend=_Backend())
    jan.deprovision_fn = _Stopper(registry)
    _row(registry)
    _started(registry)
    _lease(registry)

    assert _pass(jan) == 0
    assert len(registry.run_release.leases("j1")) == 1


def test_an_oracle_error_counts_as_unknown(janitor, registry):
    def broken(*_a: Any) -> RunState:
        raise RuntimeError("registry down")

    janitor.set_run_state(broken)
    _row(registry)
    _started(registry)
    _lease(registry)

    assert _pass(janitor) == 0
    assert registry.run_release.leases("j1")[0].unknown_since is not None


# ── busy guard ───────────────────────────────────────────────────────────


def test_busy_row_not_claimed(janitor, registry):
    row = _row(registry)
    _started(registry)
    row.active_requests = 1

    assert _pass(janitor) == 0
    assert registry.run_release.get("j1").state == "run"


def test_recently_used_row_not_claimed(janitor, registry):
    row = _row(registry)
    _started(registry)
    row.last_used_at = datetime.utcnow() - timedelta(seconds=30)

    assert _pass(janitor) == 0
    assert registry.run_release.get("j1").state == "run"

    row.last_used_at = datetime.utcnow() - timedelta(seconds=301)
    assert _pass(janitor) == 1


def test_busy_co_row_keeps_the_primary(janitor, registry):
    _row(registry, "prim")
    co = _row(registry, "co-1", **{CO_SERVED_BY_KEY: "prim"})
    _started(registry, "prim")
    co.active_requests = 2

    assert _pass(janitor) == 0


def test_pass_disabled_by_config(registry, oracle):
    jan = Janitor(config=_config(enable_run_release=False), registry=registry, backend=_Backend())
    jan.set_run_state(oracle)
    jan.deprovision_fn = _Stopper(registry)
    _row(registry)
    _started(registry)

    assert _pass(jan) == 0
    assert jan.deprovision_fn.calls == []


def test_config_reads_the_release_settings(monkeypatch):
    monkeypatch.setenv("JANITOR_ENABLE_RUN_RELEASE", "false")
    monkeypatch.setenv("JANITOR_RUN_RELEASE_LINGER_SEC", "60")
    monkeypatch.setenv("JANITOR_RUN_LEASE_UNKNOWN_GRACE_SEC", "900")

    config = JanitorConfig.from_env()

    assert (
        config.enable_run_release,
        config.run_release_linger_sec,
        config.run_lease_unknown_grace_sec,
    ) == (False, 60, 900)
    assert JanitorConfig().enable_run_release is True


# ── the stop path: service.deprovision ───────────────────────────────────


class _Ports:
    def release(self, port: int, host: str) -> None:
        pass


def _service(registry: EndpointRegistry, backend: _Backend) -> Any:
    from umrs.orchestrator.readiness import ReadinessConfig, ReadinessPoller
    from umrs.orchestrator.service import OrchestrationService

    return OrchestrationService(
        registry=registry,
        port_manager=_Ports(),
        readiness_poller=ReadinessPoller(ReadinessConfig()),
        backend=backend,
    )


def test_release_uses_deprovision_backend_job_id(registry, oracle):
    """The stop goes through service.deprovision: the backend identity, not
    the surrogate job id, and ``deprovision_requested_at`` is stamped."""
    backend = _Backend()
    service = _service(registry, backend)
    jan = Janitor(config=_config(), registry=registry, backend=backend)
    jan.set_run_state(oracle)
    jan.deprovision_fn = service.deprovision
    row = _row(registry)
    row.backend_job_id = "slurm-77"
    _started(registry)

    assert _pass(jan) == 1
    assert backend.cleanup_calls == ["slurm-77"]
    assert registry.get_by_job_id("j1") is None
    assert registry.run_release.get("j1") is None


def test_claim_marks_the_row_draining(janitor, registry):
    seen: list[str] = []
    _row(registry)
    _started(registry)

    async def look(job_id: str) -> str:
        seen.append(registry.get_by_job_id(job_id).status.value)
        return "stopping"

    janitor.deprovision_fn = look

    assert _pass(janitor) == 0
    assert seen == ["draining"]
    assert registry.run_release.get("j1").state == "releasing"


def test_unachieved_keeps_row_releasing_and_retries(janitor, registry, monkeypatch):
    cancelled: list[str] = []
    monkeypatch.setattr(
        "umrs.jobs.cancel_gateway.cancel_job_best_effort",
        lambda job, **_kw: cancelled.append(job) or True,
    )
    hooks: list[tuple[str, str]] = []
    janitor.set_release_hook(lambda row, outcome: hooks.append((row.job_id, outcome)))
    _row(registry, durable_job_id="dj-1")
    _started(registry)
    janitor.deprovision_fn = _Stopper(registry, "cancellation-unachieved")

    assert _pass(janitor) == 0
    assert registry.run_release.get("j1").state == "releasing"
    assert cancelled == ["dj-1"]
    assert hooks == [("j1", "cancellation-unachieved")]

    janitor.deprovision_fn.outcome = "gone"
    assert _pass(janitor) == 1  # retried, though deprovision_requested_at is set
    assert janitor.deprovision_fn.calls == ["j1", "j1"]
    assert hooks[-1] == ("j1", "gone")


def test_releasing_row_polled_not_recancelled(registry, oracle):
    backend = _Backend(JobStatus.RUNNING)
    jan = Janitor(config=_config(), registry=registry, backend=backend)
    jan.set_run_state(oracle)
    jan.deprovision_fn = _Stopper(registry, "stopping")
    row = _row(registry)
    row.backend_job_id = "slurm-9"
    _started(registry)

    assert _pass(jan) == 0  # STOPPING: the backend still settles
    assert _pass(jan) == 0  # polled
    assert jan.deprovision_fn.calls == ["j1"]
    assert backend.status_calls == ["slurm-9"]

    backend.status = JobStatus.STOPPED
    assert _pass(jan) == 1
    assert jan.deprovision_fn.calls == ["j1"]  # never cancelled twice
    assert registry.get_by_job_id("j1") is None
    assert registry.run_release.get("j1") is None


def test_a_claim_whose_deprovision_never_ran_is_stopped(janitor, registry):
    """The claiming process died before deprovision: no request stamp."""
    _row(registry)
    _started(registry)
    assert registry.run_release.claim("j1") is True

    assert _pass(janitor) == 1
    assert janitor.deprovision_fn.calls == ["j1"]


def test_a_row_gone_elsewhere_forgets_its_release(janitor, registry):
    _started(registry)  # its registry row ended by another path

    assert _pass(janitor) == 0
    assert registry.run_release.get("j1") is None


def test_release_of_provisioning_row_not_resurrected_by_finalize(registry, oracle):
    """C5: a row released while its provision still finalizes stays down."""
    from umrs.orchestrator.readiness import ReadinessResult, ReadinessState
    from umrs.orchestrator.service import ProvisionRequest

    backend = _Backend(JobStatus.PENDING)
    service = _service(registry, backend)
    jan = Janitor(config=_config(), registry=registry, backend=backend)
    jan.set_run_state(oracle)
    jan.deprovision_fn = service.deprovision
    row = _row(registry, status=EndpointStatus.PROVISIONING)
    row.backend_job_id = "slurm-5"
    _started(registry)

    async def assigned(*_a: Any, **_k: Any) -> tuple[str, int]:
        await jan.run_once()  # the janitor releases it meanwhile
        backend.status = JobStatus.RUNNING  # a late view: still up
        return "node", 8000

    async def ready(**_k: Any) -> Any:
        return ReadinessResult(
            state=ReadinessState.READY, job_id="j1", host="node", port=8000, models=["m"]
        )

    service._await_assignment = assigned  # type: ignore[method-assign]
    service._wait_for_ready_with_budget = ready  # type: ignore[method-assign]
    backend.cleanup = _settling_cleanup(backend)  # type: ignore[method-assign]

    async def finalize() -> Any:
        loop = asyncio.get_running_loop()
        return await service._finalize_provision(
            request=ProvisionRequest(PROJECT, "m"),
            job_id="j1",
            target_host="pending",
            actual_host="pending",
            actual_port=8000,
            deadline=loop.time() + 60,
            progress=None,
            start_time=loop.time(),
        )

    asyncio.run(finalize())

    endpoint = registry.get_by_job_id("j1")
    assert endpoint is not None and endpoint.status == EndpointStatus.DRAINING
    assert registry.run_release.get("j1").state == "releasing"


def _settling_cleanup(backend: _Backend) -> Any:
    """A cancel the scheduler has not acted on yet (deprovision: STOPPING)."""

    async def cleanup(job_id: str, force: bool = False) -> None:
        backend.cleanup_calls.append(job_id)
        backend.status = JobStatus.RUNNING

    return cleanup


# ── adoption: a person reusing a run-started row keeps it (2F) ───────────


def _request(run_started: bool = False) -> Any:
    from umrs.api.endpoints import ProvisionRequest

    req = ProvisionRequest(model="m")
    req._run_started = run_started
    return req


def test_warm_reuse_by_other_user_adopts_row(registry, monkeypatch):
    from umrs.api import endpoints as api

    _row(registry)
    _started(registry)

    async def alive(*_a: Any) -> bool:
        return True

    monkeypatch.setattr(api, "_is_backend_job_alive", alive)
    warm = asyncio.run(api._try_warm_reuse(registry, None, PROJECT, _request()))
    api._adopt_reused(registry, warm.job_id, _request(), "bob")

    release = registry.run_release.get("j1")
    assert (release.state, release.kept_by, release.reason) == ("kept", "bob", "reused")


def test_access_and_warm_reuse_adopts_for_a_person(registry, monkeypatch):
    """The provision path itself adopts (FAIL-OLD: the row stayed ``run``)."""
    from umrs.api import endpoints as api

    _row(registry)
    _started(registry)

    async def alive(*_a: Any) -> bool:
        return True

    monkeypatch.setattr(api, "_is_backend_job_alive", alive)
    monkeypatch.setattr("umrs.orchestrator.service.get_orchestration_service", lambda: None)
    raw = SimpleNamespace(headers={}, state=SimpleNamespace())

    _access, warm = asyncio.run(
        api._access_and_warm_reuse(registry, raw, _request(), "bob", PROJECT, False)
    )

    assert warm is not None and warm.job_id == "j1"
    assert registry.run_release.get("j1").state == "kept"


def test_a_runs_ensure_reusing_a_row_does_not_adopt_it(registry):
    from umrs.api import endpoints as api

    _row(registry)
    _started(registry)

    api._adopt_reused(registry, "j1", _request(run_started=True), "bob")

    assert registry.run_release.get("j1").state == "run"


def test_dedupe_answer_to_a_person_adopts_the_row(registry):
    from umrs.api import endpoints as api

    _row(registry, status=EndpointStatus.PROVISIONING)
    _started(registry)

    answer = api._dedupe_in_flight(registry, PROJECT, _request(), "bob")

    assert answer is not None and answer.status_code == 202
    assert registry.run_release.get("j1").state == "kept"


def test_adoption_never_raises(registry, monkeypatch):
    from umrs.api import endpoints as api

    class _Broken:
        def get(self, *_a: Any) -> Any:
            raise RuntimeError("store down")

    _row(registry)
    monkeypatch.setattr(registry, "_run_release", _Broken())

    api._adopt_reused(registry, "j1", _request(), "bob")  # no exception


def test_cleanup_complexity_stays_within_budget():
    """``Janitor._cleanup`` and the release pass stay at or below 9."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        [
            sys.executable,
            str(root / "ratchets" / "complexity_audit.py"),
            "--root",
            str(root),
            "--max-complexity",
            "1",
            "--format",
            "json",
            "src/umrs/orchestrator/janitor.py",
            "src/umrs/orchestrator/run_release_pass.py",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=root,
    )
    report = json.loads(out.stdout)
    scores = {o["function"]: o["complexity"] for o in report["offenders"]}
    assert scores["Janitor._cleanup"] <= 9
    release = {k: v for k, v in scores.items() if "RunReleasePass" in k}
    assert release and max(release.values()) <= 9


def test_a_read_only_registry_releases_nothing(janitor, registry, monkeypatch):
    _row(registry)
    _started(registry)
    monkeypatch.setattr(registry, "_read_only", True)

    assert _pass(janitor) == 0
    assert janitor.deprovision_fn.calls == []


def test_a_store_failure_skips_the_pass(janitor, registry, monkeypatch):
    class _Broken:
        def releasing_rows(self) -> list[Any]:
            raise RuntimeError("store down")

    monkeypatch.setattr(registry, "_run_release", _Broken())

    assert _pass(janitor) == 0  # the cleanup result still comes back
