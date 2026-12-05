"""Real direct/combined startup over the shared store and durable scheduler.

Only the external Postgres service is optional. The runtime, stores, reconciler,
scheduler, plan host and plan-run transitions are real; the venue worker is an
immediate fake, so no sandbox or model runs.
"""

from __future__ import annotations

import contextlib
import os
import queue
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import psycopg2
import pytest
import umrs_r4
from psycopg2.pool import ThreadedConnectionPool
from test_plan_loop_server import UNDECIDED, _loop
from umrs.api import jobs as jobs_api
from umrs.api import loop as loop_api
from umrs.extensions import loader, reset_extension_context
from umrs.jobs.models import AttemptStatus, JobStatus, JobType
from umrs.jobs.store import JobStore
from umrs.knowledge import engine_loop_runner, loop_hosting
from umrs.knowledge.loop import LoopStatus
from umrs.knowledge.loop_store import LoopStore
from umrs.server import durable_job_runtime as djr
from umrs_r4.jobs import plan_run_records as prr
from umrs_r4.knowledge import plan_iteration


def _env_first(*names, default=""):
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def _postgres_dsn() -> str:
    explicit = os.environ.get("UMRS_TEST_DB_URL")
    if explicit:
        return explicit
    if not _env_first("DB_HOST", "POSTGRES_HOST"):
        pytest.skip("direct persisted-loop regression needs a configured test Postgres")
    return psycopg2.extensions.make_dsn(
        host=_env_first("DB_HOST", "POSTGRES_HOST"),
        port=_env_first("DB_PORT", "POSTGRES_PORT", default=5432),
        dbname=_env_first("UMRS_JOBS_DB", "POSTGRES_DB", default="umrs_db"),
        user=_env_first("DB_SUPERUSER", "POSTGRES_USER", default="postgres"),
        password=_env_first("DB_SUPERUSER_PASSWORD", "POSTGRES_PASSWORD", default="postgres"),
        sslmode="disable",
    )


@pytest.fixture(autouse=True)
def _real_r4_registration(monkeypatch):
    point = SimpleNamespace(load=lambda: umrs_r4.register)
    monkeypatch.setenv(loader.ENV, "r4")
    monkeypatch.setattr(loader, "_installed", lambda: {"r4": point})
    reset_extension_context()
    yield
    plan_iteration.configure(None)
    reset_extension_context()


@pytest.fixture
def postgres():
    pool = None
    try:
        pool = ThreadedConnectionPool(1, 8, _postgres_dsn(), connect_timeout=2)
    except psycopg2.OperationalError as exc:
        pytest.skip(f"Postgres unavailable: {type(exc).__name__}")
    yield pool, _postgres_dsn()
    # The durable runtime closes its pool on the normal path.
    with contextlib.suppress(psycopg2.pool.PoolError):
        pool.closeall()


def _prepare_loop_schema(pool) -> None:
    migrations = Path(loop_api.__file__).resolve().parents[1] / "migrations"
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            for name in (
                "0058_research_loops.sql",
                "0082_research_loop_iteration_artifacts.sql",
            ):
                cur.execute((migrations / name).read_text())
        conn.commit()
    finally:
        pool.putconn(conn)


class _CompletedWorkerVenue:
    """A venue whose fake worker commits one successful plan attempt at start."""

    def __init__(self, job_store: JobStore):
        self.job_store = job_store
        self.config = SimpleNamespace(missing=lambda: [])
        self.store = SimpleNamespace(get=lambda _session_id: None)
        self.started: list[str] = []

    def start_plan_run(self, *, owner, project, run_id, run_job_id, **_kwargs):
        assert run_job_id
        self.started.append(run_id)
        opened = prr.open_attempt(
            self.job_store,
            project_id=project,
            user_id=owner,
            run_id=run_id,
            attempt_label=1,
            definition={},
        )
        prr.finish_attempt(
            self.job_store,
            self.job_store.get_job(run_job_id),
            attempt_id=opened.attempt_id,
            status="success",
            summary={"output": {"decision": UNDECIDED}},
        )
        return {"state": "stopped", "reason": "fake worker completed"}

    def status(self, **_kwargs):
        return {"state": "stopped", "reason": "fake worker completed"}


def _seed_interrupted_loop(pool, dsn: str, loop):
    _prepare_loop_schema(pool)
    conn = psycopg2.connect(dsn, connect_timeout=2)
    try:
        LoopStore.sync_pg(conn).save(loop)
    finally:
        conn.close()
    store = JobStore(pool, umrs_instance_id="previous-direct-runtime")
    job_id = store.create_job(
        project_id=loop.project_id,
        user_id=str(loop.metadata["owner_user_id"]),
        job_type=JobType.RESEARCH_LOOP,
        spec={"loop_id": loop.loop_id, "driver": "engine"},
        max_attempts=3,
    )
    store.enqueue_job(job_id)
    attempt_id = store.create_attempt(job_id, backend="research_loop")
    store.mark_attempt_submitted(attempt_id, f"research_loop_job|loop_id={loop.loop_id}")
    store.mark_attempt_running(attempt_id)
    return job_id, attempt_id


def _assert_iteration_completed(loop_id: str) -> None:
    resumed = loop_api.get_loop_store().get(loop_id)
    assert resumed is not None
    assert not loop_api.get_loop_store().is_memory
    assert resumed.status == LoopStatus.STOPPED
    assert resumed.current_iteration == 1
    assert len(resumed.iterations) == 1
    assert resumed.iterations[0].results["plan"]["status"] == "success"


def _assert_shared_store_and_recovery(
    venue, loop, job_id: str, stale_attempt_id: str, pool, runtime
) -> None:
    store = jobs_api.get_optional_job_store()
    assert venue.started == [f"{loop.loop_id}-it1"]
    assert venue.job_store is store is runtime.job_store
    assert store.db_pool is pool
    assert store.get_attempt(stale_attempt_id).status == AttemptStatus.LOST
    assert plan_iteration.configured_host() is not None
    assert store.get_job(job_id).status in (JobStatus.RUNNING, JobStatus.COMPLETED)


def _assert_combined_boot(
    *, app, owned_runtime, sidecar_pool, pool, sidecar_pool_builds, venue, runtime, failures
) -> None:
    assert owned_runtime is None  # reused, so the lifespan must not stop it
    assert (sidecar_pool is pool, app.state.umrs_db_pool is pool) == (True, True)
    assert sidecar_pool_builds == []
    assert jobs_api.get_optional_job_store() is runtime.job_store
    assert venue.job_store is runtime.job_store
    assert failures == {}


def _assert_one_scheduler(runtime) -> None:
    from umrs.jobs.service import get_job_service
    from umrs.orchestrator.durable import DurableOrchestrationService

    assert isinstance(runtime._service, DurableOrchestrationService)
    service = runtime._service.job_service
    assert get_job_service() is service
    scheduler = service._scheduler
    assert (scheduler is not None, scheduler.is_running) == (True, True)
    assert (scheduler._task is not None, scheduler._task.done()) == (True, False)
    runtime_threads = [
        thread for thread in threading.enumerate() if thread.name == "umrs-durable-jobs"
    ]
    assert len(runtime_threads) == 1
    assert djr.get_runtime() is runtime


def _reset_process_state(monkeypatch, pool, dsn: str) -> None:
    monkeypatch.setenv("DATABASE_URL", dsn)
    monkeypatch.delenv("UMRS_DISABLE_DURABLE_RUNTIME", raising=False)
    monkeypatch.setattr(jobs_api, "_job_store", None)
    monkeypatch.setattr(loop_api, "_loop_store", LoopStore.memory())
    monkeypatch.setattr(djr, "_global_runtime", None)
    monkeypatch.setattr(djr, "build_durable_job_db_pool_from_env", lambda: pool)
    monkeypatch.setattr("umrs.api.catalog_store.init_catalog_meta_store", lambda _pool: None)


def test_direct_boot_reconciles_and_runs_a_persisted_plan_loop(postgres, monkeypatch):
    pool, dsn = postgres
    monkeypatch.setenv("UMRS_HTTP_SIDECAR_ENABLED", "false")
    monkeypatch.setattr("umrs.jobs.store.configured_site_name", lambda: "direct-boot-test")
    monkeypatch.setattr(umrs_r4, "init_trust_store", lambda _pool: None)
    _reset_process_state(monkeypatch, pool, dsn)

    loop = _loop(max_iterations=1)
    loop.loop_id = f"direct-boot-{uuid.uuid4().hex[:12]}"
    loop.created_at = datetime.now(timezone.utc).isoformat()
    job_id, stale_attempt_id = _seed_interrupted_loop(pool, dsn, loop)
    venues = []

    def build_venue(actual_pool, *, job_store):
        assert actual_pool is pool
        venue = _CompletedWorkerVenue(job_store)
        venues.append(venue)
        return venue

    monkeypatch.setattr("umrs_r4.api.companion_venue.build_venue_service", build_venue)
    runners: queue.Queue = queue.Queue()
    actual_register = engine_loop_runner.register

    def capture_runner(loop, **kwargs):
        runner = actual_register(loop, **kwargs)
        runners.put(runner)
        return runner

    monkeypatch.setattr(engine_loop_runner, "register", capture_runner)
    previous_wiring = loop_hosting._WIRING
    loop_api._configure_hosting()
    runtime = None
    try:
        runtime = djr.start_durable_job_runtime_from_env(timeout=20)
        assert runtime is not None
        runner = runners.get(timeout=20)
        runner.join(timeout=20)
        assert not runner.is_alive()

        _assert_iteration_completed(loop.loop_id)
        _assert_shared_store_and_recovery(venues[0], loop, job_id, stale_attempt_id, pool, runtime)
        _assert_one_scheduler(runtime)
    finally:
        engine_loop_runner.stop_all(timeout_seconds=5)
        if runtime is not None:
            runtime.shutdown(timeout=5)
        else:
            pool.closeall()
        djr._set_runtime(None)
        jobs_api.set_job_store(None)
        loop_hosting.configure(previous_wiring)


def test_combined_main_then_sidecar_shares_pool_store_startup_and_scheduler(postgres, monkeypatch):
    from umrs.server import http_sidecar

    pool, dsn = postgres
    monkeypatch.setattr("umrs.jobs.store.configured_site_name", lambda: "combined-boot-test")
    _reset_process_state(monkeypatch, pool, dsn)
    trust_startups = []
    monkeypatch.setattr(umrs_r4, "init_trust_store", trust_startups.append)
    second_pool = object()
    sidecar_pool_builds = []
    monkeypatch.setattr(
        "umrs.server.job_tracking_handler.build_durable_job_db_pool_from_env",
        lambda: sidecar_pool_builds.append(second_pool) or second_pool,
    )
    venues = []

    def build_venue(actual_pool, *, job_store):
        assert actual_pool is pool
        venue = _CompletedWorkerVenue(job_store)
        venues.append(venue)
        return venue

    monkeypatch.setattr("umrs_r4.api.companion_venue.build_venue_service", build_venue)
    runtime = None
    try:
        runtime = djr.start_durable_job_runtime_from_env(timeout=20)
        assert runtime is not None
        assert (len(venues), trust_startups) == (1, [pool])

        app = SimpleNamespace(state=SimpleNamespace())
        sidecar_pool = http_sidecar._build_db_pool(app)
        http_sidecar._init_job_store(sidecar_pool)
        failures = http_sidecar._init_extension_startups(sidecar_pool)
        owned_runtime = http_sidecar._start_durable_runtime()

        assert (len(venues), trust_startups) == (1, [pool])
        _assert_combined_boot(
            app=app,
            owned_runtime=owned_runtime,
            sidecar_pool=sidecar_pool,
            pool=pool,
            sidecar_pool_builds=sidecar_pool_builds,
            venue=venues[0],
            runtime=runtime,
            failures=failures,
        )
        _assert_one_scheduler(runtime)
    finally:
        engine_loop_runner.stop_all(timeout_seconds=5)
        if runtime is not None:
            runtime.shutdown(timeout=5)
        else:
            pool.closeall()
        djr._set_runtime(None)
        jobs_api.set_job_store(None)


def _running_frontend_attempt(store: JobStore, label: str) -> tuple[str, str]:
    job_id = store.create_job(
        project_id="drain-test",
        user_id="alice",
        job_type=JobType.FRONTEND_SESSION,
        spec={"session_id": f"{label}-{uuid.uuid4().hex[:12]}"},
        max_attempts=1,
    )
    store.enqueue_job(job_id)
    attempt_id = store.create_attempt(job_id, backend="frontend")
    store.mark_attempt_submitted(attempt_id, "frontend|test")
    store.mark_attempt_running(attempt_id)
    return job_id, attempt_id


def _force_job_status(pool, job_id: str, status: JobStatus) -> None:
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE jobs SET status = %s WHERE job_id = %s",
                (status.value, job_id),
            )
        conn.commit()
    finally:
        pool.putconn(conn)


def test_terminal_drain_settles_only_active_attempt_and_preserves_job_outcome(
    postgres, monkeypatch
):
    from umrs.jobs.store import InvalidTransitionError

    pool, _dsn = postgres
    store = JobStore(pool, umrs_instance_id="terminal-drain-test")
    job_id, attempt_id = _running_frontend_attempt(store, "terminal")
    _force_job_status(pool, job_id, JobStatus.COMPLETED)
    before = store.get_job(job_id)
    outcome = (before.status, before.next_run_at, before.commit_attempt_id)
    terminal_events = []
    monkeypatch.setattr(
        store,
        "fire_job_terminal",
        lambda *args, **kwargs: terminal_events.append((args, kwargs)),
    )

    assert store.settle_terminal_job_attempts_for_drain(job_id, reason="admin drain") == [
        attempt_id
    ]
    after = store.get_job(job_id)
    assert (after.status, after.next_run_at, after.commit_attempt_id) == outcome
    attempt = store.get_attempt(attempt_id)
    assert attempt.status == AttemptStatus.LOST
    assert attempt.ignore_reason == "extension_drain"
    assert "admin drain" in str(attempt.exit_reason)
    assert terminal_events == []
    assert store.settle_terminal_job_attempts_for_drain(job_id) == []
    assert job_id not in store.claim_next_jobs(limit=100)
    with pytest.raises(InvalidTransitionError, match="already terminal"):
        store.cancel_job(job_id)


def test_terminal_settlement_leaves_nonterminal_job_transitions_unchanged(postgres):
    pool, _dsn = postgres
    store = JobStore(pool, umrs_instance_id="terminal-drain-guard-test")
    job_id, attempt_id = _running_frontend_attempt(store, "running")

    assert store.settle_terminal_job_attempts_for_drain(job_id) == []
    assert store.get_job(job_id).status == JobStatus.RUNNING
    assert store.get_attempt(attempt_id).status == AttemptStatus.RUNNING
    store.cancel_job(job_id, reason="test cleanup")
    assert store.get_job(job_id).status == JobStatus.CANCELLED
