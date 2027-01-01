"""Stand-alone durable lifecycle conformance, without external services."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType, RestartPolicy
from umrs.model_registry.models import ModelEntry, ModelScope
from umrs.orchestrator.base import (
    EndpointInfo,
    JobInfo,
    OrchestratorBackend,
)
from umrs.orchestrator.base import (
    JobStatus as BackendJobStatus,
)
from umrs.orchestrator.durable import DurableOrchestrationService
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus
from umrs.orchestrator.ports import PortManager
from umrs.orchestrator.preflight import PreflightResult
from umrs.server.durable_job_runtime import DurableJobRuntime


class _Pool:
    def __init__(self):
        self.store = None

    def getconn(self):
        return _Connection(self.store)

    def putconn(self, conn):
        pass

    def closeall(self):
        pass


class _Connection:
    def __init__(self, store):
        self.store = store

    def cursor(self):
        return _Cursor(self.store)

    def commit(self):
        pass

    def rollback(self):
        pass


class _Cursor:
    """Only the two SQL shapes used by the production boot reconciler."""

    def __init__(self, store):
        self.store = store
        self.rows = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def execute(self, sql, params=()):
        if sql.lstrip().startswith("SELECT") and "a.attempt_id" in sql:
            self._find_stale()
            return
        if "UPDATE jobs AS j SET" in sql:
            self._move_job(params)
            return
        raise AssertionError(f"unexpected reconciler SQL: {sql}")

    def _find_stale(self):
        current = self.store.umrs_instance_id
        self.rows = [
            (a.attempt_id, a.job_id, a.attempt_no, a.umrs_instance_id)
            for a in self.store.attempts.values()
            if a.status in (AttemptStatus.CREATED, AttemptStatus.SUBMITTED,
                            AttemptStatus.RUNNING, AttemptStatus.LOST)
            and self.store.jobs[a.job_id].status == JobStatus.RUNNING
            and a.umrs_instance_id != current
        ]

    def _move_job(self, params):
        status = JobStatus(params[0])
        job_id, attempt_id = params[-4], params[-2]
        job = self.store.jobs[job_id]
        attempt = self.store.attempts[attempt_id]
        self.rows = []
        if job.status != JobStatus.RUNNING or job.active_attempt_id != attempt_id:
            return
        if attempt.status != AttemptStatus.LOST:
            return
        job.status = status
        job.active_attempt_id = None
        if status == JobStatus.QUEUED:
            job.next_run_at = params[1]
        self.rows = [(job_id,)]

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _Store:
    """Small in-memory implementation of the store seams used by the runtime."""

    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.attempts: dict[str, JobAttempt] = {}
        self.umrs_instance_id = "boot-1"
        self.site_name = "standalone"
        self.db_pool = _Pool()
        self.db_pool.store = self
        self.unclaimable_job_types = frozenset()
        self.vector_version_store = None
        self._listeners = []

    def set_post_completion_callbacks(self, **callbacks):
        self._callbacks = callbacks

    def add_job_listener(self, listener):
        self._listeners.append(listener)

    def live_extension_jobs(self, _job_type):
        return []

    def live_venue_session_ids(self):
        return []

    def create_job(self, project_id, user_id, job_type, spec, **options):
        job_id = "job-" + uuid.uuid4().hex[:10]
        self.jobs[job_id] = Job(
            job_id=job_id,
            project_id=project_id,
            user_id=user_id,
            job_type=job_type,
            spec=dict(spec),
            idempotency_key=options.get("idempotency_key") or job_id,
            status=JobStatus.QUEUED,
            desired_max_attempts=options.get("max_attempts", 3),
            restart_policy=options.get("restart_policy", RestartPolicy.ON_CRASH),
            venue=spec.get("venue", ""),
        )
        return job_id

    def enqueue_job(self, job_id):
        self.jobs[job_id].status = JobStatus.QUEUED

    def get_job(self, job_id):
        return self.jobs[job_id]

    def get_jobs_batch(self, job_ids):
        return {job_id: self.jobs[job_id] for job_id in job_ids if job_id in self.jobs}

    def list_jobs(self, **kwargs):
        jobs = list(self.jobs.values())
        if kwargs.get("status") is not None:
            jobs = [job for job in jobs if job.status == kwargs["status"]]
        if kwargs.get("job_type") is not None:
            jobs = [job for job in jobs if job.job_type == kwargs["job_type"]]
        return jobs[: kwargs.get("limit", 100)]

    def get_attempt(self, attempt_id):
        return self.attempts[attempt_id]

    def get_attempts_for_job(self, job_id):
        return sorted(
            (attempt for attempt in self.attempts.values() if attempt.job_id == job_id),
            key=lambda attempt: attempt.attempt_no,
        )

    def get_active_attempts(self):
        return [
            attempt
            for attempt in self.attempts.values()
            if attempt.status in (AttemptStatus.SUBMITTED, AttemptStatus.RUNNING)
        ]

    def update_attempt_status_detail(self, attempt_id, detail):
        self.attempts[attempt_id].status_detail = detail

    def mark_attempt_running(self, attempt_id, status_detail=None):
        attempt = self.attempts[attempt_id]
        attempt.status = AttemptStatus.RUNNING
        attempt.status_detail = status_detail

    def claim_next_jobs(self, limit=10):
        now = datetime.now(timezone.utc)
        claimed = []
        for job in self.jobs.values():
            if len(claimed) >= limit:
                break
            if job.status != JobStatus.QUEUED:
                continue
            if job.next_run_at is not None and job.next_run_at > now:
                continue
            claimed.append(job.job_id)
        return claimed

    def create_attempt(self, job_id, backend):
        job = self.jobs[job_id]
        if job.status not in (JobStatus.PLANNED, JobStatus.QUEUED):
            raise RuntimeError("job is not schedulable")
        number = len(self.get_attempts_for_job(job_id)) + 1
        attempt = JobAttempt(
            attempt_id="attempt-" + uuid.uuid4().hex[:10],
            job_id=job_id,
            attempt_no=number,
            backend=backend,
            umrs_instance_id=self.umrs_instance_id,
        )
        self.attempts[attempt.attempt_id] = attempt
        job.status = JobStatus.RUNNING
        job.active_attempt_id = attempt.attempt_id
        return attempt.attempt_id

    def mark_attempt_submitted(self, attempt_id, backend_ref):
        attempt = self.attempts[attempt_id]
        if attempt.status != AttemptStatus.CREATED:
            raise RuntimeError("attempt is not new")
        attempt.status = AttemptStatus.SUBMITTED
        attempt.backend_ref = backend_ref

    def mark_attempt_succeeded(self, attempt_id, metrics=None, commit=True):
        attempt = self.attempts[attempt_id]
        attempt.status = AttemptStatus.SUCCEEDED
        attempt.ended_at = datetime.now(timezone.utc)
        attempt.metrics.update(metrics or {})
        job = self.jobs[attempt.job_id]
        job.status = JobStatus.COMPLETED
        job.active_attempt_id = None
        if commit:
            job.commit_attempt_id = attempt_id

    def mark_attempt_failed(self, attempt_id, exit_reason, retry_delay=None):
        del retry_delay
        attempt = self.attempts[attempt_id]
        attempt.status = AttemptStatus.FAILED
        attempt.exit_reason = exit_reason
        job = self.jobs[attempt.job_id]
        job.active_attempt_id = None
        requeued = job.can_retry(attempt.attempt_no)
        job.status = JobStatus.QUEUED if requeued else JobStatus.FAILED
        return requeued

    def mark_attempt_lost(self, attempt_id, ignore_reason="umrs_restart"):
        attempt = self.attempts[attempt_id]
        if attempt.status not in (
            AttemptStatus.CREATED,
            AttemptStatus.SUBMITTED,
            AttemptStatus.RUNNING,
        ):
            return False
        attempt.status = AttemptStatus.LOST
        attempt.ignore_reason = ignore_reason
        attempt.ignored_at = datetime.now(timezone.utc)
        return True

    def update_attempt_metrics(self, attempt_id, metrics):
        self.attempts[attempt_id].metrics.update(metrics)

    def cancel_job(self, job_id, reason="user_cancelled", **_kwargs):
        job = self.jobs[job_id]
        if job.status in (JobStatus.CANCELLED, JobStatus.COMPLETED, JobStatus.FAILED):
            raise RuntimeError("job is already terminal")
        job.status = JobStatus.CANCELLED
        job.active_attempt_id = None
        for attempt in self.get_attempts_for_job(job_id):
            if attempt.status in (
                AttemptStatus.CREATED,
                AttemptStatus.SUBMITTED,
                AttemptStatus.RUNNING,
            ):
                attempt.status = AttemptStatus.LOST
                attempt.ignore_reason = reason
        return [job]

    def fire_job_terminal(self, *_args, **_kwargs):
        pass

    def announce_cancelled(self, _jobs, reason=""):
        pass

    def _reconcile_fan_out_parent(self, _conn, _job_id):
        return []


class _FakeBackend(OrchestratorBackend):
    """The execution seam only: no process, container, or cluster is started."""

    def __init__(self):
        super().__init__()
        self.backend_type = "fake-standalone"
        self.jobs = {}
        self.submissions = []
        self.stops = []
        self.registry = EndpointRegistry()

    @property
    def backend_name(self):
        return "fake-standalone"

    async def submit_job(self, model_path=None, **kwargs):
        del model_path
        ref = f"fake-{len(self.submissions) + 1}"
        self.submissions.append((ref, kwargs))
        self.jobs[ref] = JobInfo(
            job_id=ref,
            status=BackendJobStatus.RUNNING,
            endpoint=EndpointInfo(node="fake-node"),
        )
        return self.jobs[ref]

    async def get_job_status(self, job_id):
        return self.jobs[job_id]

    async def stop_job(self, job_id):
        self.stops.append(job_id)
        self.jobs[job_id].status = BackendJobStatus.STOPPED
        return True

    async def list_jobs(self, status_filter=None):
        del status_filter
        return list(self.jobs.values())

    async def get_job_logs(self, job_id, tail=100):
        del job_id, tail
        return ""

    async def cleanup(self, job_id, force=False):
        del force
        await self.stop_job(job_id)

    async def wait_for_ready(self, job_id, timeout_sec=None):
        del timeout_sec
        return self.jobs[job_id].endpoint

    async def cleanup_orphans(self):
        return 0


class _Readiness:
    config = SimpleNamespace(auth_token=None)

    async def check_ready_detail(self, host, port, **kwargs):
        del host, port, kwargs
        return True, False, ["fake-model"], None


class _Orchestration:
    def __init__(self, backend):
        self.backend = backend
        self.registry = backend.registry
        self.port_manager = PortManager()
        self.readiness_poller = _Readiness()

    async def close(self):
        pass


def _runtime(store, backend, monkeypatch):
    pool = store.db_pool
    service = DurableOrchestrationService(
        db_pool=pool,
        orchestration_service=_Orchestration(backend),
        scheduler_interval=3600,
        monitor_interval=3600,
        job_store=store,
    )
    monkeypatch.setattr("umrs.orchestrator.durable.ensure_schema", lambda _conn: None)
    monkeypatch.setattr(
        "umrs.orchestrator.durable.ensure_model_registry_schema", lambda _conn: None
    )
    monkeypatch.setattr("umrs.orchestrator.durable.ModelStore", lambda *_a, **_k: SimpleNamespace())
    monkeypatch.setattr("umrs.orchestrator.durable.PathValidator", lambda: SimpleNamespace())
    monkeypatch.setattr("umrs.orchestrator.durable._session_gc_lane", lambda _pool: (None, None))
    monkeypatch.setattr("umrs.orchestrator.durable._extension_lanes", lambda *_args, **_kwargs: {})
    monkeypatch.setattr("umrs.jobs.adapters._resolve_model_entry", lambda *_args: ModelEntry(
        model_id="fake-model", name="fake-model", scope=ModelScope.SYSTEM,
        storage_ref="/fake/model",
    ))
    site = SimpleNamespace(
        scheduler=SimpleNamespace(partition="fake", time_limit="01:00:00", cpus=1, memory="1G"),
        runtime=SimpleNamespace(rivault_dir="fake"),
        partition_profiles={},
    )
    monkeypatch.setattr("umrs.orchestrator.site_config.load_site_config", lambda: site)
    monkeypatch.setattr(
        "umrs.jobs.adapters._check_active_certification",
        lambda *_args, **_kwargs: {
            "cert_id": "fake-cert",
            "launcher_fingerprint": "launcher-test",
            "smoke_test_passed": True,
        },
    )
    monkeypatch.setattr("umrs.orchestrator.preflight.PreflightValidator", lambda **_kwargs: SimpleNamespace(
        run_all=_passed_preflight,
    ))
    return DurableJobRuntime(db_pool=pool, service=service, job_store=store)


async def _passed_preflight():
    return PreflightResult(passed=True, checks=[])


def _schedule(runtime):
    asyncio.run(runtime._service.job_service._scheduler._poll_cycle())


def _pass(runtime):
    _schedule(runtime)
    asyncio.run(runtime._service.job_service._monitor._poll_cycle())


def _restart_interrupted(store, backend, monkeypatch):
    runtime = _runtime(store, backend, monkeypatch)
    runtime.start()
    try:
        job_id = asyncio.run(
            runtime.submit_job_sync(
                job_type=JobType.ENDPOINT_PROVISION,
                project_id="project",
                user_id="user",
                spec={"venue": "standalone", "model": "fake-model"},
            )
        )
        interrupted_id = store.create_attempt(job_id, "fake-standalone")
        assert store.attempts[interrupted_id].status == AttemptStatus.CREATED
    finally:
        runtime.shutdown()

    store.umrs_instance_id = "boot-2"
    restarted = _runtime(store, backend, monkeypatch)
    restarted.start()
    assert store.attempts[interrupted_id].status == AttemptStatus.LOST
    assert store.jobs[job_id].status == JobStatus.QUEUED
    assert len(store.get_attempts_for_job(job_id)) == 1
    assert not store.get_active_attempts()
    return restarted, job_id


def _cancel_requeued(restarted, store, backend, job_id):
    cancelled = json.loads(
        restarted.command_backend.cancel("user", json.dumps({"job_id": job_id}))
    )
    assert cancelled["status"] == "ok"
    before = list(backend.submissions)
    _schedule(restarted)
    assert list(backend.submissions) == before
    assert store.jobs[job_id].status == JobStatus.CANCELLED
    assert len(store.get_attempts_for_job(job_id)) == 1


def _venue_start_stop(restarted, store, backend):
    start_id = asyncio.run(
        restarted.submit_job_sync(
            job_type=JobType.ENDPOINT_PROVISION,
            project_id="project",
            user_id="user",
            spec={
                "venue": "standalone",
                "model": "fake-model",
                "launcher_fingerprint": "launcher-test",
            },
        )
    )
    _pass(restarted)
    assert store.jobs[start_id].status == JobStatus.COMPLETED
    backend_ref = store.get_attempts_for_job(start_id)[-1].backend_ref
    endpoint = backend.registry.get_by_job_id(backend_ref)
    assert endpoint is not None, (backend_ref, list(backend.registry._by_job_id))
    assert endpoint.status == EndpointStatus.READY
    stop_id = asyncio.run(
        restarted.submit_job_sync(
            job_type=JobType.CLEANUP,
            project_id="project",
            user_id="user",
            spec={"target": "endpoint", "job_id": start_id},
        )
    )
    _pass(restarted)
    assert store.jobs[stop_id].status == JobStatus.COMPLETED
    assert backend.registry.get_by_job_id(backend_ref) is None
    assert backend.stops == [backend_ref]


def test_restart_cancel_and_venue_transitions_conform(monkeypatch):
    # Keep the real loops from racing the explicit, deterministic passes.
    async def no_loop(self, *args, **kwargs):
        return None

    monkeypatch.setattr("umrs.jobs.scheduler.Scheduler.start", no_loop)
    monkeypatch.setattr("umrs.jobs.scheduler.Scheduler.stop", no_loop)
    monkeypatch.setattr("umrs.jobs.monitor.AttemptMonitor.start", no_loop)
    monkeypatch.setattr("umrs.jobs.monitor.AttemptMonitor.stop", no_loop)
    monkeypatch.setattr("umrs.jobs.monitor._open_knowledge_conn", lambda: None)

    store = _Store()
    backend = _FakeBackend()
    restarted, job_id = _restart_interrupted(store, backend, monkeypatch)
    _cancel_requeued(restarted, store, backend, job_id)
    try:
        _venue_start_stop(restarted, store, backend)
    finally:
        restarted.shutdown()


def _assert_terminal_failure(store, job, attempts, second_attempt):
    assert [attempt.status for attempt in attempts] == [
        AttemptStatus.FAILED,
        AttemptStatus.FAILED,
    ]
    assert second_attempt.status == AttemptStatus.FAILED
    assert job.status == JobStatus.FAILED
    assert job.active_attempt_id is None
    assert len(store.get_attempts_for_job(job.job_id)) == 2


def _assert_no_orphans(store, backend, job_id, submissions):
    assert len(store.get_attempts_for_job(job_id)) == 2
    assert backend.submissions == submissions
    assert store.get_active_attempts() == []
    assert all(not info.is_active() for info in backend.jobs.values())
    assert asyncio.run(backend.cleanup_orphans()) == 0


def test_failed_attempt_exhausts_retries_without_orphans(monkeypatch):
    async def no_loop(self, *args, **kwargs):
        return None

    monkeypatch.setattr("umrs.jobs.scheduler.Scheduler.start", no_loop)
    monkeypatch.setattr("umrs.jobs.scheduler.Scheduler.stop", no_loop)
    monkeypatch.setattr("umrs.jobs.monitor.AttemptMonitor.start", no_loop)
    monkeypatch.setattr("umrs.jobs.monitor.AttemptMonitor.stop", no_loop)
    monkeypatch.setattr("umrs.jobs.monitor._open_knowledge_conn", lambda: None)

    store = _Store()
    backend = _FakeBackend()
    runtime = _runtime(store, backend, monkeypatch)
    runtime.start()
    try:
        job_id = asyncio.run(
            runtime.submit_job_sync(
                job_type=JobType.ENDPOINT_PROVISION,
                project_id="project",
                user_id="user",
                spec={
                    "venue": "standalone",
                    "model": "fake-model",
                    "launcher_fingerprint": "launcher-test",
                },
            )
        )
        job = store.jobs[job_id]
        job.desired_max_attempts = 2
        job.restart_policy = RestartPolicy.ON_FAILURE

        _schedule(runtime)
        first_attempt = store.get_attempts_for_job(job_id)[0]
        first_ref = first_attempt.backend_ref
        backend.jobs[first_ref].status = BackendJobStatus.FAILED
        backend.jobs[first_ref].error_message = "backend exited"
        asyncio.run(runtime._service.job_service._monitor._poll_cycle())

        assert first_attempt.status == AttemptStatus.FAILED
        assert job.status == JobStatus.QUEUED

        _schedule(runtime)
        attempts = store.get_attempts_for_job(job_id)
        assert len(attempts) == 2
        second_attempt = attempts[-1]
        second_ref = second_attempt.backend_ref
        assert second_ref != first_ref
        backend.jobs[second_ref].status = BackendJobStatus.FAILED
        backend.jobs[second_ref].error_message = "backend exited again"
        asyncio.run(runtime._service.job_service._monitor._poll_cycle())

        _assert_terminal_failure(store, job, attempts, second_attempt)

        submissions = list(backend.submissions)
        _pass(runtime)
        _assert_no_orphans(store, backend, job_id, submissions)
    finally:
        runtime.shutdown()
