import json
from datetime import datetime
from datetime import timezone as _tz

import pytest
from umrs.api import endpoints as _endpoints_api
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType, RestartPolicy
from umrs.jobs.store import InvalidTransitionError
from umrs.server import job_tracking_handler
from umrs.server.job_tracking_handler import DurableJobCommandBackend, handle_job_command

JOB_SUBMIT = "JOB_SUBMIT"
JOB_LIST = "JOB_LIST"


def _job_matches(job, wanted: dict) -> bool:
    """Truthy filters must equal the job's attribute (falsy filters are ignored)."""
    return all(not value or getattr(job, key) == value for key, value in wanted.items())


class FakeJobStore:
    def __init__(self):
        self.jobs = {}
        self.attempts = {}
        self.enqueued = []
        self.cancelled = []
        self.idempotency = {}

    def create_job(
        self,
        project_id,
        user_id,
        job_type,
        spec,
        idempotency_key=None,
        priority=0,
        max_attempts=3,
        restart_policy=RestartPolicy.ON_CRASH,
    ):
        idem = idempotency_key or f"idem-{project_id}-{user_id}-{job_type.value}-{spec}"
        if idem in self.idempotency:
            raise job_tracking_handler.DuplicateJobError(self.idempotency[idem])

        job_id = f"job-{len(self.jobs) + 1:03d}"
        job = Job(
            job_id=job_id,
            project_id=project_id,
            user_id=user_id,
            job_type=job_type,
            spec=spec,
            idempotency_key=idem,
            status=JobStatus.PLANNED,
            priority=priority,
            desired_max_attempts=max_attempts,
            restart_policy=restart_policy,
            created_at=datetime.now(_tz.utc),
            updated_at=datetime.now(_tz.utc),
        )
        self.jobs[job_id] = job
        self.attempts[job_id] = []
        self.idempotency[idem] = job_id
        return job_id

    def enqueue_job(self, job_id):
        self.enqueued.append(job_id)
        self.jobs[job_id].status = JobStatus.QUEUED

    def get_job(self, job_id):
        return self.jobs[job_id]

    def get_attempts_for_job(self, job_id):
        return self.attempts[job_id]

    def list_jobs(
        self, project_id=None, status=None, job_type=None, limit=100, offset=0, user_id=None
    ):
        wanted = {"project_id": project_id, "status": status, "job_type": job_type}
        jobs = [job for job in self.jobs.values() if _job_matches(job, wanted)]
        if user_id is not None:
            jobs = [job for job in jobs if job.user_id == user_id]
        return jobs[offset : offset + limit]

    def cancel_job(self, job_id, reason="user_cancelled"):
        if self.jobs[job_id].status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
            raise InvalidTransitionError(f"Cannot cancel job {job_id} (already terminal)")
        self.cancelled.append((job_id, reason))
        self.jobs[job_id].status = JobStatus.CANCELLED


def _system_entry(name: str, *_identity: object) -> dict:
    """Every name resolves to a system-scope entry (pre-H-1-2026-10-19: the
    ZMQ endpoint_provision submit checks the catalog the same way the HTTP
    lane does — the pre-policy fixtures never seeded one)."""
    return {"name": name, "scope": "system", "storage_ref": f"/models/{name}"}


@pytest.fixture(autouse=True)
def _registered_models(monkeypatch):
    monkeypatch.setattr(_endpoints_api, "_resolve_registered_model_entry", _system_entry)


def test_durable_backend_submit_returns_serialized_job():
    backend = DurableJobCommandBackend(FakeJobStore())

    result = json.loads(
        backend.submit(
            "testuser",
            json.dumps(
                {
                    "project_id": "default",
                    "job_type": "endpoint_provision",
                    "spec": {"model": "llama-3"},
                    "priority": 5,
                    "max_attempts": 4,
                }
            ),
        )
    )

    assert result["status"] == "ok"
    assert result["job"]["job_type"] == "endpoint_provision"
    assert result["job"]["status"] == "queued"
    assert result["job"]["attempts"] == []


def test_durable_backend_list_includes_attempts():
    store = FakeJobStore()
    job_id = store.create_job(
        project_id="default",
        user_id="testuser",
        job_type=JobType.ENDPOINT_PROVISION,
        spec={"model": "llama-3"},
    )
    store.jobs[job_id].status = JobStatus.RUNNING
    store.attempts[job_id].append(
        JobAttempt(
            attempt_id="att-123",
            job_id=job_id,
            attempt_no=1,
            backend="slurm",
            status=AttemptStatus.RUNNING,
            started_at=datetime.now(_tz.utc),
        )
    )
    backend = DurableJobCommandBackend(store)

    result = json.loads(backend.list_jobs("testuser", json.dumps({"status": "running"})))

    assert result["status"] == "ok"
    assert len(result["jobs"]) == 1
    assert result["jobs"][0]["attempts"][0]["attempt_id"] == "att-123"


def test_durable_backend_cancel_uses_job_store():
    store = FakeJobStore()
    job_id = store.create_job(
        project_id="default",
        user_id="testuser",
        job_type=JobType.CLEANUP,
        spec={},
    )
    backend = DurableJobCommandBackend(store)

    result = json.loads(backend.cancel("testuser", json.dumps({"job_id": job_id})))

    assert result["status"] == "ok"
    assert store.cancelled == [(job_id, "cancelled by testuser")]


def test_durable_backend_cancel_completed_endpoint_submits_cleanup_job():
    store = FakeJobStore()
    job_id = store.create_job(
        project_id="demo11",
        user_id="testuser",
        job_type=JobType.ENDPOINT_PROVISION,
        spec={"model": "sam3"},
    )
    store.jobs[job_id].status = JobStatus.COMPLETED
    store.attempts[job_id].append(
        JobAttempt(
            attempt_id="att-123",
            job_id=job_id,
            attempt_no=1,
            backend="slurm",
            backend_ref="backend-123",
            status=AttemptStatus.SUCCEEDED,
            started_at=datetime.now(_tz.utc),
            ended_at=datetime.now(_tz.utc),
            created_at=datetime.now(_tz.utc),
        )
    )
    backend = DurableJobCommandBackend(store)

    result = json.loads(backend.cancel("testuser", json.dumps({"job_id": job_id})))

    assert result["status"] == "ok"
    assert result["target_job_id"] == job_id
    assert result["job"]["job_type"] == "cleanup"
    assert result["job"]["spec"] == {"target": "endpoint", "job_id": job_id}
    assert store.enqueued[-1] == result["job"]["job_id"]


def test_handle_job_command_requires_durable_backend():
    result = json.loads(handle_job_command(JOB_LIST, "testuser", "{}"))

    assert result["status"] == "error"
    assert result["message"] == "Durable job backend unavailable"


def test_handle_job_command_dispatches_to_durable_backend():
    backend = DurableJobCommandBackend(FakeJobStore())

    result = json.loads(
        handle_job_command(
            JOB_SUBMIT,
            "testuser",
            json.dumps(
                {
                    "project_id": "default",
                    "job_type": "endpoint_provision",
                    "spec": {"model": "llama-3"},
                }
            ),
            backend=backend,
        )
    )

    assert result["status"] == "ok"
    assert result["job"]["status"] == "queued"


def test_durable_backend_rejects_invalid_index_build_spec():
    backend = DurableJobCommandBackend(FakeJobStore())

    result = json.loads(
        backend.submit(
            "testuser",
            json.dumps(
                {
                    "project_id": "default",
                    "job_type": "index_build",
                    "spec": {"table": "embeddings"},
                }
            ),
        )
    )

    assert result["status"] == "error"
    assert "index_build spec.database is required" in result["message"]


def test_durable_backend_rejects_unsupported_cleanup_target():
    backend = DurableJobCommandBackend(FakeJobStore())

    result = json.loads(
        backend.submit(
            "testuser",
            json.dumps(
                {
                    "project_id": "default",
                    "job_type": "cleanup",
                    "spec": {"target": "s3", "bucket": "old-experiment"},
                }
            ),
        )
    )

    assert result["status"] == "error"
    assert "cleanup currently supports only spec.target='endpoint'" in result["message"]


def test_build_durable_job_db_pool_reads_env(monkeypatch):
    connect_kwargs = {}
    pool_kwargs = {}
    sentinel_pool = object()

    class FakeAdminCursor:
        def __init__(self):
            self._fetchone = None

        def execute(self, _sql, params=None):
            if params:
                self._fetchone = None

        def fetchone(self):
            return self._fetchone

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeAdminConnection:
        def __init__(self):
            self.autocommit = False
            self.closed = False
            self.cursor_obj = FakeAdminCursor()

        def cursor(self):
            return self.cursor_obj

        def close(self):
            self.closed = True

    admin_conn = FakeAdminConnection()

    def fake_connect(**kwargs):
        connect_kwargs.update(kwargs)
        return admin_conn

    def fake_threaded_pool(**kwargs):
        pool_kwargs.update(kwargs)
        return sentinel_pool

    monkeypatch.setenv("DB_HOST", "db-host")
    monkeypatch.setenv("DB_PORT", "15432")
    monkeypatch.setenv("UMRS_JOBS_DB", "jobs-db")
    monkeypatch.setenv("DB_SUPERUSER", "jobs-user")
    monkeypatch.setenv("DB_SUPERUSER_PASSWORD", "jobs-pass")
    monkeypatch.setattr(job_tracking_handler.psycopg2, "connect", fake_connect)
    monkeypatch.setattr(job_tracking_handler.pg_pool, "ThreadedConnectionPool", fake_threaded_pool)

    pool = job_tracking_handler.build_durable_job_db_pool_from_env()

    assert pool is sentinel_pool
    assert admin_conn.closed is True
    # R-14 (2026-09-13): every construction site carries the session-hygiene
    # kwargs from umrs.shared.pg_settings (application_name + idle-in-tx reaper).
    from umrs.shared.pg_settings import pg_connect_kwargs

    assert connect_kwargs == {
        "dbname": "postgres",
        "user": "jobs-user",
        "password": "jobs-pass",
        "host": "db-host",
        "port": "15432",
        "sslmode": "disable",
        **pg_connect_kwargs("admin"),
    }
    assert pool_kwargs == {
        "minconn": 1,
        "maxconn": 32,  # 6 boot stores lease for life; 10 exhausted live (2026-09-24)
        "dbname": "jobs-db",
        "user": "jobs-user",
        "password": "jobs-pass",
        "host": "db-host",
        "port": "15432",
        "sslmode": "disable",
        **pg_connect_kwargs("durable-jobs"),
    }
    assert connect_kwargs["application_name"] == "umrs-admin"
    assert pool_kwargs["application_name"] == "umrs-durable-jobs"


class _FakeAdminCursorForDefault:
    def execute(self, _sql, params=None):
        pass

    def fetchone(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeAdminConnectionForDefault:
    def __init__(self):
        self.autocommit = False

    def cursor(self):
        return _FakeAdminCursorForDefault()

    def close(self):
        pass


def test_durable_jobs_default_db_is_umrs_db(monkeypatch):
    """G-P4-4 / ADR-034 rollout 2026-09-07: absent UMRS_JOBS_DB (and
    POSTGRES_DB), the durable-job authority resolves to the SHARED 'umrs_db'.
    The umrs-front compose pins UMRS_JOBS_DB=umrs_db explicitly so this
    default is never load-bearing — but if it changes, every cluster's jobs
    silently re-target. Pin it."""
    pool_kwargs: dict = {}
    sentinel_pool = object()

    for var in ("UMRS_JOBS_DB", "POSTGRES_DB"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        job_tracking_handler.psycopg2,
        "connect",
        lambda **kw: _FakeAdminConnectionForDefault(),
    )
    monkeypatch.setattr(
        job_tracking_handler.pg_pool,
        "ThreadedConnectionPool",
        lambda **kw: (pool_kwargs.update(kw), sentinel_pool)[1],
    )

    pool = job_tracking_handler.build_durable_job_db_pool_from_env()

    assert pool is sentinel_pool
    assert pool_kwargs["dbname"] == "umrs_db"


# ── an ended workflow_run job's run is still cancelled (peer review F2) ────


def _ended_workflow_run(monkeypatch):
    """A failed durable workflow_run job whose ended run left a live step job
    for a retry that will not come; the reaper records what it is asked."""
    from umrs.server import step_reaper
    from umrs.server.workflow_execution_registry import WorkflowExecutionRegistry

    store = FakeJobStore()
    job_id = store.create_job(project_id="default", user_id="testuser",
                              job_type=JobType.WORKFLOW_RUN,
                              spec={"execution_id": "wf-ended", "workflow_name": "w"})  # fmt: skip
    store.jobs[job_id].status = JobStatus.FAILED
    registry, reaped = WorkflowExecutionRegistry(), []
    monkeypatch.setattr(
        "umrs.server.workflow_execution_registry.get_execution_registry", lambda: registry
    )
    monkeypatch.setattr(
        step_reaper, "reap_run_jobs", lambda r, for_retry=None: reaped.append((r, for_retry))
    )
    record = registry.create("w", "testuser", execution_id="wf-ended", durable_job_id=job_id)
    record.update(status="failed")
    step_reaper.record_step_job(record, "s1", {"job_id": "900", "workdir": "/r/wd"})
    return store, job_id, record, reaped


def test_cancelling_an_ended_workflow_run_job_still_ends_its_step_jobs(monkeypatch):
    # The registry hook ran only when the durable cancel succeeded, so the
    # step jobs of an already-terminal job's run ran on to --time.
    store, job_id, record, reaped = _ended_workflow_run(monkeypatch)
    backend = DurableJobCommandBackend(store)
    result = json.loads(backend.cancel("testuser", json.dumps({"job_id": job_id})))
    assert result["status"] == "error" and "already terminal" in result["message"]
    assert reaped == [(record, False)]  # its step jobs end for real


def test_the_http_cancel_of_an_ended_workflow_run_job_still_ends_its_step_jobs(monkeypatch):
    import asyncio

    import pytest
    from fastapi import HTTPException
    from umrs.api import jobs as api_jobs

    store, job_id, record, reaped = _ended_workflow_run(monkeypatch)
    caller = api_jobs.CallerIdentity(user_id="testuser", project_id="default")
    with pytest.raises(HTTPException) as refused:
        asyncio.run(api_jobs.cancel_job(job_id, reason="r", caller=caller, store=store))
    assert refused.value.status_code == 409
    assert reaped == [(record, False)]  # its step jobs end for real


# ── a durable cancel that failed leaves the run alone (peer review F2) ─────


def _lock_held_workflow_run(monkeypatch):
    """A running workflow_run job whose store cancel fails for another reason
    than an ended job (the scheduler's create_attempt holds its lock)."""
    from umrs.jobs.store import JobStoreError
    from umrs.server.workflow_execution_registry import WorkflowExecutionRegistry

    store = FakeJobStore()
    job_id = store.create_job(project_id="default", user_id="testuser",
                              job_type=JobType.WORKFLOW_RUN,
                              spec={"execution_id": "wf-live", "workflow_name": "w"})  # fmt: skip
    store.jobs[job_id].status = JobStatus.RUNNING

    def lock_held(*_a, **_k):
        raise JobStoreError(f"Could not acquire lock for job {job_id}")

    store.cancel_job = lock_held
    registry = WorkflowExecutionRegistry()
    monkeypatch.setattr(
        "umrs.server.workflow_execution_registry.get_execution_registry", lambda: registry
    )
    record = registry.create("w", "testuser", execution_id="wf-live", durable_job_id=job_id)
    record.update(status="running")
    return store, job_id, record


def test_a_failed_durable_cancel_never_cancels_the_run_alone(monkeypatch):
    # The registry hook ran in a `finally`: the run stopped while its durable
    # job lived on, the monitor requeued the failed attempt and the workflow
    # reran from scratch.
    import asyncio

    import pytest
    from umrs.api import jobs as api_jobs
    from umrs.jobs.store import JobStoreError
    from umrs.knowledge.umrs_workflow_port import UmrsWorkflowExecutionPort

    store, job_id, record = _lock_held_workflow_run(monkeypatch)
    with pytest.raises(JobStoreError):
        DurableJobCommandBackend(store).cancel("testuser", json.dumps({"job_id": job_id}))
    caller = api_jobs.CallerIdentity(user_id="testuser", project_id="default")
    with pytest.raises(JobStoreError):
        asyncio.run(api_jobs.cancel_job(job_id, reason="r", caller=caller, store=store))
    store.get_job_with_attempts = lambda _id: (store.jobs[_id], [])
    port = UmrsWorkflowExecutionPort(store)
    port._jobs["wf-live"] = job_id
    assert port.cancel("wf-live")["status"] == "error"
    assert not record.cancel_requested and record.status == "running"


# ── JOB_CANCEL / JOB_LIST reach only the caller's own jobs (2026-10-04) ────


def _two_owners():
    store = FakeJobStore()
    store.jobs = {}
    alice_job = store.create_job("p", "alice", JobType.INDEX_BUILD, {"index": "a"})
    bob_job = store.create_job("p", "bob", JobType.INDEX_BUILD, {"index": "b"})
    store.get_job = _missing_raises(store.get_job)
    return store, alice_job, bob_job


def _missing_raises(get_job):
    from umrs.jobs.store import JobNotFoundError

    def wrapped(job_id):
        try:
            return get_job(job_id)
        except KeyError:
            raise JobNotFoundError(f"Job not found: {job_id}") from None

    return wrapped


def test_cancel_of_another_users_job_reads_as_not_found():
    store, _alice_job, bob_job = _two_owners()
    result = json.loads(
        DurableJobCommandBackend(store).cancel("alice", json.dumps({"job_id": bob_job}))
    )
    assert result == {"status": "error", "message": f"Job not found: {bob_job}"}
    assert store.cancelled == []


def test_owner_and_admin_may_cancel():
    store, alice_job, bob_job = _two_owners()
    backend = DurableJobCommandBackend(store)
    assert json.loads(backend.cancel("alice", json.dumps({"job_id": alice_job})))["status"] == "ok"
    admin = json.loads(backend.cancel("maint", json.dumps({"job_id": bob_job}), is_admin=True))
    assert admin["status"] == "ok"
    assert [job_id for job_id, _ in store.cancelled] == [alice_job, bob_job]


def test_list_shows_only_the_callers_jobs():
    store, alice_job, bob_job = _two_owners()
    backend = DurableJobCommandBackend(store)
    mine = json.loads(backend.list_jobs("alice", "{}"))
    assert [job["job_id"] for job in mine["jobs"]] == [alice_job]
    every = json.loads(backend.list_jobs("maint", "{}", is_admin=True))
    assert sorted(job["job_id"] for job in every["jobs"]) == sorted([alice_job, bob_job])


def test_list_by_id_of_another_users_job_reads_as_not_found():
    store, _alice_job, bob_job = _two_owners()
    result = json.loads(
        DurableJobCommandBackend(store).list_jobs("alice", json.dumps({"job_id": bob_job}))
    )
    assert result == {"status": "error", "message": f"Job not found: {bob_job}"}


def test_handle_job_command_threads_the_admin_flag():
    store, _alice_job, bob_job = _two_owners()
    backend = DurableJobCommandBackend(store)
    payload = json.dumps({"job_id": bob_job})
    refused = json.loads(handle_job_command("JOB_CANCEL", "alice", payload, backend=backend))
    assert refused["status"] == "error"
    allowed = json.loads(
        handle_job_command("JOB_CANCEL", "maint", payload, backend=backend, caller_is_admin=True)
    )
    assert allowed["status"] == "ok"


@pytest.fixture
def own_endpoint(monkeypatch):
    """alice's endpoint ``job-x``: the cleanup the ZMQ payload names is hers to
    queue (cleanup admission, tests/test_cleanup_job_ownership.py)."""
    from umrs.orchestrator import endpoint_registry

    registry = endpoint_registry.EndpointRegistry()
    registry.register(
        project_id="p",
        model="m",
        job_id="job-x",
        host="node-1",
        port=4000,
        metadata={"owner_id": "alice"},
    )
    monkeypatch.setattr(endpoint_registry, "get_registry", lambda: registry)


def test_submit_with_another_users_idempotency_key_never_returns_their_job(own_endpoint):
    store, _alice_job, bob_job = _two_owners()
    bob_key = store.jobs[bob_job].idempotency_key
    payload = json.dumps(
        {
            # alice may queue this cleanup, so the duplicate path is reached
            "job_type": "cleanup",
            "project_id": "p",
            "idempotency_key": bob_key,
            "spec": {"target": "endpoint", "job_id": "job-x"},
        }
    )
    result = json.loads(DurableJobCommandBackend(store).submit("alice", payload))
    assert result == {"status": "error", "message": "idempotency_key already in use"}
