"""A completed job can run again without losing its first receipt."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import jobs as jobs_api
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType
from umrs.jobs.store import JobNotFoundError, JobStore

JOB_ID = "job-completed"
ATTEMPT_ID = "attempt-first"
OUTPUTS = [{"name": "result", "uri": "s3://results/first", "size_bytes": 12}]


def _job() -> Job:
    return Job(
        job_id=JOB_ID,
        project_id="proj-a",
        user_id="alice",
        job_type=JobType.DATA_INGESTION,
        spec={},
        idempotency_key="completed-once",
        status=JobStatus.COMPLETED,
        commit_attempt_id=ATTEMPT_ID,
    )


def _attempt() -> JobAttempt:
    return JobAttempt(
        attempt_id=ATTEMPT_ID,
        job_id=JOB_ID,
        attempt_no=1,
        status=AttemptStatus.SUCCEEDED,
        backend="durable",
        metrics={"artifacts": OUTPUTS},
        ended_at=datetime(2027, 1, 2, tzinfo=timezone.utc),
    )


class _Cursor:
    """The small SQL surface used by lock_family and a standalone requeue."""

    def __init__(self, store: _Store) -> None:
        self.store = store
        self.rows: list[dict[str, Any]] = []
        self.row: dict[str, Any] | None = None

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self.rows = []
        self.row = None
        normalized = " ".join(sql.split())
        if normalized.startswith("SELECT spec->'_fan_out'"):
            self.row = {"parent_id": None}
        elif normalized.startswith("SELECT job_id, status, fan_out_child_job_ids"):
            job = self.store.job
            self.row = {
                "job_id": job.job_id,
                "status": job.status.value,
                "fan_out_child_job_ids": [],
                "fan_out": None,
            }
        elif normalized.startswith("UPDATE jobs SET status = %s"):
            status, _now, _changed, job_ids, statuses = params
            if self.store.job.job_id in job_ids and self.store.job.status.value in statuses:
                self.store.job.status = JobStatus(status)
                self.store.job.active_attempt_id = None
                self.rows = [{"job_id": self.store.job.job_id}]
        elif normalized.startswith("UPDATE job_attempts SET metrics") or normalized.startswith(
            "UPDATE jobs SET spec ="
        ):
            return
        else:
            raise AssertionError(f"unexpected SQL: {normalized}")

    def fetchone(self) -> dict[str, Any] | None:
        return self.row

    def fetchall(self) -> list[dict[str, Any]]:
        return self.rows


class _Connection:
    def __init__(self, store: _Store) -> None:
        self.store = store
        self.committed = False

    def cursor(self, **_kwargs: Any) -> _Cursor:
        return _Cursor(self.store)

    def commit(self) -> None:
        self.committed = True


class _Store:
    def __init__(self) -> None:
        self.job = _job()
        self.attempt = _attempt()
        self.connection = _Connection(self)
        self.manifest_reads = 0

    def get_job(self, job_id: str) -> Job:
        if job_id != JOB_ID:
            raise JobNotFoundError(job_id)
        return self.job

    def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
        return [self.attempt]

    def get_latest_attempt_manifest(self, _job_id: str) -> dict[str, Any]:
        self.manifest_reads += 1
        return {"code_versions": [{"commit_sha": "first-code"}]}

    retry_job = JobStore.retry_job

    @contextmanager
    def _get_conn(self):
        yield self.connection

    @contextmanager
    def _advisory_lock(self, _conn: Any, _job_id: str):
        yield


def _client(store: _Store, *, admin: bool = False) -> TestClient:
    app = FastAPI()
    app.include_router(jobs_api.router)
    app.dependency_overrides[jobs_api.get_job_store] = lambda: store
    app.dependency_overrides[jobs_api.get_caller_identity] = lambda: jobs_api.CallerIdentity(
        user_id="alice", project_id="proj-a", is_admin=admin
    )
    return TestClient(app)


def test_reproduce_completed_job_requeues_and_keeps_first_receipt() -> None:
    store = _Store()
    client = _client(store)

    response = client.post(f"/umrs/jobs/{JOB_ID}/reproduce")

    assert response.status_code == 200, response.text
    assert store.job.status == JobStatus.QUEUED
    assert store.job.commit_attempt_id == ATTEMPT_ID
    assert store.connection.committed
    assert store.manifest_reads == 1

    receipt = client.get(f"/umrs/jobs/{JOB_ID}/receipt")
    assert receipt.status_code == 200, receipt.text
    body = receipt.json()
    assert body["commit_attempt"]["attempt_id"] == ATTEMPT_ID
    assert body["outputs"] == [
        {
            "name": "result",
            "source_ref": "s3://results/first",
            "content_hash": "",
            "size_bytes": 12,
            "ingest": True,
        }
    ]


def test_ordinary_retry_still_refuses_a_completed_job() -> None:
    store = _Store()
    response = _client(store, admin=True).post(f"/umrs/jobs/{JOB_ID}/retry")

    assert response.status_code == 409
    assert "not in terminal status" in response.text
    assert store.job.status == JobStatus.COMPLETED
    assert store.job.commit_attempt_id == ATTEMPT_ID
