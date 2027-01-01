"""ADR-105 D-10 (A105-S7, 2026-11-24): job receipts and step-level ingest.

``GET /umrs/jobs/{id}/receipt`` joins, at read time, the job, its commit
attempt's stored outputs, its artifact-registry and a2l rows, and the
knowledge ingest it chained. Before this slice the route did not exist (404
for every id) and every stored output of a run was ingested whatever its
steps declared.

The Postgres case runs against ``UMRS_TEST_DB_URL`` in a scratch schema
(skipped without it); the rest is hermetic.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import job_receipt as receipt_api
from umrs.api import jobs as jobs_api
from umrs.api.jobs import CallerIdentity
from umrs.jobs import knowledge_adapters as ka
from umrs.jobs import workflow_run as wr
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType
from umrs.jobs.store import JobNotFoundError
from umrs.server.workflow_runner import _stamp_ingest_selection
from umrs.shared.step_ingest import ingest_selection
from umrs.shared.storage.project_storage import ProjectStorageUnavailable

from umrs_protocol import result_manifest as rm

JOB_ID = "job-receipt000001"
NOW = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
ALICE = CallerIdentity(user_id="alice", project_id="pa")
BOB = CallerIdentity(user_id="bob", project_id="pb")
ALICE_ELSEWHERE = CallerIdentity(user_id="alice", project_id="pb")
ADMIN = CallerIdentity(user_id="root", project_id="ops", is_admin=True)


@pytest.fixture(autouse=True)
def _unbound_project_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep receipt tests hermetic unless a test supplies a binding resolver."""
    monkeypatch.setattr(
        receipt_api,
        "resolve_bucket_store",
        lambda _bucket, _project_id, *, default: default,
    )


OUTPUTS = [
    {
        "artifact_id": "wfart-aaaa",
        "content_hash": "a" * 64,
        "kind": "s3_uri",
        "source_ref": "s3://b/jobs/job-receipt000001/attempt_1/results/t.csv",
        "name": "results/t.csv",
        "size_bytes": 12,
    },
    {
        "artifact_id": "wfart-bbbb",
        "content_hash": "b" * 64,
        "kind": "s3_uri",
        "source_ref": "s3://b/jobs/job-receipt000001/attempt_1/scratch/x.bin",
        "name": "scratch/x.bin",
        "size_bytes": 3,
        "ingest": False,
    },
]


def _job() -> Job:
    return Job(
        job_id=JOB_ID,
        project_id="pa",
        user_id="alice",
        job_type=JobType.WORKFLOW_RUN,
        spec={"execution_id": "wf-1", "workflow_name": "demo", "workflow_version": "1.2.0"},
        idempotency_key="k",
        status=JobStatus.COMPLETED,
        commit_attempt_id="att-2",
    )


def _attempt(attempt_id: str, no: int, metrics: dict) -> JobAttempt:
    return JobAttempt(
        attempt_id=attempt_id,
        job_id=JOB_ID,
        attempt_no=no,
        backend="workflow_run",
        status=AttemptStatus.SUCCEEDED,
        ended_at=NOW,
        metrics=metrics,
    )


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn
        self.rows: list[tuple] = []

    def execute(self, sql: str, params: tuple) -> None:
        self.conn.executed.append((sql, params))
        table = sql.split(" FROM ", 1)[1].split()[0]
        if table in self.conn.broken:
            raise RuntimeError(f"relation {table} does not exist")
        self.rows = self.conn.tables.get(table, [])

    def fetchall(self) -> list[tuple]:
        return self.rows

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_: Any) -> None:
        return None


@dataclass
class _Conn:
    tables: dict[str, list[tuple]]
    broken: set[str] = field(default_factory=set)
    executed: list[tuple] = field(default_factory=list)
    rollbacks: int = 0

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def rollback(self) -> None:
        self.rollbacks += 1


class _Pool:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn
        self.returned = 0

    def getconn(self) -> _Conn:
        return self.conn

    def putconn(self, _conn: _Conn) -> None:
        self.returned += 1


def _tables() -> dict[str, list[tuple]]:
    return {
        "artifacts": [("0b6c…-uuid", "results/t.csv", "s3://b/k/t.csv", 12, "a" * 64)],
        "a2l_artifacts": [("a2l-1", "result", "s3://b/k/t.csv", "completed")],
        "jobs": [
            ("job-ingest01", "knowledge_ingest", "succeeded"),
            ("job-underst1", "knowledge_understand", "running"),
        ],
        "knowledge_artifacts": [("wfart-aaaa",)],
    }


class _Store:
    def __init__(self, conn: _Conn | None = None) -> None:
        self.db_pool = _Pool(conn or _Conn(_tables()))

    def get_job(self, job_id: str) -> Job:
        if job_id != JOB_ID:
            raise JobNotFoundError(job_id)
        return _job()

    def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
        return [
            _attempt("att-1", 1, {"artifacts": [{"artifact_id": "stale"}]}),
            _attempt("att-2", 2, {"artifacts": OUTPUTS}),
        ]


def _client(store: Any, caller: CallerIdentity) -> TestClient:
    app = FastAPI()
    app.include_router(jobs_api.router)
    app.dependency_overrides[jobs_api.get_job_store] = lambda: store
    app.dependency_overrides[jobs_api.get_caller_identity] = lambda: caller
    return TestClient(app)


def _receipt(store: Any, caller: CallerIdentity = ALICE, job_id: str = JOB_ID) -> Any:
    return _client(store, caller).get(f"/umrs/jobs/{job_id}/receipt")


# ── the route ──────────────────────────────────────────────────────────────


def _col(rows: list[dict[str, Any]], key: str) -> list[Any]:
    return [row[key] for row in rows]


def _sections(body: dict[str, Any]) -> dict[str, list[Any]]:
    """Each joined section by its identifying column."""
    return {
        "artifacts": _col(body["artifacts"], "name"),
        "a2l_artifacts": _col(body["a2l_artifacts"], "id"),
        "knowledge_jobs": _col(body["knowledge_jobs"], "job_id"),
        "knowledge_artifact_ids": body["knowledge_artifact_ids"],
        "warnings": body["warnings"],
    }


def test_receipt_names_the_job_and_its_commit_attempt() -> None:
    resp = _receipt(_Store())
    assert resp.status_code == 200, resp.text  # 404 before A105-S7: no route
    body = resp.json()
    head = ("job_id", "job_type", "status", "execution_id", "workflow_version")
    assert [body[k] for k in head] == [JOB_ID, "workflow_run", "completed", "wf-1", "1.2.0"]
    assert body["commit_attempt"]["attempt_id"] == "att-2"
    assert _col(body["outputs"], "name") == ["results/t.csv", "scratch/x.bin"]
    assert _col(body["outputs"], "ingest") == [True, False]


def test_batch_infer_receipt_contains_native_result_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workflow = _receipt(_Store()).json()
    head = ("result_manifest", "execution_id", "workflow_name", "workflow_version")
    assert [workflow[k] for k in head] == [None, "wf-1", "demo", "1.2.0"]
    assert (_col(workflow["outputs"], "name"), _sections(workflow)) == (
        ["results/t.csv", "scratch/x.bin"],
        {
            "artifacts": ["results/t.csv"],
            "a2l_artifacts": ["a2l-1"],
            "knowledge_jobs": ["job-ingest01", "job-underst1"],
            "knowledge_artifact_ids": ["wfart-aaaa"],
            "warnings": [],
        },
    )

    key = f"jobs/{JOB_ID}/attempt_3/results.jsonl"
    job = _job()
    job.job_type = JobType.BATCH_INFER
    job.spec = {"model": "e5-base"}
    job.commit_attempt_id = "att-batch"
    attempt = _attempt("att-batch", 3, {"s3_key": key, "size_bytes": 17})
    attempt.backend = "batch_infer"
    attempt.started_at = NOW

    class _BatchStore(_Store):
        def get_job(self, _job_id: str) -> Job:
            return job

        def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
            return [attempt]

    monkeypatch.setattr(
        receipt_api, "get_s3_config", lambda: SimpleNamespace(bucket="native-results")
    )
    body = _receipt(_BatchStore()).json()
    assert [body[k] for k in ("job_type", "status")] == ["batch_infer", "completed"]
    assert (body["commit_attempt"]["attempt_id"], body["outputs"]) == ("att-batch", [])
    assert body["result_manifest"] == {
        "execution_id": JOB_ID,
        "status": "completed",
        "schema_version": 1,
        "kind": "batch_infer",
        "partial": False,
        "project_id": "pa",
        "job_id": JOB_ID,
        "attempt_id": "att-batch",
        "attempt_no": 3,
        "started_at": NOW.isoformat(),
        "finished_at": NOW.isoformat(),
        "error": None,
        "execution_manifest": None,
        "source": {"name": None, "version": None, "sha256": None},
        "models": [{"id": "e5-base", "version": None}],
        "steps": [],
        "inputs": [],
        "outputs": [
            {
                "bucket": "native-results",
                "key": key,
                "step": None,
                "role": "final",
                "partial": False,
                "storage": "object_store",
                "version": None,
                "etag": None,
                "size_bytes": 17,
                "media_type": "application/x-ndjson",
                "checksum": {
                    "value": "",
                    "state": "unknown",
                    "algorithm": "sha256",
                },
            }
        ],
        "outputs_total": 1,
        "next_cursor": None,
        "truncated": [],
        "warnings": [],
    }
    assert "verification" not in body["result_manifest"]["outputs"][0]


def _batch_infer_receipt(
    monkeypatch: pytest.MonkeyPatch,
    metrics: dict[str, Any],
    status: JobStatus = JobStatus.COMPLETED,
) -> dict[str, Any]:
    monkeypatch.setattr(
        receipt_api, "get_s3_config", lambda: SimpleNamespace(bucket="batch-results")
    )
    job = _job()
    job.job_type = JobType.BATCH_INFER
    job.status = status
    job.spec = {"model": "batch-target"}
    attempt = _attempt("att-batch", 3, metrics)
    job.commit_attempt_id = attempt.attempt_id

    class _BatchStore(_Store):
        def get_job(self, _job_id: str) -> Job:
            return job

        def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
            return [attempt]

    return _receipt(_BatchStore()).json()


def test_batch_infer_receipt_manifest_carries_result_checksum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "jobs/job/attempt_3/results.jsonl"
    content_hash = "c" * 64
    body = _batch_infer_receipt(
        monkeypatch,
        {
            "s3_key": key,
            "rows_total": 3,
            "size_bytes": 42,
            "content_hash": content_hash,
        },
    )

    manifest = body["result_manifest"]
    assert manifest["outputs_total"] == 1
    assert manifest["outputs"] == [
        {
            "bucket": "batch-results",
            "key": key,
            "step": None,
            "role": "final",
            "partial": False,
            "storage": "object_store",
            "size_bytes": 42,
            "media_type": "application/x-ndjson",
            "version": None,
            "etag": None,
            "checksum": {
                "value": content_hash,
                "state": "pending",
                "algorithm": "sha256",
            },
        }
    ]


def test_batch_receipt_uses_project_bound_result_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "jobs/job/attempt_3/results.jsonl"
    job = _job()
    job.job_type = JobType.BATCH_INFER
    job.spec = {"model": "e5-base"}
    attempt = _attempt("att-batch", 3, {"s3_key": key})
    default = SimpleNamespace(bucket="default-results")
    monkeypatch.setattr(receipt_api, "get_s3_config", lambda: default)

    def resolve(bucket: str, project_id: str | None, *, default: Any) -> Any:
        assert bucket == "default-results"
        assert project_id == "pa"
        return SimpleNamespace(bucket="bound-results")

    monkeypatch.setattr(receipt_api, "resolve_bucket_store", resolve)
    batch = receipt_api._batch_result_manifest(job, attempt)
    assert batch is not None
    assert batch.outputs[0].bucket == "bound-results"

    job.job_type = JobType.MODEL_EVAL
    job.spec = {"target_model": "eval-target"}
    evaluation = receipt_api._model_eval_result_manifest(job, attempt)
    assert evaluation is not None
    assert evaluation.outputs[0].bucket == "bound-results"

    job.job_type = JobType.BATCH_INFER
    job.spec = {"model": "e5-base"}

    def resolve_unbound(_bucket: str, project_id: str | None, *, default: Any) -> Any:
        assert project_id == "pa"
        return default

    monkeypatch.setattr(receipt_api, "resolve_bucket_store", resolve_unbound)
    unbound = receipt_api._batch_result_manifest(job, attempt)
    assert unbound is not None
    assert unbound.outputs[0].bucket == "default-results"


@pytest.mark.parametrize(
    ("job_type", "spec"),
    [
        (JobType.BATCH_INFER, {"model": "e5-base"}),
        (JobType.MODEL_EVAL, {"target_model": "eval-target"}),
    ],
)
def test_native_receipt_fails_closed_when_project_binding_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
    job_type: JobType,
    spec: dict[str, str],
) -> None:
    job = _job()
    job.job_type = job_type
    job.spec = spec
    attempt = _attempt("att-batch", 3, {"s3_key": "jobs/job/results.jsonl"})
    job.commit_attempt_id = attempt.attempt_id

    class _NativeStore(_Store):
        def get_job(self, _job_id: str) -> Job:
            return job

        def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
            return [attempt]

    monkeypatch.setattr(
        receipt_api,
        "get_s3_config",
        lambda: SimpleNamespace(bucket="default-results"),
    )

    def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise ProjectStorageUnavailable("registry unreadable")

    monkeypatch.setattr(receipt_api, "resolve_bucket_store", unavailable)

    response = _receipt(_NativeStore())
    assert response.status_code == 503
    assert response.headers["x-platform-error-code"] == "projects.unavailable"
    assert response.json() == {"detail": "registry unreadable"}


def test_batch_infer_receipt_without_completed_result_has_no_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _batch_infer_receipt(
        monkeypatch,
        {"s3_key": "jobs/job/attempt_3/results.jsonl", "content_hash": "c" * 64},
        status=JobStatus.RUNNING,
    )
    assert body["result_manifest"] is None


def _model_eval_receipt(
    monkeypatch: pytest.MonkeyPatch,
    metrics: dict[str, Any],
    status: JobStatus = JobStatus.COMPLETED,
) -> dict[str, Any]:
    monkeypatch.setattr(
        receipt_api,
        "get_s3_config",
        lambda: SimpleNamespace(bucket="eval-results"),
    )
    job = _job()
    job.job_type = JobType.MODEL_EVAL
    job.status = status
    job.spec = {"target_model": "eval-target"}
    attempt = _attempt("att-eval", 2, metrics)
    # Keep a commit on the non-completed case to exercise the status guard.
    job.commit_attempt_id = attempt.attempt_id

    class _ModelEvalStore(_Store):
        def get_job(self, _job_id: str) -> Job:
            return job

        def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
            return [attempt]

    return _receipt(_ModelEvalStore()).json()


def test_model_eval_receipt_contains_native_result_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "jobs/job-receipt000001/attempt_2/eval_results.jsonl"
    body = _model_eval_receipt(
        monkeypatch,
        {
            "s3_key": key,
            "rows_total": 3,
            "rows_done": 3,
            "rows_ok": 2,
            "rows_failed": 1,
            "pass_count": 2,
            "fail_count": 1,
        },
    )

    manifest = body["result_manifest"]
    assert (manifest["kind"], manifest["schema_version"], manifest["status"]) == (
        "model_eval",
        rm.SCHEMA_VERSION,
        "completed",
    )
    assert manifest["models"] == [{"id": "eval-target", "version": None}]
    assert (manifest["outputs_total"], len(manifest["outputs"])) == (1, 1)
    output = manifest["outputs"][0]
    assert (
        output["bucket"],
        output["key"],
        output["media_type"],
        output["size_bytes"],
    ) == ("eval-results", key, "application/x-ndjson", None)
    assert "rows_total" not in output


@pytest.mark.parametrize(
    ("metrics", "expected_size"),
    [
        ({"size_bytes": 42}, 42),
        ({}, None),
        ({"size_bytes": "42"}, None),
    ],
)
def test_model_eval_receipt_includes_result_size_bytes(
    monkeypatch: pytest.MonkeyPatch,
    metrics: dict[str, Any],
    expected_size: int | None,
) -> None:
    body = _model_eval_receipt(
        monkeypatch,
        {"s3_key": "jobs/job/attempt_2/eval_results.jsonl", **metrics},
    )

    assert body["result_manifest"]["outputs"][0]["size_bytes"] == expected_size


def test_model_eval_receipt_manifest_carries_result_checksum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "jobs/job/attempt_2/eval_results.jsonl"
    content_hash = "d" * 64
    body = _model_eval_receipt(
        monkeypatch,
        {"s3_key": key, "rows_total": 3, "content_hash": content_hash},
    )

    manifest = body["result_manifest"]
    assert manifest["outputs_total"] == 1
    assert manifest["outputs"] == [
        {
            "bucket": "eval-results",
            "key": key,
            "step": None,
            "role": "final",
            "partial": False,
            "storage": "object_store",
            "size_bytes": None,
            "media_type": "application/x-ndjson",
            "version": None,
            "etag": None,
            "checksum": {
                "value": content_hash,
                "state": "pending",
                "algorithm": "sha256",
            },
        }
    ]


@pytest.mark.parametrize("receipt_builder", [_batch_infer_receipt, _model_eval_receipt])
@pytest.mark.parametrize("content_hash", ["not-a-sha256", "a" * 63, "A" * 64, 7])
def test_native_receipt_manifest_rejects_malformed_result_checksum(
    monkeypatch: pytest.MonkeyPatch,
    receipt_builder: Any,
    content_hash: Any,
) -> None:
    body = receipt_builder(
        monkeypatch,
        {"s3_key": "jobs/job/attempt_2/results.jsonl", "content_hash": content_hash},
    )
    assert body["result_manifest"]["outputs"][0]["checksum"] == {
        "value": "",
        "state": "unknown",
        "algorithm": "sha256",
    }


@pytest.mark.parametrize(
    ("status", "metrics"),
    [
        (JobStatus.COMPLETED, {"rows_total": 3}),
        (JobStatus.RUNNING, {"s3_key": "jobs/job/attempt_2/eval_results.jsonl"}),
    ],
)
def test_model_eval_receipt_without_committed_result_has_no_manifest(
    monkeypatch: pytest.MonkeyPatch,
    status: JobStatus,
    metrics: dict[str, Any],
) -> None:
    body = _model_eval_receipt(monkeypatch, metrics, status=status)
    assert body["result_manifest"] is None


def _pipeline_receipt(
    artifacts: list[Any],
    spec: dict[str, Any] | None = None,
    *,
    commit: bool = True,
) -> dict[str, Any]:
    job = _job()
    job.job_type = JobType.PIPELINE_RUN
    job.spec = spec or {}
    job.commit_attempt_id = "att-pipeline" if commit else None
    attempt = _attempt("att-pipeline", 4, {"artifacts": artifacts})
    attempt.started_at = NOW

    class _PipelineStore(_Store):
        def get_job(self, _job_id: str) -> Job:
            return job

        def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
            return [attempt]

    return _receipt(_PipelineStore()).json()


def _assert_pipeline_identity(manifest: dict[str, Any]) -> None:
    assert manifest["kind"] == "pipeline_run"
    assert manifest["schema_version"] == 1
    assert manifest["status"] == "completed"
    assert manifest["partial"] is False
    assert (manifest["job_id"], manifest["attempt_id"], manifest["attempt_no"]) == (
        JOB_ID,
        "att-pipeline",
        4,
    )
    assert manifest["source"] == {
        "name": "document-ingest",
        "version": "2.4.0",
        "sha256": "f" * 64,
    }


def _assert_pipeline_outputs(manifest: dict[str, Any]) -> None:
    assert manifest["outputs_total"] == 2
    assert manifest["outputs"] == [
        {
            "bucket": "pipeline-results",
            "key": "run-1/documents.json",
            "step": "extract",
            "role": "step_output",
            "partial": False,
            "storage": "object_store",
            "version": None,
            "etag": None,
            "size_bytes": 42,
            "media_type": None,
            "checksum": {
                "value": "a" * 64,
                "state": "pending",
                "algorithm": "sha256",
            },
        },
        {
            "bucket": "pipeline-results",
            "key": "run-1/index.bin",
            "step": None,
            "role": "step_output",
            "partial": False,
            "storage": "object_store",
            "version": None,
            "etag": None,
            "size_bytes": None,
            "media_type": None,
            "checksum": {
                "value": "b" * 64,
                "state": "pending",
                "algorithm": "sha256",
            },
        },
    ]


def test_pipeline_receipt_has_native_result_manifest() -> None:
    artifacts = [
        {
            "artifact_id": "pipe-art-1",
            "name": "documents.json",
            "source_ref": "s3://pipeline-results/run-1/documents.json",
            "content_hash": "a" * 64,
            "size_bytes": 42,
            "step": "extract",
        },
        {
            "artifact_id": "pipe-art-2",
            "name": "index.bin",
            "uri": "s3://pipeline-results/run-1/index.bin",
            "sha256": "b" * 64,
        },
    ]
    body = _pipeline_receipt(
        artifacts,
        {
            "pipeline_name": "document-ingest",
            "pipeline_version": "2.4.0",
            "source_sha256": "f" * 64,
        },
    )
    manifest = body["result_manifest"]
    _assert_pipeline_identity(manifest)
    _assert_pipeline_outputs(manifest)
    assert body["outputs"][0]["source_ref"] == artifacts[0]["source_ref"]


def test_pipeline_manifest_warns_for_non_object_artifacts() -> None:
    manifest = _pipeline_receipt(
        [
            {"name": "local", "uri": "file:///tmp/result.txt", "size_bytes": 3},
            {"name": "native", "source_ref": "s3://bucket/result.txt"},
        ]
    )["result_manifest"]
    assert [(out["bucket"], out["key"]) for out in manifest["outputs"]] == [
        ("bucket", "result.txt")
    ]
    assert manifest["outputs"][0]["checksum"] is None
    assert manifest["warnings"] == [
        {"section": "outputs", "reason": "a recorded artifact is not an S3 object"}
    ]


def test_pipeline_manifest_requires_durable_artifact_records() -> None:
    assert _pipeline_receipt([])["result_manifest"] is None
    assert _pipeline_receipt([], commit=False)["result_manifest"] is None


def test_pipeline_manifest_warns_for_unreadable_artifact_entries() -> None:
    manifest = _pipeline_receipt(["not-an-artifact"])["result_manifest"]
    assert manifest["outputs"] == []
    assert manifest["warnings"] == [
        {"section": "outputs", "reason": "a recorded artifact is not an object"}
    ]


def test_pipeline_manifest_uses_the_receipts_recorded_reference() -> None:
    body = _pipeline_receipt(
        [
            {
                "source_ref": "s3://canonical/result.json",
                "uri": "s3://other/result.json",
            },
            {"uri": "", "bucket": "explicit", "s3_key": "result.json"},
        ]
    )
    assert [
        (out["bucket"], out["key"])
        for out in body["result_manifest"]["outputs"]
    ] == [("canonical", "result.json"), ("explicit", "result.json")]
    assert body["outputs"][0]["source_ref"] == "s3://canonical/result.json"


def test_receipt_joins_every_record_of_the_job() -> None:
    assert _sections(_receipt(_Store()).json()) == {
        "artifacts": ["results/t.csv"],
        "a2l_artifacts": ["a2l-1"],
        "knowledge_jobs": ["job-ingest01", "job-underst1"],
        "knowledge_artifact_ids": ["wfart-aaaa"],
        "warnings": [],
    }


def test_every_joined_row_is_bound_to_the_jobs_project() -> None:
    conn = _Conn(_tables())
    _receipt(_Store(conn))
    assert len(conn.executed) == 4
    for sql, params in conn.executed:
        assert params[:2] == (JOB_ID, "pa"), sql
        assert "project_id" in sql
    # The pooled connection goes back, with no transaction left open.
    assert conn.rollbacks == 4


@pytest.mark.parametrize("caller", [BOB, ALICE_ELSEWHERE], ids=["other-user", "other-project"])
def test_a_foreign_job_reads_like_an_unknown_one(caller: CallerIdentity) -> None:
    conn = _Conn(_tables())
    foreign = _receipt(_Store(conn), caller)
    unknown = _receipt(_Store(conn), caller, job_id="job-zzzzzzzzzzzz")
    assert foreign.status_code == unknown.status_code == 404
    assert foreign.text.replace(JOB_ID, "<id>") == unknown.text.replace("job-zzzzzzzzzzzz", "<id>")
    assert conn.executed == []  # nothing joined for a refused caller


def test_admin_reads_any_receipt() -> None:
    assert _receipt(_Store(), ADMIN).status_code == 200


def test_an_unreadable_section_is_a_named_warning() -> None:
    conn = _Conn(_tables(), broken={"a2l_artifacts"})
    body = _receipt(_Store(conn)).json()
    assert body["a2l_artifacts"] == []
    assert body["warnings"] == [{"section": "a2l_artifacts", "reason": "RuntimeError"}]
    assert [a["name"] for a in body["artifacts"]] == ["results/t.csv"]
    assert body["knowledge_artifact_ids"] == ["wfart-aaaa"]


def test_no_commit_attempt_lists_no_outputs() -> None:
    store = _Store()
    store.get_job = lambda _id: Job(**{**_job().__dict__, "commit_attempt_id": None})
    body = _receipt(store).json()
    assert body["commit_attempt"] is None
    assert body["outputs"] == []


# ── step-level ingest (StepOutput.ingest under the steps' allowlist) ───────


def _steps(*outputs: list | None) -> list[dict[str, Any]]:
    steps = []
    for i, declared in enumerate(outputs):
        step: dict[str, Any] = {"name": f"s{i}", "entrypoint": "m:C"}
        if declared is not None:
            step["outputs"] = declared
        steps.append(step)
    return steps


def _results(**keys: list[str]) -> dict[str, Any]:
    return {name: SimpleNamespace(output_keys=k) for name, k in keys.items()}


def test_no_declared_flag_keeps_ingesting_everything() -> None:
    assert ingest_selection(_steps(None, [{"name": "o"}]), _results(s0=["a"], s1=["b"])) is None


def test_declared_flags_select_the_steps_keys() -> None:
    steps = _steps(
        [{"name": "table", "path_or_ref": "results/", "ingest": True}],
        [{"name": "scratch", "ingest": False}],
        [{"name": "all", "ingest": True}],
    )
    results = _results(
        s0=["results/t.csv", "results", "resultsX/y", "tmp/z"], s1=["scratch/x"], s2=["c/d"]
    )
    assert ingest_selection(steps, results) == ["c/d", "results", "results/t.csv"]


def test_a_staged_steps_path_or_ref_admits_its_stored_key() -> None:
    # The HPC step lane rewrites a step's logical keys to runs/<run>/<step>/...
    # (step_staging.rewrite_output_keys); path_or_ref names the logical key.
    steps = _steps([{"name": "table", "path_or_ref": "results/", "ingest": True}])
    staged = ["runs/exec-1/s0/results/t.csv", "runs/exec-1/s0/tmp/z"]
    assert ingest_selection(steps, _results(s0=staged)) == ["runs/exec-1/s0/results/t.csv"]


def test_uri_form_output_keys_select_the_stored_blob() -> None:
    steps = _steps([{"name": "all", "ingest": True}])
    uri = "s3://out/runs/exec-1/s0/results/t.csv"
    selected = ingest_selection(steps, _results(s0=[uri]))
    assert selected == ["runs/exec-1/s0/results/t.csv"]
    record = _record({"out/runs/exec-1/s0/results/t.csv": b"1"})
    record.results["ingest_keys"] = selected
    (desc,) = _persist(record)
    assert "ingest" not in desc  # the stored blob matches, so it is ingested


def _record(blobs: dict[str, bytes]) -> SimpleNamespace:
    return SimpleNamespace(
        results={"blobs": blobs}, execution_id="wf-1", workflow_name="demo", user_id="alice"
    )


def test_runner_records_the_selection_only_when_flags_are_declared() -> None:
    declared = _record({})
    levels = [_steps([{"name": "o", "path_or_ref": "keep", "ingest": True}])]
    _stamp_ingest_selection(declared, levels, _results(s0=["keep/a", "drop/b"]))
    assert declared.results["ingest_keys"] == ["keep/a"]
    legacy = _record({})
    _stamp_ingest_selection(legacy, [_steps(None)], _results(s0=["keep/a"]))
    assert "ingest_keys" not in legacy.results


class _S3:
    def put_object(self, **_: Any) -> dict:
        return {}


def _persist(record: SimpleNamespace) -> list[dict[str, Any]]:
    return wr._persist_run_artifacts(
        record=record,
        job=SimpleNamespace(job_id=JOB_ID, user_id="alice", project_id="pa", spec={}),
        attempt=SimpleNamespace(attempt_id="att-2", attempt_no=2, output_prefix="jobs/x/a2"),
        s3_client=_S3(),
        artifact_store=SimpleNamespace(create=lambda _a: SimpleNamespace(id=uuid.uuid4())),
    )


def test_outputs_outside_the_selection_are_stored_but_marked() -> None:
    record = _record({"bkt/keep/a": b"1", "bkt/drop/b": b"2"})
    record.results["ingest_keys"] = ["keep/a"]
    stored = {d["name"]: d for d in _persist(record)}
    assert set(stored) == {"keep/a", "drop/b"}  # both kept and registered
    assert "ingest" not in stored["keep/a"]
    assert stored["drop/b"]["ingest"] is False


def test_legacy_descriptors_keep_their_shape() -> None:
    (desc,) = _persist(_record({"bkt/keep/a": b"1"}))
    assert "ingest" not in desc


class _MetricsPool:
    def __init__(self, metrics: dict) -> None:
        self.metrics = metrics

    async def fetchval(self, _sql: str, _att: str) -> dict:
        return self.metrics


def _collected(monkeypatch: pytest.MonkeyPatch, artifacts: list[dict]) -> list[dict]:
    _metrics_hold(monkeypatch, artifacts)
    return ka._collect_artifact_ids(SimpleNamespace(job_id=JOB_ID))


def _metrics_hold(monkeypatch: pytest.MonkeyPatch, artifacts: list[dict]) -> None:
    """The commit attempt's metrics hold *artifacts* (no database)."""
    import asyncio
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _pool():
        yield _MetricsPool({"artifacts": artifacts})

    async def _attempts(_pool: Any, _job: Any) -> list[str]:
        return ["att-2"]

    monkeypatch.setattr(ka, "_resolve_knowledge_dsn", lambda: "postgresql://x")
    monkeypatch.setattr(ka, "_open_pool", _pool)
    monkeypatch.setattr(ka, "_resolve_succeeded_attempts", _attempts)
    monkeypatch.setattr(ka, "_run_coroutine_sync", lambda coro, _l="": asyncio.run(coro))


def test_auto_ingest_skips_outputs_outside_the_selection(monkeypatch) -> None:
    assert [a["artifact_id"] for a in _collected(monkeypatch, OUTPUTS)] == ["wfart-aaaa"]


def test_a_denied_ingest_makes_no_job(monkeypatch: pytest.MonkeyPatch) -> None:
    denied = [{**o, "ingest": False} for o in OUTPUTS]
    submitted: list[Any] = []
    _metrics_hold(monkeypatch, denied)
    monkeypatch.setattr(ka, "_enqueue_ingest_chain", lambda *a, **_k: submitted.append(a) or ["j"])
    job = SimpleNamespace(job_id=JOB_ID, project_id="pa", user_id="alice", spec={})
    assert ka.enqueue_knowledge_ingest(job, SimpleNamespace(attempt_id="att-2")) == []
    assert submitted == []


def test_the_ingest_job_names_the_run_it_came_from(monkeypatch: pytest.MonkeyPatch) -> None:
    from umrs.jobs import service

    seen: list[Any] = []
    fake = SimpleNamespace(submit_job=lambda sub: seen.append(sub) or "job-ingest01")
    monkeypatch.setattr(service, "get_job_service", lambda: fake)
    monkeypatch.setattr(ka, "_store_artifact_provenance", lambda *_a, **_k: None)
    job = SimpleNamespace(job_id=JOB_ID, priority=0, spec={})
    ka._enqueue_ingest_job(OUTPUTS[:1], "b", "pa", "alice", job, None, "demo", "*")
    assert seen[0].spec["parent_job_id"] == JOB_ID


# ── Postgres: the SQL itself, in a scratch schema ──────────────────────────

_DDL = (
    "CREATE TABLE artifacts (id UUID PRIMARY KEY, name TEXT, uri TEXT, size_bytes BIGINT,"
    " checksum TEXT, project_id TEXT, job_id TEXT, created_at TIMESTAMPTZ DEFAULT now())",
    "CREATE TABLE a2l_artifacts (id TEXT PRIMARY KEY, type TEXT, uri TEXT, status TEXT,"
    " project_id TEXT, job_id TEXT, deleted_at TIMESTAMPTZ,"
    " created_at TIMESTAMPTZ DEFAULT now())",
    "CREATE TABLE jobs (job_id TEXT PRIMARY KEY, project_id TEXT, job_type TEXT, status TEXT,"
    " spec JSONB, created_at TIMESTAMPTZ DEFAULT now())",
    "CREATE TABLE knowledge_artifacts (artifact_id TEXT PRIMARY KEY, project_id TEXT,"
    " metadata JSONB)",
)
_ROWS = (
    "INSERT INTO artifacts (id, name, uri, project_id, job_id) VALUES"
    f" (gen_random_uuid(), 'mine', 's3://b/m', 'pa', '{JOB_ID}'),"
    f" (gen_random_uuid(), 'other-project', 's3://b/o', 'pb', '{JOB_ID}')",
    "INSERT INTO a2l_artifacts (id, type, uri, status, project_id, job_id, deleted_at) VALUES"
    f" ('a1', 'result', 's3://b/m', 'completed', 'pa', '{JOB_ID}', NULL),"
    f" ('a2', 'result', 's3://b/d', 'completed', 'pa', '{JOB_ID}', now())",
    "INSERT INTO jobs (job_id, project_id, job_type, status, spec) VALUES"
    f" ('ki', 'pa', 'knowledge_ingest', 'succeeded', '{{\"parent_job_id\": \"{JOB_ID}\"}}'),"
    f" ('ku', 'pb', 'knowledge_understand', 'queued', '{{\"parent_job_id\": \"{JOB_ID}\"}}'),"
    f" ('kx', 'pa', 'workflow_run', 'queued', '{{\"parent_job_id\": \"{JOB_ID}\"}}')",
    "INSERT INTO knowledge_artifacts VALUES"
    f" ('k1', 'pa', '{{\"produced_by_job_id\": \"{JOB_ID}\"}}'),"
    f" ('k2', 'pb', '{{\"produced_by_job_id\": \"{JOB_ID}\"}}')",
)


class _SchemaPool:
    def __init__(self, conn: Any) -> None:
        self.conn = conn

    def getconn(self) -> Any:
        return self.conn

    def putconn(self, _conn: Any) -> None:
        return None


@pytest.fixture
def scratch_schema(db_connection: Any) -> Any:
    """A committed scratch schema holding the four joined tables (the
    receipt's own rollback would drop uncommitted rows); dropped after."""
    schema = f"receipt_{uuid.uuid4().hex[:10]}"
    with db_connection.cursor() as cur:
        cur.execute(f"CREATE SCHEMA {schema}; SET search_path TO {schema}, public")
        cur.execute(";".join(_DDL + _ROWS))
    db_connection.commit()
    yield db_connection
    with db_connection.cursor() as cur:
        cur.execute(f"DROP SCHEMA {schema} CASCADE")
    db_connection.commit()


def test_receipt_sql_on_postgres(scratch_schema: Any) -> None:
    store = _Store()
    store.db_pool = _SchemaPool(scratch_schema)
    assert _sections(_receipt(store).json()) == {
        "artifacts": ["mine"],
        "a2l_artifacts": ["a1"],
        "knowledge_jobs": ["ki"],
        "knowledge_artifact_ids": ["k1"],
        "warnings": [],
    }
