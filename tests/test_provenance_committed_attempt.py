"""Execution provenance describes the attempt whose artifacts are exposed."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from umrs.jobs.provenance import build_provenance

_CREATED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _job(commit_attempt_id: str | None = "att-committed") -> SimpleNamespace:
    return SimpleNamespace(
        job_id="job-1",
        job_type="workflow_run",
        project_id="project-1",
        user_id="user-1",
        status="succeeded",
        spec={
            "model": "model-a",
            "model_path": "/models/model-a",
            "model_version": "v1",
            "model_source": "filesystem_path",
            "workflow_name": "workflow-a",
            "execution_id": "execution-1",
            "parent_job_id": "parent-job-1",
        },
        created_at=_CREATED_AT,
        commit_attempt_id=commit_attempt_id,
        restart_policy="on_failure",
        desired_max_attempts=3,
        idempotency_key="idempotency-" + "1",
    )


def _attempt(
    attempt_id: str,
    attempt_no: int,
    backend: str,
    umrs_instance_id: str,
    started_at: datetime,
    ended_at: datetime,
    status: str = "failed",
) -> SimpleNamespace:
    return SimpleNamespace(
        attempt_id=attempt_id,
        attempt_no=attempt_no,
        backend=backend,
        backend_ref=f"backend-ref-{attempt_no}",
        status=status,
        started_at=started_at,
        ended_at=ended_at,
        exit_reason=None if status == "succeeded" else "attempt failed",
        umrs_instance_id=umrs_instance_id,
        log_uri=f"s3://artifacts/{attempt_id}.log",
        metrics={
            "artifacts": [
                {
                    "uri": f"s3://artifacts/{attempt_id}.out",
                    "media_type": "application/octet-stream",
                    "sha256": f"{attempt_no:064d}",
                }
            ]
        },
    )


def _attempts() -> list[SimpleNamespace]:
    return [
        _attempt(
            "att-failed-before",
            1,
            "slurm",
            "umrs-before",
            _CREATED_AT + timedelta(minutes=1),
            _CREATED_AT + timedelta(minutes=2),
        ),
        _attempt(
            "att-committed",
            2,
            "k8s",
            "umrs-committed",
            _CREATED_AT + timedelta(minutes=3),
            _CREATED_AT + timedelta(minutes=4),
            status="succeeded",
        ),
        _attempt(
            "att-failed-after",
            3,
            "compose",
            "umrs-after",
            _CREATED_AT + timedelta(minutes=5),
            _CREATED_AT + timedelta(minutes=6),
        ),
    ]


def _artifact_uris(attempts: list[SimpleNamespace]) -> list[str]:
    return [
        uri
        for attempt in attempts
        for uri in (
            attempt.log_uri,
            attempt.metrics["artifacts"][0]["uri"],
        )
    ]


def _assert_history_and_artifacts(record, attempts, committed):
    assert (
        [summary.attempt_id for summary in record.attempts],
        [summary.ended_at for summary in record.attempts],
    ) == (
        [attempt.attempt_id for attempt in attempts],
        [attempt.ended_at.isoformat() for attempt in attempts],
    )
    assert (
        record.total_attempts,
        record.commit_attempt_id,
        [artifact.uri for artifact in record.artifacts],
    ) == (len(attempts), committed.attempt_id, _artifact_uris([committed]))


def test_committed_attempt_anchors_execution_provenance():
    attempts = _attempts()
    job = _job()

    record = build_provenance(job, attempts)

    committed = attempts[1]
    assert (
        record.completed_at,
        record.total_duration_seconds,
        record.execution_authority,
        record.umrs_instance_id,
    ) == (committed.ended_at.isoformat(), 240.0, committed.backend, committed.umrs_instance_id)
    _assert_history_and_artifacts(record, attempts, committed)

    assert record.spec == job.spec
    assert (record.model.name, record.model.version) == ("model-a", "v1")
    assert (record.workflow_name, record.execution_id, record.parent_job_id) == (
        "workflow-a",
        "execution-1",
        "parent-job-1",
    )
    assert (record.restart_policy, record.max_attempts, record.idempotency_key) == (
        "on_failure",
        3,
        "idempotency-1",
    )


@pytest.mark.parametrize("commit_attempt_id", [None, "att-missing"])
def test_missing_commit_pointer_preserves_legacy_execution_provenance(
    commit_attempt_id: str | None,
):
    attempts = _attempts()

    record = build_provenance(_job(commit_attempt_id), attempts)

    latest_ended_at = max(attempt.ended_at for attempt in attempts)
    assert (
        record.completed_at,
        record.total_duration_seconds,
        record.execution_authority,
        record.umrs_instance_id,
    ) == (
        latest_ended_at.isoformat(),
        360.0,
        attempts[0].backend,
        attempts[-1].umrs_instance_id,
    )
    assert (record.commit_attempt_id, [summary.attempt_id for summary in record.attempts]) == (
        commit_attempt_id,
        [attempt.attempt_id for attempt in attempts],
    )

    artifact_attempts = [] if commit_attempt_id else attempts
    assert [artifact.uri for artifact in record.artifacts] == _artifact_uris(artifact_attempts)
