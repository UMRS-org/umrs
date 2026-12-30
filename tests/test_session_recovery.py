"""Tests for inspecting durable session state after a lost job."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from umrs.jobs.checkpoint_store import CheckpointStore
from umrs.jobs.execution_trace_store import ExecutionTraceStore
from umrs.jobs.models import (
    AttemptStatus,
    Job,
    JobAttempt,
    JobStatus,
    JobType,
    RestartPolicy,
)
from umrs.jobs.session_recovery import SessionRecoverer


class _FakeJobStore:
    def __init__(self, jobs: list[Job], attempts: list[JobAttempt]) -> None:
        self._jobs = {job.job_id: job for job in jobs}
        self._attempts = attempts

    def get_job(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def get_attempts_for_job(self, job_id: str) -> list[JobAttempt]:
        return [attempt for attempt in self._attempts if attempt.job_id == job_id]


def _job(
    job_id: str = "job-1",
    *,
    restart_policy: RestartPolicy = RestartPolicy.ON_FAILURE,
    desired_max_attempts: int = 3,
) -> Job:
    return Job(
        job_id=job_id,
        project_id="project-1",
        user_id="user-1",
        job_type=JobType.WORKFLOW_RUN,
        spec={},
        idempotency_key=f"{job_id}-key",
        status=JobStatus.FAILED,
        desired_max_attempts=desired_max_attempts,
        restart_policy=restart_policy,
    )


def _attempts(job_id: str, count: int) -> list[JobAttempt]:
    return [
        JobAttempt(
            attempt_id=f"attempt-{number}",
            job_id=job_id,
            attempt_no=number,
            backend="fake",
            status=AttemptStatus.FAILED,
        )
        for number in range(1, count + 1)
    ]


def _recoverer(
    job_store: _FakeJobStore,
    trace_store: ExecutionTraceStore,
    checkpoint_store: CheckpointStore,
) -> SessionRecoverer:
    return SessionRecoverer(
        job_store=job_store,
        trace_store=trace_store,
        checkpoint_store=checkpoint_store,
    )


def test_recover_uses_job_attempts_and_checkpoint_job_id() -> None:
    job = _job(desired_max_attempts=3)
    attempts = _attempts(job.job_id, 2)
    traces = ExecutionTraceStore()
    trace = traces.create_trace(
        job_id=job.job_id,
        attempt_id="attempt-2",
        step_name="train",
    )
    traces.start_trace(trace.trace_id)
    traces.fail_trace(trace.trace_id, error="worker lost")
    checkpoints = CheckpointStore()
    checkpoints.save_checkpoint(
        job_id=job.job_id,
        attempt_id="attempt-2",
        step_name="train",
        state_inline={"epoch": 1},
    )
    recoverer = _recoverer(_FakeJobStore([job], attempts), traces, checkpoints)

    with (
        patch.object(job, "can_retry", wraps=job.can_retry) as can_retry,
        patch.object(
            checkpoints, "latest_checkpoint", wraps=checkpoints.latest_checkpoint
        ) as latest_checkpoint,
    ):
        result = recoverer.recover_sessions([job.job_id])

    can_retry.assert_called_once_with(2)
    latest_checkpoint.assert_called_once_with(job.job_id, "attempt-2", "train")
    assert (result.errors, result.resumable_jobs, len(result.recovered_sessions)) == (
        [],
        [job.job_id],
        1,
    )
    session = result.recovered_sessions[0]
    assert (
        session.steps[0].has_checkpoint,
        session.can_retry,
        session.job_status,
        session.first_failed_step,
        session.resume_from_step,
        [step.status for step in session.steps],
    ) == (True, True, "failed", "train", "train", ["failed"])


@pytest.mark.parametrize(
    ("checkpoint_job_id", "checkpoint_attempt_id"),
    [("job-other", "attempt-2"), ("job-1", "attempt-1")],
)
def test_recover_ignores_checkpoint_for_another_job_or_attempt(
    checkpoint_job_id: str, checkpoint_attempt_id: str
) -> None:
    job = _job()
    traces = ExecutionTraceStore()
    traces.create_trace(
        job_id=job.job_id,
        attempt_id="attempt-2",
        step_name="train",
    )
    checkpoints = CheckpointStore()
    checkpoints.save_checkpoint(
        job_id=checkpoint_job_id,
        attempt_id=checkpoint_attempt_id,
        step_name="train",
        state_inline={"epoch": 1},
    )
    recoverer = _recoverer(
        _FakeJobStore([job], _attempts(job.job_id, 2)), traces, checkpoints
    )

    result = recoverer.recover_sessions([job.job_id])

    assert result.errors == []
    assert result.recovered_sessions[0].steps[0].has_checkpoint is False


@pytest.mark.parametrize(
    ("restart_policy", "desired_max_attempts", "attempt_count"),
    [
        (RestartPolicy.NEVER, 3, 1),
        (RestartPolicy.ON_FAILURE, 2, 2),
    ],
)
def test_retry_status_preserves_policy_and_attempt_budget(
    restart_policy: RestartPolicy, desired_max_attempts: int, attempt_count: int
) -> None:
    job = _job(
        restart_policy=restart_policy,
        desired_max_attempts=desired_max_attempts,
    )
    recoverer = _recoverer(
        _FakeJobStore([job], _attempts(job.job_id, attempt_count)),
        ExecutionTraceStore(),
        CheckpointStore(),
    )

    assert recoverer._job_retry_status(job.job_id) == (False, "failed")


def test_recover_keeps_missing_job_and_no_trace_behavior() -> None:
    job = _job()
    recoverer = _recoverer(
        _FakeJobStore([job], []), ExecutionTraceStore(), CheckpointStore()
    )

    result = recoverer.recover_sessions(["job-missing", job.job_id])

    assert result.recovered_sessions == []
    assert result.resumable_jobs == []
    assert result.terminal_jobs == []
    assert result.errors == []
