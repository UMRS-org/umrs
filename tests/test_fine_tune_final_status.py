"""Regression tests for fine-tune cancellation and terminal context cleanup."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

from umrs.jobs.fine_tune import (
    FineTuneStatusChecker,
    FineTuneTaskContext,
    FineTuneTaskRegistry,
)
from umrs.jobs.models import (
    AttemptStatus,
    Job,
    JobAttempt,
    JobStatus,
    JobType,
    RestartPolicy,
)
from umrs.jobs.monitor import AttemptMonitor


def _job() -> Job:
    return Job(
        job_id="job-final",
        job_type=JobType.FINE_TUNE,
        project_id="project-final",
        user_id="user-final",
        spec={},
        idempotency_key="",
        status=JobStatus.RUNNING,
        restart_policy=RestartPolicy.NEVER,
        desired_max_attempts=1,
    )


def _attempt(attempt_id: str = "attempt-final") -> JobAttempt:
    return JobAttempt(
        attempt_id=attempt_id,
        job_id="job-final",
        attempt_no=1,
        backend="fine_tune",
        status=AttemptStatus.RUNNING,
    )


def _context(attempt_id: str = "attempt-final") -> FineTuneTaskContext:
    return FineTuneTaskContext(
        job_id="job-final",
        attempt_id=attempt_id,
        attempt_no=1,
        project_id="project-final",
        target_model="catalog-model",
        dataset_ref="dataset:training",
        adapter_name="adapter-final",
        rank=8,
        epochs=1,
        max_seq_len=2048,
        site="test-site",
        progress={"status": "cancelled", "cancel_reason": "operator stopped training"},
    )


def _run(coroutine, registry: FineTuneTaskRegistry):
    with patch("umrs.jobs.fine_tune.get_fine_tune_registry", return_value=registry):
        return asyncio.run(coroutine)


def test_cancelled_fine_tune_preserves_status_and_releases_context():
    registry = FineTuneTaskRegistry()
    checker = FineTuneStatusChecker()
    attempt = _attempt()
    job = _job()
    ctx = _context()
    other_ctx = _context("attempt-other")
    store = MagicMock()
    store.get_job.return_value = job
    monitor = AttemptMonitor(store, checker)

    async def check_and_commit():
        await registry.register(ctx)
        await registry.register(other_ctx)

        result = await checker.check_status(attempt, job)
        assert result.status == "cancelled"
        assert result.exit_reason == "cancelled: operator stopped training"
        assert result.metrics == ctx.progress
        assert await registry.get(attempt.attempt_id) is ctx

        await monitor._check_attempt(attempt)
        assert await registry.get(attempt.attempt_id) is None
        assert await registry.get(other_ctx.attempt_id) is other_ctx

        # Releasing an already absent attempt is idempotent.
        await checker._post_commit_terminal_result(attempt, job, result)

    _run(check_and_commit(), registry)

    store.cancel_job.assert_called_once_with(
        job.job_id, reason="operator stopped training", attempt_id=attempt.attempt_id
    )
    store.mark_attempt_failed.assert_not_called()


def test_failed_terminal_commit_retains_fine_tune_context():
    registry = FineTuneTaskRegistry()
    checker = FineTuneStatusChecker()
    attempt = _attempt()
    job = _job()
    ctx = _context()
    store = MagicMock()
    store.get_job.return_value = job
    store.cancel_job.side_effect = RuntimeError("terminal commit failed")
    monitor = AttemptMonitor(store, checker)

    async def check_with_failed_commit():
        await registry.register(ctx)
        result = await checker.check_status(attempt, job)
        assert result.status == "cancelled"

        await monitor._check_attempt(attempt)

        assert await registry.get(attempt.attempt_id) is ctx

    _run(check_with_failed_commit(), registry)

    store.cancel_job.assert_called_once_with(
        job.job_id, reason="operator stopped training", attempt_id=attempt.attempt_id
    )
