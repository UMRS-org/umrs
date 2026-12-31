"""Regression tests for releasing terminal model-download contexts."""

from __future__ import annotations

import pytest
from umrs.jobs.model_download import (
    DownloadProgress,
    DownloadSource,
    DownloadTaskContext,
    DownloadTaskRegistry,
    ModelDownloadStatusChecker,
)
from umrs.jobs.models import (
    AttemptStatus,
    Job,
    JobAttempt,
    JobStatus,
    JobType,
)


def _context(attempt_id: str, status: str = "downloading") -> DownloadTaskContext:
    return DownloadTaskContext(
        job_id="job-final",
        attempt_id=attempt_id,
        source=DownloadSource.HUGGINGFACE,
        source_id="example/model",
        target_path="/models/example",
        model_name="example",
        scope="system",
        owner_id="system",
        progress=DownloadProgress(status=status),
    )


@pytest.mark.asyncio
async def test_terminal_download_releases_registry():
    registry = DownloadTaskRegistry()
    checker = ModelDownloadStatusChecker(download_registry=registry)
    job = Job(
        job_id="job-final",
        project_id="project-final",
        user_id="user-final",
        job_type=JobType.MODEL_DOWNLOAD,
        spec={},
        idempotency_key="",
        status=JobStatus.RUNNING,
    )
    attempt = JobAttempt(
        attempt_id="attempt-final",
        job_id=job.job_id,
        attempt_no=1,
        backend="model_download",
        status=AttemptStatus.RUNNING,
    )
    ctx = _context(attempt.attempt_id)
    other_ctx = _context("attempt-other")
    await registry.register(ctx)
    await registry.register(other_ctx)

    running = await checker.check_attempt(attempt, job)

    assert running.status == "running"
    assert await registry.get(attempt.attempt_id) is ctx

    ctx.progress.status = "completed"
    result = await checker.check_attempt(attempt, job)

    assert result.status == "succeeded"
    assert await registry.get(attempt.attempt_id) is ctx

    await checker._post_commit_terminal_result(attempt, job, result)

    assert await registry.get(attempt.attempt_id) is None
    assert await registry.get(other_ctx.attempt_id) is other_ctx
