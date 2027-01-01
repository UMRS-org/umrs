"""Regression tests for consuming batch inference's final in-memory status."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from umrs.jobs.batch_infer import (
    BatchInferBackend,
    BatchInferStatusChecker,
    BatchTaskContext,
    BatchTaskRegistry,
)
from umrs.jobs.download_safety import DownloadCancelledError
from umrs.jobs.models import (
    AttemptStatus,
    Job,
    JobAttempt,
    JobStatus,
    JobType,
    RestartPolicy,
)
from umrs.jobs.monitor import AttemptMonitor, CompositeStatusChecker


class _FakeObjectStore:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs) -> None:
        self.objects[(Bucket, Key)] = Body


def _job(job_id: str = "job-final") -> Job:
    return Job(
        job_id=job_id,
        job_type=JobType.BATCH_INFER,
        project_id="project-final",
        user_id="user-final",
        spec={"model": "test-model", "prompts": ["one prompt"]},
        idempotency_key="",
        status=JobStatus.RUNNING,
        restart_policy=RestartPolicy.NEVER,
        desired_max_attempts=1,
    )


def _attempt(attempt_id: str = "attempt-final", job_id: str = "job-final") -> JobAttempt:
    return JobAttempt(
        attempt_id=attempt_id,
        job_id=job_id,
        attempt_no=1,
        backend="batch_infer",
        status=AttemptStatus.RUNNING,
    )


def _context(attempt_id: str = "attempt-final") -> BatchTaskContext:
    return BatchTaskContext(
        job_id="job-final",
        attempt_id=attempt_id,
        attempt_no=1,
        project_id="project-final",
        model="test-model",
        prompts_ref="",
        prompts=[],
        max_content_len=8000,
        continue_on_error=False,
        endpoint_host="endpoint",
        endpoint_port=8000,
        endpoint_model="test-model",
        endpoint_tier="system",
    )


def _run(coroutine, registry):
    with patch("umrs.jobs.batch_infer.get_batch_registry", return_value=registry):
        return asyncio.run(coroutine)


def _backend_and_checker(registry):
    """Construct through the original API while isolating the in-memory registry."""
    with patch("umrs.jobs.batch_infer.get_batch_registry", return_value=registry):
        return BatchInferBackend(), BatchInferStatusChecker()


async def _check_then_commit(checker, attempt=None, job=None):
    """Model the monitor's successful terminal-update handoff."""
    attempt = attempt or _attempt()
    job = job or _job()
    result = await checker.check_status(attempt, job)
    await checker._post_commit_terminal_result(attempt, job, result)
    return result


def test_finished_job_reports_success_with_result_key_and_size_then_is_removed():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    store = _FakeObjectStore()
    config = SimpleNamespace(bucket="results", get_client=lambda: store)
    job = _job()
    attempt = _attempt()

    with (
        patch("umrs.jobs.batch_infer.get_s3_config", return_value=config),
        patch("umrs.jobs.batch_infer.get_registry") as get_registry,
        patch(
            "umrs.jobs.batch_infer._run_one_row",
            new=AsyncMock(return_value={"ok": True, "output": "done"}),
        ),
    ):
        endpoint = MagicMock(model="test-model", host="endpoint", port=8000)
        endpoint.metadata = {}
        get_registry.return_value.list_all.return_value = [endpoint]

        async def execute_and_check():
            await backend.submit_job(job, attempt)
            await asyncio.gather(*backend._handles.values())
            return await _check_then_commit(checker, attempt, job)

        result = _run(execute_and_check(), registry)

    assert result.status == "succeeded"
    assert result.metrics["s3_key"] == "jobs/job-final/attempt_1/results.jsonl"
    assert result.metrics["size_bytes"] == len(store.objects[("results", result.metrics["s3_key"])])
    assert result.metrics["rows_total"] == 1
    assert _run(registry.get(attempt.attempt_id), registry) is None


def test_failed_job_reports_error_then_is_removed():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    ctx = _context()

    async def execute_and_check():
        await registry.register(ctx)
        with patch(
            "umrs.jobs.batch_infer.BatchInferBackend._drive_rows",
            side_effect=RuntimeError("inference exploded"),
        ):
            await backend._execute(ctx)
        return await _check_then_commit(checker)

    result = _run(execute_and_check(), registry)

    assert result.status == "failed"
    assert result.exit_reason == "inference exploded"
    assert _run(registry.get(ctx.attempt_id), registry) is None


def test_cancelled_job_reports_cancelled_then_is_removed():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    ctx = _context()
    backend._cancelled.add(ctx.attempt_id)

    async def execute_and_check():
        await registry.register(ctx)
        with patch("umrs.jobs.batch_infer._iter_s3_prompts", return_value=["one prompt"]):
            await backend._execute(ctx)
        return await _check_then_commit(checker)

    result = _run(execute_and_check(), registry)

    assert result.status == "cancelled"
    assert "cancelled" in (result.exit_reason or "")
    assert _run(registry.get(ctx.attempt_id), registry) is None


@pytest.mark.parametrize(
    ("state", "store_method", "expected_status"),
    [
        ("completed", "mark_attempt_succeeded", "succeeded"),
        ("failed", "mark_attempt_failed", "failed"),
        ("cancelled", "cancel_job", "cancelled"),
    ],
)
def test_terminal_context_is_consumed_only_after_monitor_commit(
    state, store_method, expected_status
):
    registry = BatchTaskRegistry()
    checker = BatchInferStatusChecker(batch_registry=registry)
    composite = CompositeStatusChecker()
    composite.register(JobType.BATCH_INFER, checker)
    ctx = _context()
    ctx.progress = {"status": state, "s3_key": "jobs/job-final/results.jsonl"}
    if state == "completed":
        ctx.progress.update(size_bytes=128, content_hash="a" * 64)
    if state == "failed":
        ctx.progress["error"] = "inference failed"
    elif state == "cancelled":
        ctx.progress["cancel_reason"] = "stop requested"

    store = MagicMock()
    job = _job()
    attempt = _attempt()
    store.get_job.return_value = job
    terminal_update = getattr(store, store_method)
    terminal_update.side_effect = [RuntimeError("durable update failed"), None]
    remove = AsyncMock(wraps=registry.remove)
    registry.remove = remove
    monitor = AttemptMonitor(job_store=store, status_checker=composite)

    async def exercise():
        await registry.register(ctx)
        with patch.object(monitor, "_autopin_result_artifacts"):
            await monitor._check_attempt(attempt)
            assert await registry.get(attempt.attempt_id) is ctx

            # The next poll sees the same terminal result after the failed update.
            retry = await checker.check_status(attempt, job)
            assert retry.status == expected_status
            assert retry.metrics["status"] == state

            await monitor._check_attempt(attempt)
            assert await registry.get(attempt.attempt_id) is None

            # A later poll has the old missing-context behavior and cannot commit twice.
            await monitor._check_attempt(attempt)

    _run(exercise(), registry)

    assert terminal_update.call_count == 2
    assert remove.await_count == 1


def test_task_cancellation_reports_cancelled_then_is_removed():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    ctx = _context()
    store = _FakeObjectStore()
    config = SimpleNamespace(bucket="results", get_client=lambda: store)

    async def execute_and_cancel():
        started = asyncio.Event()
        never = asyncio.Event()

        async def wait_for_cancel(*_args, **_kwargs):
            started.set()
            await never.wait()

        with (
            patch("umrs.jobs.batch_infer.get_s3_config", return_value=config),
            patch("umrs.jobs.batch_infer._iter_s3_prompts", return_value=["one prompt"]),
            patch("umrs.jobs.batch_infer._run_one_row", new=wait_for_cancel),
            patch("umrs.jobs.batch_infer._build_context", return_value=ctx),
        ):
            attempt_id = await backend.submit_job(_job(), _attempt())
            task = backend._handles[attempt_id]
            await started.wait()
            backend._on_durable_cancel(ctx.job_id)
            await task
        return await _check_then_commit(checker)

    result = _run(execute_and_cancel(), registry)

    assert result.status == "cancelled"
    assert "cancelled" in (result.exit_reason or "")
    assert _run(registry.get(ctx.attempt_id), registry) is None


def test_submitted_job_cancellation_reaches_terminal_status():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    store = _FakeObjectStore()
    config = SimpleNamespace(bucket="results", get_client=lambda: store)
    job = _job()
    job.spec["prompts"] = ["first prompt", "second prompt"]
    attempt = _attempt()

    with (
        patch("umrs.jobs.batch_infer.get_s3_config", return_value=config),
        patch("umrs.jobs.batch_infer.get_registry") as get_registry,
    ):
        endpoint = MagicMock(model="test-model", host="endpoint", port=8000)
        endpoint.metadata = {}
        get_registry.return_value.list_all.return_value = [endpoint]

        async def execute_cancel_and_check():
            second_row_started = asyncio.Event()
            never = asyncio.Event()

            async def run_row(_client, _ctx, prompt_text):
                if prompt_text == "second prompt":
                    second_row_started.set()
                    await never.wait()
                return {"ok": True, "prompt": prompt_text, "output": "done"}

            with patch("umrs.jobs.batch_infer._run_one_row", new=run_row):
                attempt_id = await backend.submit_job(job, attempt)
                task = backend._handles[attempt_id]
                await second_row_started.wait()
                assert backend.cancel_attempt(attempt_id) is True
                await task
            return await _check_then_commit(checker, attempt, job)

        result = _run(execute_cancel_and_check(), registry)

    assert result.status == "cancelled"
    assert result.exit_reason == "cancelled: cancelled mid-loop"
    assert result.metrics["rows_done"] == 1
    assert result.metrics["s3_key"] == "jobs/job-final/attempt_1/results.jsonl"
    result_body = store.objects[("results", result.metrics["s3_key"])]
    assert result.metrics["size_bytes"] == len(result_body)
    assert _run(registry.get(attempt.attempt_id), registry) is None


def test_cancelled_batch_survives_partial_result_upload_failure():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    ctx = _context()
    ctx.prompts = ["first prompt", "second prompt"]

    async def execute_cancel_and_check():
        await registry.register(ctx)

        async def complete_row(*_args, **_kwargs):
            backend.cancel_attempt(ctx.attempt_id)
            return {"ok": True, "output": "completed"}

        with (
            patch("umrs.jobs.batch_infer._run_one_row", new=complete_row),
            patch(
                "umrs.jobs.batch_infer._upload_partial_results",
                new=AsyncMock(side_effect=RuntimeError("partial upload failed")),
            ) as upload_partial,
        ):
            await backend._execute(ctx)

        upload_partial.assert_awaited_once()
        assert await registry.get(ctx.attempt_id) is ctx
        return await _check_then_commit(checker)

    result = _run(execute_cancel_and_check(), registry)

    assert result.status == "cancelled"
    assert result.exit_reason == "cancelled: attempt attempt-final cancelled"
    assert result.metrics["rows_total"] == 2
    assert result.metrics["rows_done"] == 1
    assert result.metrics["rows_ok"] == 1
    assert result.metrics["rows_failed"] == 0
    assert _run(registry.get(ctx.attempt_id), registry) is None


def test_cancel_during_final_result_upload_keeps_batch_cancelled():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    ctx = _context()
    ctx.prompts = ["only prompt"]
    attempt = _attempt()
    job = _job()
    result_key = "jobs/job-final/attempt_1/results.jsonl"
    upload_partial = AsyncMock(return_value=result_key)

    async def execute_cancel_and_check():
        await registry.register(ctx)
        upload_started = asyncio.Event()
        release_upload = asyncio.Event()

        async def upload_results(*_args, **_kwargs):
            upload_started.set()
            await release_upload.wait()
            return result_key

        with (
            patch(
                "umrs.jobs.batch_infer._run_one_row",
                new=AsyncMock(return_value={"ok": True, "output": "done"}),
            ),
            patch("umrs.jobs.batch_infer._upload_results", new=upload_results),
            patch(
                "umrs.jobs.batch_infer._upload_partial_results",
                new=upload_partial,
            ),
        ):
            execution = asyncio.create_task(backend._execute(ctx))
            await upload_started.wait()
            backend.cancel_attempt(ctx.attempt_id)
            release_upload.set()
            await execution

        assert await registry.get(attempt.attempt_id) is ctx
        return await _check_then_commit(checker, attempt, job)

    result = _run(execute_cancel_and_check(), registry)

    assert (result.status, result.exit_reason) == (
        "cancelled",
        "cancelled: attempt attempt-final cancelled",
    )
    upload_partial.assert_awaited_once()
    metrics = dict(result.metrics)
    size_bytes = metrics.pop("size_bytes")
    assert {
        key: metrics[key]
        for key in ("rows_total", "rows_done", "rows_ok", "rows_failed", "s3_key")
    } == {
        "rows_total": 1,
        "rows_done": 1,
        "rows_ok": 1,
        "rows_failed": 0,
        "s3_key": result_key,
    }
    assert size_bytes > 0
    assert ctx.attempt_id not in backend._cancelled
    assert _run(registry.get(attempt.attempt_id), registry) is None


def test_cancel_during_failed_final_result_upload_keeps_batch_cancelled():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    ctx = _context()
    ctx.prompts = ["prompt"]
    job = _job()
    attempt = _attempt()
    upload_error = RuntimeError("final upload failed")

    def cancel_and_fail_upload(*_args, **_kwargs):
        backend._cancelled.add(ctx.attempt_id)
        raise upload_error

    upload_results = AsyncMock(side_effect=cancel_and_fail_upload)
    upload_partial = AsyncMock(return_value=None)

    async def execute_cancel_and_check():
        await registry.register(ctx)
        with (
            patch(
                "umrs.jobs.batch_infer._run_one_row",
                new=AsyncMock(return_value={"ok": True, "output": "done", "usage": {}}),
            ),
            patch("umrs.jobs.batch_infer._upload_results", new=upload_results),
            patch(
                "umrs.jobs.batch_infer._upload_partial_results",
                new=upload_partial,
            ),
        ):
            await backend._execute(ctx)

        result = await checker.check_status(attempt, job)
        await checker._post_commit_terminal_result(attempt, job, result)
        return result

    result = _run(execute_cancel_and_check(), registry)

    assert (result.status, result.exit_reason) == (
        "cancelled",
        f"cancelled: attempt {ctx.attempt_id} cancelled",
    )
    upload_partial.assert_awaited_once_with(ctx, [{"ok": True, "output": "done", "usage": {}}])
    assert ctx.attempt_id not in backend._cancelled
    assert _run(registry.get(attempt.attempt_id), registry) is None


def test_failed_final_upload_cancellation_chains_upload_error():
    backend = BatchInferBackend(batch_registry=BatchTaskRegistry())
    ctx = _context()
    upload_error = RuntimeError("final upload failed")

    def cancel_and_fail_upload(*_args, **_kwargs):
        backend._cancelled.add(ctx.attempt_id)
        raise upload_error

    with (
        patch(
            "umrs.jobs.batch_infer._upload_results",
            new=AsyncMock(side_effect=cancel_and_fail_upload),
        ),
        pytest.raises(DownloadCancelledError) as caught,
    ):
        asyncio.run(backend._upload_final_results(ctx, []))

    assert caught.value.__cause__ is upload_error


def test_failed_final_result_upload_without_cancellation_remains_failed():
    registry = BatchTaskRegistry()
    backend = BatchInferBackend(batch_registry=registry)
    ctx = _context()
    ctx.prompts = ["prompt"]
    upload_error = RuntimeError("final upload failed")
    upload_results = AsyncMock(side_effect=upload_error)
    upload_partial = AsyncMock(return_value=None)

    async def execute_and_get_context():
        await registry.register(ctx)
        with (
            patch(
                "umrs.jobs.batch_infer._run_one_row",
                new=AsyncMock(return_value={"ok": True, "output": "done", "usage": {}}),
            ),
            patch("umrs.jobs.batch_infer._upload_results", new=upload_results),
            patch(
                "umrs.jobs.batch_infer._upload_partial_results",
                new=upload_partial,
            ),
        ):
            await backend._execute(ctx)
        return await registry.get(ctx.attempt_id)

    stored_ctx = _run(execute_and_get_context(), registry)

    assert stored_ctx is ctx
    assert ctx.progress["status"] == "failed"
    assert ctx.progress["error"] == str(upload_error)
    upload_partial.assert_awaited_once_with(ctx, [{"ok": True, "output": "done", "usage": {}}])
    assert ctx.attempt_id not in backend._cancelled


def test_monitor_applies_backend_cancellation_to_the_durable_job():
    registry = BatchTaskRegistry()
    _backend, checker = _backend_and_checker(registry)
    ctx = _context()
    ctx.progress = {"status": "cancelled", "cancel_reason": "stop requested"}
    job = _job()
    attempt = _attempt()
    store = MagicMock()
    store.get_job.return_value = job

    def cancel_job(job_id, reason="user_cancelled", *, attempt_id=None):
        assert (job_id, attempt_id) == (job.job_id, attempt.attempt_id)
        job.status = JobStatus.CANCELLED
        job.active_attempt_id = None
        attempt.status = AttemptStatus.FAILED
        attempt.exit_reason = f"cancelled: {reason}"

    store.cancel_job.side_effect = cancel_job
    monitor = AttemptMonitor(job_store=store, status_checker=checker)

    async def register_and_check():
        await registry.register(ctx)
        await monitor._check_attempt(attempt)

    _run(register_and_check(), registry)

    assert job.status is JobStatus.CANCELLED
    assert job.active_attempt_id is None
    assert attempt.status is AttemptStatus.FAILED
    assert attempt.exit_reason == "cancelled: stop requested"
    store.cancel_job.assert_called_once_with(
        job.job_id, reason="stop requested", attempt_id=attempt.attempt_id
    )
    store.mark_attempt_failed.assert_not_called()
    assert _run(registry.get(ctx.attempt_id), registry) is None


def test_cancelled_execution_releases_cancel_marker():
    registry = BatchTaskRegistry()
    backend, checker = _backend_and_checker(registry)
    store = _FakeObjectStore()
    config = SimpleNamespace(bucket="results", get_client=lambda: store)
    job = _job()
    job.spec["prompts"] = ["first prompt", "second prompt"]
    attempt = _attempt()

    with (
        patch("umrs.jobs.batch_infer.get_s3_config", return_value=config),
        patch("umrs.jobs.batch_infer.get_registry") as get_registry,
    ):
        endpoint = MagicMock(model="test-model", host="endpoint", port=8000)
        endpoint.metadata = {}
        get_registry.return_value.list_all.return_value = [endpoint]

        async def execute_cancel_and_check():
            second_row_started = asyncio.Event()
            never = asyncio.Event()

            async def run_row(_client, _ctx, prompt_text):
                if prompt_text == "second prompt":
                    second_row_started.set()
                    await never.wait()
                return {"ok": True, "prompt": prompt_text, "output": "done"}

            with patch("umrs.jobs.batch_infer._run_one_row", new=run_row):
                attempt_id = await backend.submit_job(job, attempt)
                task = backend._handles[attempt_id]
                await second_row_started.wait()
                assert backend.cancel_attempt(attempt_id) is True
                await task
                assert attempt_id not in backend._cancelled
            return await _check_then_commit(checker, attempt, job)

        result = _run(execute_cancel_and_check(), registry)

    assert result.status == "cancelled"
    assert result.exit_reason == "cancelled: cancelled mid-loop"
    assert result.metrics["rows_done"] == 1
    assert result.metrics["s3_key"] == "jobs/job-final/attempt_1/results.jsonl"
    result_body = store.objects[("results", result.metrics["s3_key"])]
    assert result.metrics["size_bytes"] == len(result_body)
    assert _run(registry.get(attempt.attempt_id), registry) is None


@pytest.mark.parametrize(
    ("state", "expected_status"),
    [("running", "running"), (None, "running")],
)
def test_unfinished_or_missing_job_stays_registered_and_running(state, expected_status):
    registry = BatchTaskRegistry()
    _backend, checker = _backend_and_checker(registry)
    ctx = _context()
    ctx.progress = {} if state is None else {"status": state}

    async def register_and_check():
        await registry.register(ctx)
        return await checker.check_status(_attempt(), _job())

    result = _run(register_and_check(), registry)

    assert result.status == expected_status
    assert _run(registry.get(ctx.attempt_id), registry) is ctx
