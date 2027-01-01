"""Cancellation must retain attempt-scoped partial results and their metrics."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from umrs.jobs.batch_infer import BatchInferBackend, BatchInferStatusChecker, BatchTaskRegistry
from umrs.jobs.model_eval import ModelEvalBackend, ModelEvalStatusChecker, ModelEvalTaskRegistry
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType, RestartPolicy
from umrs.jobs.monitor import AttemptCheckResult, AttemptMonitor


class _FakeS3:
    bucket = "test-results"

    def __init__(self) -> None:
        self.objects: dict[str, str] = {}

    def get_client(self) -> _FakeS3:
        return self

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs) -> None:
        assert Bucket == self.bucket
        self.objects[Key] = Body.decode("utf-8")


def _job(job_type: JobType) -> Job:
    if job_type is JobType.BATCH_INFER:
        spec = {"model": "test-model", "prompts": ["first", "second"]}
    else:
        spec = {
            "target_model": "test-model",
            "bench": [
                {"prompt": "first", "expected": "answer"},
                {"prompt": "second", "expected": "answer"},
            ],
        }
    return Job(
        job_id=f"job-{job_type.value}",
        project_id="project-cancel",
        user_id="user-cancel",
        job_type=job_type,
        spec=spec,
        idempotency_key="",
        status=JobStatus.RUNNING,
        restart_policy=RestartPolicy.NEVER,
        desired_max_attempts=1,
    )


def _attempt(job: Job) -> JobAttempt:
    return JobAttempt(
        attempt_id=f"attempt-{job.job_type.value}",
        job_id=job.job_id,
        attempt_no=1,
        backend=job.job_type.value,
        status=AttemptStatus.RUNNING,
    )


def _endpoint() -> SimpleNamespace:
    return SimpleNamespace(
        host="test-endpoint", port=8000, model="test-model", metadata={"tier": "standard"}
    )


def _adapter(job_type: JobType):
    is_batch = job_type is JobType.BATCH_INFER
    module = "umrs.jobs.batch_infer" if is_batch else "umrs.jobs.model_eval"
    registry = BatchTaskRegistry() if is_batch else ModelEvalTaskRegistry()
    backend = (
        BatchInferBackend(batch_registry=registry)
        if is_batch
        else ModelEvalBackend(eval_registry=registry)
    )
    return is_batch, module, registry, backend


async def _check_status(is_batch, registry, attempt, job):
    if is_batch:
        checker = BatchInferStatusChecker(batch_registry=registry)
        result = await checker.check_status(attempt, job)
        assert await registry.get(attempt.attempt_id) is not None
        await checker._post_commit_terminal_result(attempt, job, result)
        return result
    checker = ModelEvalStatusChecker(eval_registry=registry)
    result = await checker.check_status(attempt, job)
    assert await registry.get(attempt.attempt_id) is not None
    await checker._post_commit_terminal_result(attempt, job, result)
    return result


def _assert_partial_result(ctx, store, job, is_batch):
    assert ctx is not None
    assert ctx.progress["status"] == "cancelled"
    assert ctx.progress["rows_ok"] == 1
    expected_name = "results.jsonl" if is_batch else "eval_results.jsonl"
    expected_key = f"jobs/{job.job_id}/attempt_1/{expected_name}"
    assert ctx.progress["s3_key"] == expected_key
    assert expected_key in store.objects
    return expected_key


async def _submit_cancel_and_check(job_type: JobType):
    """Run one real submit, stop before row two, then consume terminal status."""
    job = _job(job_type)
    attempt = _attempt(job)
    store = _FakeS3()
    is_batch, module, registry, backend = _adapter(job_type)
    calls = 0
    second_row_started = asyncio.Event()
    blocker = asyncio.Event()

    async def run_one_row(*_args):
        nonlocal calls
        calls += 1
        if calls == 2:
            second_row_started.set()
            await blocker.wait()
        return {"ok": True, "output": "answer", "usage": {"total_tokens": 1}}

    with (
        patch(f"{module}._resolve_ready_endpoint", return_value=_endpoint()),
        patch(f"{module}.get_s3_config", return_value=store),
        patch(f"{module}._run_one_row", new=run_one_row),
    ):
        await backend.submit_job(job, attempt)
        await asyncio.wait_for(second_row_started.wait(), timeout=1)
        assert backend.cancel_attempt(attempt.attempt_id) is True
        handle = backend._handles[attempt.attempt_id]
        await asyncio.wait_for(handle, timeout=1)
        assert calls == 2
        ctx = await registry.get(attempt.attempt_id)
        expected_key = _assert_partial_result(ctx, store, job, is_batch)

        result = await _check_status(is_batch, registry, attempt, job)
        assert await registry.get(attempt.attempt_id) is None

    return result, ctx, store, expected_key


def test_cancelled_eval_uploads_partial_rows_before_cleanup() -> None:
    result, _ctx, store, key = asyncio.run(_submit_cancel_and_check(JobType.MODEL_EVAL))

    rows = [json.loads(line) for line in store.objects[key].splitlines()]
    assert len(rows) == 1
    assert rows[0]["prompt"] == "first"
    assert rows[0]["output"] == "answer"
    assert result.status == "cancelled"
    assert result.metrics["s3_key"] == key


def test_eval_result_size_survives_completion_and_cancellation() -> None:
    async def complete_eval():
        job = _job(JobType.MODEL_EVAL)
        attempt = _attempt(job)
        store = _FakeS3()
        _is_batch, module, registry, backend = _adapter(JobType.MODEL_EVAL)

        async def run_one_row(*_args):
            return {"ok": True, "output": "answer", "usage": {"total_tokens": 1}}

        with (
            patch(f"{module}._resolve_ready_endpoint", return_value=_endpoint()),
            patch(f"{module}.get_s3_config", return_value=store),
            patch(f"{module}._run_one_row", new=run_one_row),
        ):
            await backend.submit_job(job, attempt)
            await asyncio.wait_for(backend._handles[attempt.attempt_id], timeout=1)
            ctx = await registry.get(attempt.attempt_id)
            result = await _check_status(False, registry, attempt, job)

        return result, ctx, store

    completed, completed_ctx, completed_store = asyncio.run(complete_eval())
    completed_key = completed.metrics["s3_key"]
    completed_size = len(completed_store.objects[completed_key].encode("utf-8"))
    assert completed.status == "succeeded"
    assert completed.metrics["size_bytes"] == completed_size
    assert completed_ctx.progress["size_bytes"] == completed_size

    cancelled, cancelled_ctx, cancelled_store, cancelled_key = asyncio.run(
        _submit_cancel_and_check(JobType.MODEL_EVAL)
    )
    cancelled_size = len(cancelled_store.objects[cancelled_key].encode("utf-8"))
    assert cancelled.status == "cancelled"
    assert cancelled.metrics["size_bytes"] == cancelled_size
    assert cancelled_ctx.progress["size_bytes"] == cancelled_size


def test_cancelled_batch_and_eval_expose_result_metrics() -> None:
    for job_type in (JobType.BATCH_INFER, JobType.MODEL_EVAL):
        result, ctx, _store, key = asyncio.run(_submit_cancel_and_check(job_type))
        assert result.status == "cancelled"
        assert result.exit_reason.startswith("cancelled:")
        assert result.metrics == ctx.progress
        assert result.metrics["rows_total"] == 2
        assert result.metrics["rows_ok"] == 1
        assert result.metrics["s3_key"] == key


def _assert_terminal_status_result(result, metrics, key, terminal_state) -> None:
    expected_status = {"completed": "succeeded", "cancelled": "cancelled"}[terminal_state]
    assert result.status == expected_status
    assert result.metrics == metrics
    assert result.metrics["s3_key"] == key
    assert result.metrics["rows_total"] == 2
    assert result.metrics["rows_ok"] == 1
    if terminal_state == "cancelled":
        assert result.exit_reason == "cancelled: stop requested"


def _injected_checker_and_registry(is_batch):
    if is_batch:
        registry = BatchTaskRegistry()
        backend = BatchInferBackend(batch_registry=registry)
        checker = BatchInferStatusChecker(batch_registry=registry)
        assert backend.batch_registry is registry
        return registry, checker

    registry = ModelEvalTaskRegistry()
    backend = ModelEvalBackend(eval_registry=registry)
    checker = ModelEvalStatusChecker(eval_registry=registry)
    assert backend.eval_registry is registry
    return registry, checker


def test_status_checkers_read_the_backend_registry() -> None:
    async def exercise(job_type: JobType, terminal_state: str) -> None:
        is_batch = job_type is JobType.BATCH_INFER
        module = "umrs.jobs.batch_infer" if is_batch else "umrs.jobs.model_eval"
        getter = "get_batch_registry" if is_batch else "get_eval_registry"
        job = _job(job_type)
        attempt = _attempt(job)
        result_name = "results.jsonl" if is_batch else "eval_results.jsonl"
        key = f"jobs/{job.job_id}/{attempt.attempt_id}/{result_name}"
        metrics = {
            "status": terminal_state,
            "rows_total": 2,
            "rows_done": 2,
            "rows_ok": 1,
            "rows_failed": 1,
            "s3_key": key,
        }
        if terminal_state == "completed":
            metrics.update(size_bytes=128, content_hash="a" * 64)
        if terminal_state == "cancelled":
            metrics["cancel_reason"] = "stop requested"
        ctx = SimpleNamespace(attempt_id=attempt.attempt_id, progress={"status": "running"})

        with patch(f"{module}.{getter}", side_effect=AssertionError("global registry used")):
            registry, checker = _injected_checker_and_registry(is_batch)
            await registry.register(ctx)
            running = await checker.check_status(attempt, job)
            assert running.status == "running"
            assert await registry.get(attempt.attempt_id) is ctx

            ctx.progress = metrics
            result = await _check_status(is_batch, registry, attempt, job)
            assert await registry.get(attempt.attempt_id) is None

        _assert_terminal_status_result(result, metrics, key, terminal_state)

    for job_type in (JobType.BATCH_INFER, JobType.MODEL_EVAL):
        for terminal_state in ("completed", "cancelled"):
            asyncio.run(exercise(job_type, terminal_state))


def test_monitor_persists_cancellation_metrics() -> None:
    attempt = SimpleNamespace(attempt_id="attempt-monitor", job_id="job-monitor")
    job = SimpleNamespace(job_id="job-monitor", job_type=JobType.MODEL_EVAL)
    metrics = {
        "status": "cancelled",
        "rows_ok": 1,
        "s3_key": "jobs/job-monitor/attempt_1/eval_results.jsonl",
    }
    checker = AsyncMock()
    checker.check_status.return_value = AttemptCheckResult(
        status="cancelled", exit_reason="cancelled: stop requested", metrics=metrics
    )
    store = MagicMock()
    store.get_job.return_value = job
    events: list[str] = []
    store.update_attempt_metrics.side_effect = lambda *_args: events.append("metrics")
    store.cancel_job.side_effect = lambda *_args, **_kwargs: events.append("cancel")
    monitor = AttemptMonitor(job_store=store, status_checker=checker)

    asyncio.run(monitor._check_attempt(attempt))

    assert events == ["metrics", "cancel"]
    store.update_attempt_metrics.assert_called_once_with(attempt.attempt_id, metrics)
    store.cancel_job.assert_called_once_with(
        job.job_id, reason="stop requested", attempt_id=attempt.attempt_id
    )
    store.mark_attempt_failed.assert_not_called()
