"""WP-09 EXEC-2 pins: ModelEvalBackend contract (fail-without-change)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from umrs.jobs.model_eval import (
    ModelEvalBackend,
    ModelEvalStatusChecker,
    ModelEvalTaskRegistry,
    _build_context,
    _build_summary,
    _load_bench_file,
    _score,
    get_eval_registry,
)
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType, RestartPolicy
from umrs.jobs.monitor import AttemptMonitor, CompositeStatusChecker


def _job(spec: dict, job_id: str = "job-e1") -> Job:
    return Job(
        job_id=job_id,
        job_type=JobType.MODEL_EVAL,
        project_id="proj-9",
        user_id="u-9",
        spec=spec,
        idempotency_key="",
        status=JobStatus.QUEUED,
        restart_policy=RestartPolicy.ON_CRASH,
        desired_max_attempts=1,
    )


def _attempt() -> JobAttempt:
    return JobAttempt(
        attempt_id="att-e1",
        job_id="job-e1",
        attempt_no=1,
        backend="model_eval",
        status=AttemptStatus.RUNNING,
    )


def _endpoint(model: str = "qwen3-8b", host: str = "compute-1", port: int = 11434):
    ep = MagicMock()
    ep.model = model
    ep.host = host
    ep.port = port
    ep.variant = None
    ep.metadata = {"served_model_name": model, "tier": "user", "owner_type": "user"}
    return ep


class TestScore:
    def test_exact_trim(self):
        assert _score("exact_trim", " tell ", "tell") == 1.0
        assert _score("exact_trim", " tell ", "tell me more") == 0.0

    def test_contains(self):
        assert _score("contains", "qwen", "the qwen3 model") == 1.0
        assert _score("contains", "qwen2", "the qwen3 model") == 0.0

    def test_regex(self):
        assert _score("regex", "t.*l", "tell") == 1.0
        assert _score("regex", "^q", "tell") == 0.0
        assert _score("regex", "(", "anything") == 0.0  # invalid pattern never scores


def test_regex_metric_requires_full_match():
    assert _score("regex", "tell", "tell me more") == 0.0
    assert _score("regex", r"tell me more", "tell me more") == 1.0


def test_exact_trim_ignores_case():
    assert _score("exact_trim", " Straße ", "STRASSE") == 1.0
    assert _score("exact_trim", " tell ", "TELL") == 1.0
    assert _score("exact_trim", " tell ", "tell me more") == 0.0


@pytest.mark.parametrize(
    ("expected", "output", "expected_score"),
    [
        # Repeated tokens are matched as a multiset, not as a set.
        ("red red blue", "red blue blue", 2 / 3),
        ("red red red", "red", 0.5),
        # Case folding and all whitespace runs are normalized deterministically.
        ("  RED\tblue\n", "red  BLUE", 1.0),
        ("Straße", "STRASSE", 1.0),
        ("", "", 1.0),
        (" \t\n", "", 1.0),
        ("", "output", 0.0),
        ("expected", " \t\n", 0.0),
        ("one two", "three four", 0.0),
        ("one two three", "two four", 0.4),
    ],
)
def test_token_f1_scores_multiset_token_overlap(expected, output, expected_score):
    assert _score("token_f1", expected, output) == pytest.approx(expected_score)

    # The same 0.5 threshold is used for fractional and existing scores.
    summary = _build_summary(
        [
            {"ok": True, "metric": "token_f1", "score": 0.5},
            {"ok": True, "metric": "token_f1", "score": 0.49},
            {"ok": True, "metric": "exact_trim", "score": 1.0},
            {"ok": False, "metric": "token_f1", "score": None},
        ],
        total=4,
    )
    assert summary["pass_count"] == 2
    assert summary["fail_count"] == 1
    assert summary["mean_scores"] == {
        "token_f1": pytest.approx((0.5 + 0.49) / 2),
        "exact_trim": 1.0,
    }


class TestBuildContext:
    def test_requires_target_model(self):
        with pytest.raises(ValueError, match="requires spec.target_model"):
            _build_context(_job({"bench": []}), _attempt())

    def test_bench_xor_file(self):
        with pytest.raises(ValueError, match="XOR"):
            _build_context(
                _job(
                    {
                        "target_model": "m",
                        "bench": [{"prompt": "a", "expected": "b"}],
                        "bench_file": "s3://b/k.jsonl",
                    }
                ),
                _attempt(),
            )

    def test_inline_bench_row_shape_gate(self):
        with pytest.raises(ValueError, match="prompt"):
            _build_context(
                _job({"target_model": "m", "bench": [{"prompt": "", "expected": "x"}]}),
                _attempt(),
            )

    def test_default_metric_normalized(self):
        registry = MagicMock()
        registry.list_all.return_value = [_endpoint()]
        with patch("umrs.jobs.model_eval.get_registry", return_value=registry):
            ctx = _build_context(
                _job(
                    {
                        "target_model": "qwen3-8b",
                        "bench": [{"prompt": "a", "expected": "b"}],
                        "metric_default": "contains",
                    }
                ),
                _attempt(),
            )
        assert ctx.metric_default == "contains"
        assert ctx.endpoint_host == "compute-1"

    def test_bad_default_metric_fails_gate(self):
        registry = MagicMock()
        registry.list_all.return_value = [_endpoint()]
        with (
            patch("umrs.jobs.model_eval.get_registry", return_value=registry),
            pytest.raises(ValueError, match="unknown metric"),
        ):
            _build_context(
                _job(
                    {
                        "target_model": "m",
                        "bench": [{"prompt": "a", "expected": "b"}],
                        "metric_default": "fuzzy_addr",
                    }
                ),
                _attempt(),
            )

    def test_no_endpoint_fails_honestly(self):
        registry = MagicMock()
        registry.list_all.return_value = []
        with (
            patch("umrs.jobs.model_eval.get_registry", return_value=registry),
            pytest.raises(ValueError, match="no READY/DEGRADED endpoint"),
        ):
            _build_context(
                _job({"target_model": "m", "bench": [{"prompt": "a", "expected": "b"}]}),
                _attempt(),
            )


def test_rejects_unknown_inline_metric_before_model_calls():
    run_one_row = AsyncMock(return_value={"ok": True, "output": "anything", "usage": {}})
    upload = AsyncMock(return_value="jobs/job-e1/attempt_1/eval_results.jsonl")
    spec = {
        "target_model": "m",
        "bench": [{"prompt": "question", "expected": "answer", "metric": "fuzzy_addr"}],
    }

    with (
        patch("umrs.jobs.model_eval.get_registry") as discover,
        patch("umrs.jobs.model_eval._run_one_row", new=run_one_row),
        patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
        pytest.raises(ValueError, match="unknown metric 'fuzzy_addr'"),
    ):
        _build_context(_job(spec), _attempt())

    discover.assert_not_called()
    run_one_row.assert_not_called()
    run_one_row.assert_not_awaited()
    upload.assert_not_called()
    upload.assert_not_awaited()


def test_supported_inline_metrics_build_context_with_default_fallback():
    registry = MagicMock()
    registry.list_all.return_value = [_endpoint(model="m")]
    bench = [
        {"prompt": "exact", "expected": "answer", "metric": "exact_trim"},
        {"prompt": "contains", "expected": "answer", "metric": "contains"},
        {"prompt": "regex", "expected": "a.*r", "metric": "regex"},
        {"prompt": "tokens", "expected": "answer", "metric": "token_f1"},
        {"prompt": "fallback", "expected": "answer"},
    ]

    with patch("umrs.jobs.model_eval.get_registry", return_value=registry):
        ctx = _build_context(
            _job({"target_model": "m", "bench": bench, "metric_default": "contains"}),
            _attempt(),
        )

    assert ctx.metric_default == "contains"
    assert [row["metric"] for row in ctx.bench] == [
        "exact_trim",
        "contains",
        "regex",
        "token_f1",
        "",
    ]


@pytest.mark.parametrize("lane", ["default", "inline", "file"])
def test_rejects_invalid_regex_metric_before_model_calls(lane):
    row = {"prompt": "question", "expected": "("}
    run_one_row = AsyncMock(return_value={"ok": True, "output": "anything", "usage": {}})
    upload = AsyncMock(return_value="jobs/job-e1/attempt_1/eval_results.jsonl")

    if lane == "file":
        row["metric"] = "regex"
        ctx = _ctx(bench_file="s3://eval-bench/suite.jsonl")
        config = MagicMock(bucket="test-results")
        client = config.get_client.return_value
        body = MagicMock()
        body.read.return_value = (json.dumps(row) + "\n").encode("utf-8")
        client.get_object.return_value = {"Body": body}
        with (
            patch("umrs.jobs.model_eval.get_s3_config", return_value=config),
            patch("umrs.jobs.model_eval._run_one_row", new=run_one_row),
            patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
            pytest.raises(ValueError, match="invalid regex pattern"),
        ):
            asyncio.run(ModelEvalBackend()._drive_rows(ctx))
    else:
        if lane == "default":
            spec = {"target_model": "m", "bench": [row], "metric_default": "regex"}
        else:
            row["metric"] = "regex"
            spec = {"target_model": "m", "bench": [row]}
        registry = MagicMock()
        registry.list_all.return_value = [_endpoint(model="m")]
        with (
            patch("umrs.jobs.model_eval.get_registry", return_value=registry),
            patch("umrs.jobs.model_eval._run_one_row", new=run_one_row),
            patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
            pytest.raises(ValueError, match="invalid regex pattern"),
        ):
            _build_context(_job(spec), _attempt())

    run_one_row.assert_not_awaited()
    upload.assert_not_awaited()


def _ctx(**kw) -> __import__("umrs.jobs.model_eval", fromlist=["EvalTaskContext"]).EvalTaskContext:
    from umrs.jobs.model_eval import EvalTaskContext

    params = dict(
        job_id="job-e1",
        attempt_id="att-e1",
        attempt_no=1,
        project_id="proj-9",
        target_model="qwen3-8b",
        bench=[],
        bench_file="",
        metric_default="exact_trim",
        endpoint_host="compute-1",
        endpoint_port=11434,
        endpoint_model="qwen3-8b",
        endpoint_tier="user",
    )
    params.update(kw)
    return EvalTaskContext(**params)


class TestExecuteLoop:
    def test_rows_collect_metrics_and_counts(self):
        backend = ModelEvalBackend(eval_registry=get_eval_registry())
        ctx = _ctx()
        ctx.bench = [
            {"prompt": "p1", "expected": "tell", "metric": "exact_trim"},
            {"prompt": "p2", "expected": "qwen", "metric": "contains"},
            {"prompt": "p3", "expected": "other", "metric": "exact_trim"},
        ]

        outputs = iter([" tell ", "the qwen3 model", "wrong answer"])
        driver = backend._driver_context(ctx)  # shared handle into the same socket

        async def _row(_, _ctx, prompt):  # mock driver call
            nxt = next(outputs)
            return {"ok": True, "output": nxt, "usage": {}}

        with (
            patch("umrs.jobs.model_eval._run_one_row", new=_row),
            patch(
                "umrs.jobs.model_eval._upload_eval_results",
                new=AsyncMock(return_value="jobs/job-e1/attempt_1/eval_results.jsonl"),
            ),
        ):
            asyncio.run(backend._execute(ctx))
        assert ctx.progress["status"] == "completed"
        assert ctx.progress["rows_total"] == 3
        assert ctx.progress["rows_failed"] == 0
        assert ctx.progress["pass_count"] == 2
        assert ctx.progress["fail_count"] == 1
        assert ctx.progress["s3_key"].endswith("eval_results.jsonl")

    def test_token_f1_rows_keep_fractional_scores_and_summary_means(self):
        backend = ModelEvalBackend(eval_registry=ModelEvalTaskRegistry())
        ctx = _ctx()
        ctx.bench = [
            {"prompt": "p1", "expected": "red blue", "metric": "token_f1"},
            {"prompt": "p2", "expected": "green", "metric": "exact_trim"},
        ]
        upload = AsyncMock(return_value="jobs/job-e1/attempt_1/eval_results.jsonl")

        with (
            patch(
                "umrs.jobs.model_eval._run_one_row",
                new=AsyncMock(
                    side_effect=[
                        {"ok": True, "output": "red", "usage": {}},
                        {"ok": True, "output": "GREEN", "usage": {}},
                    ]
                ),
            ),
            patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
        ):
            asyncio.run(backend._execute(ctx))

        rows = upload.await_args.args[1]
        assert rows[0]["metric"] == "token_f1"
        assert rows[0]["score"] == pytest.approx(2 / 3)
        assert ctx.progress["pass_count"] == 2
        assert ctx.progress["fail_count"] == 0
        assert ctx.progress["mean_scores"] == {
            "token_f1": pytest.approx(2 / 3),
            "exact_trim": 1.0,
        }

    def test_failed_rows_increment_counters_not_performance(self):
        backend = ModelEvalBackend(eval_registry=get_eval_registry())
        ctx = _ctx()
        ctx.bench = [{"prompt": "p1", "expected": "x"}]

        with (
            patch(
                "umrs.jobs.model_eval._run_one_row",
                new=AsyncMock(return_value={"ok": False, "error": "transport: slap", "output": ""}),
            ),
            patch(
                "umrs.jobs.model_eval._upload_eval_results",
                new=AsyncMock(return_value="jobs/job-e1/attempt_1/eval_results.jsonl"),
            ),
        ):
            asyncio.run(backend._execute(ctx))
        assert ctx.progress["status"] == "completed"
        assert ctx.progress["rows_failed"] == 1
        assert ctx.progress["fail_count"] == 0  # broken rows never award nor deduct points

    def test_cancel_marks_cancelled_mid_loop(self):
        backend = ModelEvalBackend(eval_registry=get_eval_registry())
        ctx = _ctx()
        ctx.bench = [{"prompt": "p1", "expected": "x"}]
        backend._cancelled.add(ctx.attempt_id)
        asyncio.run(backend._execute(ctx))
        assert ctx.progress["status"] == "cancelled"
        assert "cancelled" in ctx.progress["cancel_reason"]


def test_cancelled_eval_releases_only_its_own_cancellation_marker():
    backend = ModelEvalBackend(eval_registry=ModelEvalTaskRegistry())
    ctx = _ctx()
    ctx.bench = [
        {"prompt": "capital", "expected": "Paris"},
        {"prompt": "unused", "expected": "unused"},
    ]
    other_attempt_id = "att-still-active"
    backend._cancelled.add(other_attempt_id)

    async def cancel_after_first_row(_, _ctx, _prompt):
        backend._cancelled.add(ctx.attempt_id)
        return {"ok": True, "output": "Paris", "usage": {}}

    result_key = "jobs/job-e1/attempt_1/eval_results.jsonl"
    upload = AsyncMock(return_value=result_key)
    with (
        patch("umrs.jobs.model_eval._run_one_row", new=cancel_after_first_row),
        patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
    ):
        asyncio.run(backend._execute(ctx))

    assert ctx.attempt_id not in backend._cancelled
    assert other_attempt_id in backend._cancelled
    assert ctx.progress["status"] == "cancelled"
    assert ctx.progress["rows_done"] == 1
    assert ctx.progress["s3_key"] == result_key
    upload.assert_awaited_once()
    assert len(upload.await_args.args[1]) == 1


def test_cancel_marker_during_final_upload_is_not_overwritten():
    backend = ModelEvalBackend(eval_registry=ModelEvalTaskRegistry())
    ctx = _ctx()
    ctx.bench = [{"prompt": "capital", "expected": "Paris"}]
    other_attempt_id = "att-still-active"
    backend._cancelled.add(other_attempt_id)

    async def complete_row(_, _ctx, _prompt):
        backend._cancelled.add(ctx.attempt_id)
        return {"ok": True, "output": "Paris", "usage": {}}

    result_key = "jobs/job-e1/attempt_1/eval_results.jsonl"
    upload = AsyncMock(return_value=result_key)
    upload_partial = AsyncMock(return_value=result_key)
    with (
        patch("umrs.jobs.model_eval._run_one_row", new=complete_row),
        patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
        patch("umrs.jobs.model_eval._upload_partial_eval_results", new=upload_partial),
    ):
        assert ctx.attempt_id not in backend._handles
        asyncio.run(backend._execute(ctx))

    assert ctx.attempt_id not in backend._cancelled
    assert other_attempt_id in backend._cancelled
    partial_rows = upload_partial.await_args.args[1]
    payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in partial_rows) + "\n"
    payload_bytes = payload.encode("utf-8")
    assert ctx.progress == {
        "rows_total": 1,
        "rows_done": 1,
        "rows_ok": 1,
        "rows_failed": 0,
        "pass_count": 1,
        "fail_count": 0,
        "mean_scores": {"exact_trim": 1.0},
        "s3_key": result_key,
        "size_bytes": len(payload_bytes),
        "content_hash": hashlib.sha256(payload_bytes).hexdigest(),
        "status": "cancelled",
        "cancel_reason": f"attempt {ctx.attempt_id} cancelled",
    }
    assert upload.await_count == 1
    assert upload_partial.await_count == 1


def test_failed_eval_releases_only_its_own_cancellation_marker():
    backend = ModelEvalBackend(eval_registry=ModelEvalTaskRegistry())
    ctx = _ctx()
    ctx.bench = [{"prompt": "capital", "expected": "Paris"}]
    other_attempt_id = "att-still-active"
    backend._cancelled.add(other_attempt_id)

    async def fail_row(_, _ctx, _prompt):
        backend._cancelled.add(ctx.attempt_id)
        raise RuntimeError("eval row exploded")

    upload = AsyncMock()
    with (
        patch("umrs.jobs.model_eval._run_one_row", new=fail_row),
        patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
    ):
        asyncio.run(backend._execute(ctx))

    assert ctx.attempt_id not in backend._cancelled
    assert other_attempt_id in backend._cancelled
    assert ctx.progress["status"] == "failed"
    assert ctx.progress["error"] == "eval row exploded"
    upload.assert_not_awaited()


def test_cancel_during_failed_final_upload_keeps_eval_cancelled():
    backend = ModelEvalBackend(eval_registry=ModelEvalTaskRegistry())
    ctx = _ctx()
    ctx.bench = [{"prompt": "capital", "expected": "Paris"}]

    def cancel_and_fail_upload(*_args, **_kwargs):
        backend._cancelled.add(ctx.attempt_id)
        raise RuntimeError("S3 final upload failed")

    upload = AsyncMock(side_effect=cancel_and_fail_upload)
    with (
        patch(
            "umrs.jobs.model_eval._run_one_row",
            new=AsyncMock(return_value={"ok": True, "output": "Paris", "usage": {}}),
        ),
        patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
    ):
        asyncio.run(backend._execute(ctx))

    assert ctx.progress == {
        "rows_total": 1,
        "rows_done": 1,
        "rows_ok": 1,
        "rows_failed": 0,
        "pass_count": 1,
        "fail_count": 0,
        "mean_scores": {"exact_trim": 1.0},
        "status": "cancelled",
        "cancel_reason": f"attempt {ctx.attempt_id} cancelled",
    }
    assert upload.await_count == 2
    assert ctx.attempt_id not in backend._cancelled


def test_cancel_during_final_result_upload_keeps_eval_cancelled():
    registry = ModelEvalTaskRegistry()
    backend = ModelEvalBackend(eval_registry=registry)
    checker = ModelEvalStatusChecker(eval_registry=registry)
    ctx = _ctx()
    ctx.bench = [{"prompt": "capital", "expected": "Paris", "metric": "exact_trim"}]
    attempt = _attempt()
    job = _job({"target_model": "qwen3-8b", "bench": ctx.bench})
    result_key = "jobs/job-e1/attempt_1/eval_results.jsonl"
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
                "umrs.jobs.model_eval._run_one_row",
                new=AsyncMock(return_value={"ok": True, "output": " Paris ", "usage": {}}),
            ),
            patch("umrs.jobs.model_eval._upload_eval_results", new=upload_results),
            patch(
                "umrs.jobs.model_eval._upload_partial_eval_results",
                new=upload_partial,
            ),
        ):
            execution = asyncio.create_task(backend._execute(ctx))
            await upload_started.wait()
            backend.cancel_attempt(ctx.attempt_id)
            release_upload.set()
            await execution

        assert await registry.get(attempt.attempt_id) is ctx
        result = await checker.check_status(attempt, job)
        await checker._post_commit_terminal_result(attempt, job, result)
        return result

    result = asyncio.run(execute_cancel_and_check())

    assert (result.status, result.exit_reason) == (
        "cancelled",
        "cancelled: attempt att-e1 cancelled",
    )
    upload_partial.assert_awaited_once()
    metrics = dict(result.metrics)
    size_bytes = metrics.pop("size_bytes")
    assert {
        key: metrics[key]
        for key in (
            "rows_total",
            "rows_done",
            "rows_ok",
            "rows_failed",
            "pass_count",
            "fail_count",
            "s3_key",
        )
    } == {
        "rows_total": 1,
        "rows_done": 1,
        "rows_ok": 1,
        "rows_failed": 0,
        "pass_count": 1,
        "fail_count": 0,
        "s3_key": result_key,
    }
    assert size_bytes > 0
    assert ctx.attempt_id not in backend._cancelled
    assert asyncio.run(registry.get(attempt.attempt_id)) is None


def test_model_eval_rows_are_serial_and_ordered():
    ctx = _ctx()
    ctx.bench = [
        {"prompt": "capital", "expected": "Paris", "metric": "exact_trim"},
        {"prompt": "model", "expected": "qwen", "metric": "contains"},
        {"prompt": "greeting", "expected": "hello", "metric": "exact_trim"},
    ]
    outputs = {"capital": " Paris ", "model": "llama", "greeting": "hello"}
    active = 0
    max_active = 0
    request_order = []
    completion_order = []

    async def run_one_row(_, _ctx, prompt):
        nonlocal active, max_active
        request_order.append(prompt)
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0)
            return {"ok": True, "output": outputs[prompt], "usage": {}}
        finally:
            active -= 1
            completion_order.append(prompt)

    upload = AsyncMock(return_value="jobs/job-e1/attempt_1/eval_results.jsonl")
    with (
        patch("umrs.jobs.model_eval._run_one_row", new=run_one_row),
        patch("umrs.jobs.model_eval._upload_eval_results", new=upload),
    ):
        asyncio.run(ModelEvalBackend(eval_registry=ModelEvalTaskRegistry())._execute(ctx))

    input_prompts = ["capital", "model", "greeting"]
    assert max_active == 1
    assert active == 0
    assert request_order == input_prompts
    assert completion_order == input_prompts
    assert upload.await_args.args[1] == [
        {
            "ok": True,
            "error": "",
            "prompt": "capital",
            "expected": "Paris",
            "output": " Paris ",
            "metric": "exact_trim",
            "score": 1.0,
        },
        {
            "ok": True,
            "error": "",
            "prompt": "model",
            "expected": "qwen",
            "output": "llama",
            "metric": "contains",
            "score": 0.0,
        },
        {
            "ok": True,
            "error": "",
            "prompt": "greeting",
            "expected": "hello",
            "output": "hello",
            "metric": "exact_trim",
            "score": 1.0,
        },
    ]
    assert ctx.progress["status"] == "completed"
    assert {
        key: ctx.progress[key]
        for key in (
            "rows_total",
            "rows_done",
            "rows_ok",
            "rows_failed",
            "pass_count",
            "fail_count",
        )
    } == {
        "rows_total": 3,
        "rows_done": 3,
        "rows_ok": 3,
        "rows_failed": 0,
        "pass_count": 2,
        "fail_count": 1,
    }


def test_failed_eval_uploads_rows_completed_before_error():
    ctx = _ctx()
    ctx.bench = [
        {"prompt": "capital", "expected": "Paris"},
        {"prompt": "second", "expected": "unused"},
    ]
    config = MagicMock()
    config.bucket = "test-results"
    client = config.get_client.return_value

    with (
        patch("umrs.jobs.model_eval.get_s3_config", return_value=config),
        patch(
            "umrs.jobs.model_eval._run_one_row",
            new=AsyncMock(
                side_effect=[
                    {"ok": True, "output": "Paris", "usage": {}},
                    RuntimeError("second eval row exploded"),
                ]
            ),
        ),
    ):
        asyncio.run(ModelEvalBackend()._execute(ctx))

    assert ctx.progress["status"] == "failed"
    assert ctx.progress["error"] == "second eval row exploded"
    assert ctx.progress["rows_done"] == 1
    expected_key = "jobs/job-e1/attempt_1/eval_results.jsonl"
    assert ctx.progress["s3_key"] == expected_key
    client.put_object.assert_called_once()
    upload = client.put_object.call_args.kwargs
    assert upload["Key"] == expected_key
    assert upload["Body"].count(b"\n") == 1
    expected_row = {
        "ok": True,
        "error": "",
        "prompt": "capital",
        "expected": "Paris",
        "output": "Paris",
        "metric": "exact_trim",
        "score": 1.0,
    }
    expected_payload = (json.dumps(expected_row, ensure_ascii=False) + "\n").encode("utf-8")
    assert upload["Body"] == expected_payload
    assert (ctx.progress["size_bytes"], ctx.progress["content_hash"]) == (
        len(upload["Body"]),
        hashlib.sha256(expected_payload).hexdigest(),
    )


def test_project_binding_controls_bench_and_result_stores():
    from umrs.jobs.model_eval import _load_bench_inline, _upload_eval_results

    ctx = _ctx(bench_file="s3://eval-bench/suite.jsonl")
    default_config = MagicMock(bucket="default-results")
    default_client = default_config.get_client.return_value
    bound_config = MagicMock(bucket="bound-results")
    bound_client = bound_config.get_client.return_value
    body = MagicMock()
    body.read.return_value = b'{"prompt":"capital","expected":"Paris"}\n'
    bound_client.get_object.return_value = {"Body": body}

    with (
        patch("umrs.jobs.model_eval.get_s3_config", return_value=default_config),
        patch(
            "umrs.jobs.model_eval.resolve_bucket_store", return_value=bound_config
        ) as resolve,
    ):
        rows = _load_bench_inline(ctx)
        key = asyncio.run(_upload_eval_results(ctx, rows))

    assert rows == [{"prompt": "capital", "expected": "Paris", "metric": ""}]
    assert resolve.call_args_list == [
        (("eval-bench", "proj-9"), {"default": default_config}),
        (("default-results", "proj-9"), {"default": default_config}),
    ]
    bound_client.get_object.assert_called_once_with(
        Bucket="eval-bench", Key="suite.jsonl"
    )
    bound_client.put_object.assert_called_once()
    upload = bound_client.put_object.call_args.kwargs
    assert upload["Bucket"] == "bound-results"
    assert upload["Key"] == "jobs/job-e1/attempt_1/eval_results.jsonl"
    assert key == upload["Key"]
    default_client.get_object.assert_not_called()
    default_client.put_object.assert_not_called()


def test_unbound_project_uses_default_eval_stores():
    from umrs.jobs.model_eval import _load_bench_inline, _upload_eval_results

    ctx = _ctx(bench_file="s3://eval-bench/suite.jsonl")
    default_config = MagicMock(bucket="default-results")
    default_client = default_config.get_client.return_value
    body = MagicMock()
    body.read.return_value = b'{"prompt":"capital","expected":"Paris"}\n'
    default_client.get_object.return_value = {"Body": body}

    with (
        patch("umrs.jobs.model_eval.get_s3_config", return_value=default_config),
        patch(
            "umrs.jobs.model_eval.resolve_bucket_store", return_value=default_config
        ) as resolve,
    ):
        rows = _load_bench_inline(ctx)
        key = asyncio.run(_upload_eval_results(ctx, rows))

    assert resolve.call_args_list == [
        (("eval-bench", "proj-9"), {"default": default_config}),
        (("default-results", "proj-9"), {"default": default_config}),
    ]
    default_client.get_object.assert_called_once_with(
        Bucket="eval-bench", Key="suite.jsonl"
    )
    default_client.put_object.assert_called_once()
    upload = default_client.put_object.call_args.kwargs
    assert upload["Bucket"] == "default-results"
    assert upload["Key"] == key == "jobs/job-e1/attempt_1/eval_results.jsonl"


def test_eval_storage_resolver_error_does_not_write_default_store():
    from umrs.jobs.model_eval import _upload_eval_results
    from umrs.shared.storage.project_storage import ProjectStorageUnavailable

    ctx = _ctx()
    default_config = MagicMock(bucket="default-results")
    default_client = default_config.get_client.return_value

    with (
        patch("umrs.jobs.model_eval.get_s3_config", return_value=default_config),
        patch(
            "umrs.jobs.model_eval.resolve_bucket_store",
            side_effect=ProjectStorageUnavailable("registry unreadable"),
        ),
        pytest.raises(ProjectStorageUnavailable, match="registry unreadable"),
    ):
        asyncio.run(_upload_eval_results(ctx, [{"ok": True}]))

    default_client.get_object.assert_not_called()
    default_client.put_object.assert_not_called()


def test_eval_results_record_sha256():
    ctx = _ctx()
    ctx.bench = [
        {"prompt": "capital", "expected": "Paris"},
        {"prompt": "greeting", "expected": "こんにちは"},
    ]
    client = MagicMock()
    config = MagicMock(bucket="eval-results")
    config.get_client.return_value = client

    with (
        patch("umrs.jobs.model_eval.get_s3_config", return_value=config),
        patch(
            "umrs.jobs.model_eval._run_one_row",
            new=AsyncMock(
                side_effect=[
                    {"ok": True, "output": " Paris ", "usage": {}},
                    {"ok": True, "output": "こんにちは", "usage": {}},
                ]
            ),
        ),
    ):
        asyncio.run(ModelEvalBackend(eval_registry=ModelEvalTaskRegistry())._execute(ctx))

    expected_rows = [
        {
            "ok": True,
            "error": "",
            "prompt": "capital",
            "expected": "Paris",
            "output": " Paris ",
            "metric": "exact_trim",
            "score": 1.0,
        },
        {
            "ok": True,
            "error": "",
            "prompt": "greeting",
            "expected": "こんにちは",
            "output": "こんにちは",
            "metric": "exact_trim",
            "score": 1.0,
        },
    ]
    expected_payload = (
        "\n".join(json.dumps(row, ensure_ascii=False) for row in expected_rows) + "\n"
    ).encode("utf-8")
    upload = client.put_object.call_args.kwargs
    assert ctx.progress["status"] == "completed"
    assert upload["Body"] == expected_payload
    assert ctx.progress["size_bytes"] == len(expected_payload)
    assert ctx.progress["content_hash"] == hashlib.sha256(expected_payload).hexdigest()


def test_eval_results_preserve_token_usage():
    ctx = _ctx()
    ctx.bench = [{"prompt": "capital", "expected": "Paris"}]
    client = MagicMock()
    config = MagicMock(bucket="eval-results")
    config.get_client.return_value = client
    usage = {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}

    with (
        patch("umrs.jobs.model_eval.get_s3_config", return_value=config),
        patch(
            "umrs.jobs.model_eval._run_one_row",
            new=AsyncMock(return_value={"ok": True, "output": " Paris ", "usage": usage}),
        ),
    ):
        asyncio.run(ModelEvalBackend(eval_registry=ModelEvalTaskRegistry())._execute(ctx))

    result_body = client.put_object.call_args.kwargs["Body"].decode("utf-8")
    assert [json.loads(line) for line in result_body.splitlines()] == [
        {
            "ok": True,
            "error": "",
            "prompt": "capital",
            "expected": "Paris",
            "output": " Paris ",
            "metric": "exact_trim",
            "score": 1.0,
            "usage": usage,
        }
    ]


def test_bench_file_preserves_expected_rows():
    ctx = _ctx(bench_file="s3://eval-bench/suite.jsonl")
    config = MagicMock(bucket="test-results")
    client = config.get_client.return_value
    body = MagicMock()
    body.read.return_value = (
        b'{"prompt":"Capital of France?","expected":"Paris","metric":"exact_trim"}\n'
    )
    client.get_object.return_value = {"Body": body}
    run_one_row = AsyncMock(return_value={"ok": True, "output": " Paris ", "usage": {}})

    with (
        patch("umrs.jobs.model_eval.get_s3_config", return_value=config),
        patch("umrs.jobs.model_eval._run_one_row", new=run_one_row),
    ):
        asyncio.run(ModelEvalBackend()._execute(ctx))

    client.get_object.assert_called_once_with(Bucket="eval-bench", Key="suite.jsonl")
    run_one_row.assert_awaited_once()
    assert run_one_row.await_args.args[2] == "Capital of France?"
    assert ctx.progress["status"] == "completed"
    assert ctx.progress["pass_count"] == 1
    assert ctx.progress["fail_count"] == 0
    result_body = client.put_object.call_args.kwargs["Body"].decode("utf-8")
    assert [json.loads(line) for line in result_body.splitlines()] == [
        {
            "ok": True,
            "error": "",
            "prompt": "Capital of France?",
            "expected": "Paris",
            "output": " Paris ",
            "metric": "exact_trim",
            "score": 1.0,
        }
    ]


def test_file_backed_bench_rows_obey_inline_cap():
    def load(text: str) -> list[dict[str, str]]:
        body = MagicMock()
        body.read.return_value = text.encode("utf-8")
        client = MagicMock()
        client.get_object.return_value = {"Body": body}
        return _load_bench_file("s3://eval-bench/suite.jsonl", client)

    rows = [{"prompt": f"prompt-{index}", "expected": f"answer-{index}"} for index in range(500)]
    text = "\n\n" + "\n\n".join(json.dumps(row) for row in rows) + "\n"
    assert load(text) == [{**row, "metric": ""} for row in rows]

    rows.append({"prompt": "one row too many", "expected": "rejected"})
    with pytest.raises(ValueError, match="bench_file capped at 500 file rows"):
        load("\n".join(json.dumps(row) for row in rows))


def test_file_backed_bench_rows_accept_token_f1():
    body = MagicMock()
    body.read.return_value = b'{"prompt":"p","expected":"a b","metric":"token_f1"}\n'
    client = MagicMock()
    client.get_object.return_value = {"Body": body}

    rows = _load_bench_file("s3://eval-bench/suite.jsonl", client)

    assert rows == [{"prompt": "p", "expected": "a b", "metric": "token_f1"}]


def test_bench_file_read_is_bounded():
    max_bytes = 1024 * 1024

    class UndecodableBytes(bytes):
        def decode(self, *_args, **_kwargs):
            raise AssertionError("oversized bench file must not be decoded")

    class FakeS3Body:
        def __init__(self):
            self.read_size = None

        def read(self, size=-1):
            self.read_size = size
            return UndecodableBytes(b"x" * (max_bytes + 1))

    body = FakeS3Body()
    client = MagicMock()
    client.get_object.return_value = {"Body": body}

    with (
        patch("umrs.jobs.model_eval.json.loads") as parse_json,
        pytest.raises(ValueError, match="bench_file exceeds 1048576-byte limit"),
    ):
        _load_bench_file("s3://eval-bench/suite.jsonl", client)

    assert body.read_size == max_bytes + 1
    parse_json.assert_not_called()


def test_malformed_bench_file_row_fails_explicitly():
    ctx = _ctx(bench_file="s3://eval-bench/suite.jsonl")
    config = MagicMock(bucket="test-results")
    client = config.get_client.return_value
    body = MagicMock()
    body.read.return_value = b'{"prompt":"missing expected"}\n'
    client.get_object.return_value = {"Body": body}
    run_one_row = AsyncMock()

    with (
        patch("umrs.jobs.model_eval.get_s3_config", return_value=config),
        patch("umrs.jobs.model_eval._run_one_row", new=run_one_row),
    ):
        asyncio.run(ModelEvalBackend()._execute(ctx))

    assert ctx.progress["status"] == "failed"
    assert "requires non-empty `prompt` and `expected`" in ctx.progress["error"]
    run_one_row.assert_not_awaited()
    client.put_object.assert_not_called()


def test_empty_bench_file_is_rejected():
    for raw in (b"", b" \n\t\n"):
        ctx = _ctx(bench_file="s3://eval-bench/suite.jsonl")
        config = MagicMock(bucket="test-results")
        client = config.get_client.return_value
        body = MagicMock()
        body.read.return_value = raw
        client.get_object.return_value = {"Body": body}
        run_one_row = AsyncMock()

        with (
            patch("umrs.jobs.model_eval.get_s3_config", return_value=config),
            patch("umrs.jobs.model_eval._run_one_row", new=run_one_row),
            pytest.raises(ValueError, match="bench_file contains no usable rows"),
        ):
            asyncio.run(ModelEvalBackend()._drive_rows(ctx))

        run_one_row.assert_not_awaited()
        client.put_object.assert_not_called()

    body.read.return_value = b'{"prompt":"question","expected":"answer"}\n'
    assert _load_bench_file("s3://eval-bench/suite.jsonl", client) == [
        {"prompt": "question", "expected": "answer", "metric": ""}
    ]


@pytest.mark.parametrize("lane", ["inline", "file"])
@pytest.mark.parametrize("field", ["prompt", "expected"])
@pytest.mark.parametrize("value", [42, True, ["text"], {"text": "value"}, None])
def test_bench_row_rejects_non_string_prompt_and_expected(lane, field, value):
    row = {"prompt": "question", "expected": "answer", field: value}
    run_one_row = AsyncMock()
    error = "requires non-empty `prompt` and `expected` strings"

    with patch("umrs.jobs.model_eval._run_one_row", new=run_one_row):
        if lane == "inline":
            with pytest.raises(ValueError, match=error):
                _build_context(
                    _job({"target_model": "m", "bench": [row]}),
                    _attempt(),
                )
        else:
            ctx = _ctx(bench_file="s3://eval-bench/suite.jsonl")
            config = MagicMock(bucket="test-results")
            client = config.get_client.return_value
            body = MagicMock()
            body.read.return_value = (json.dumps(row) + "\n").encode("utf-8")
            client.get_object.return_value = {"Body": body}
            with patch("umrs.jobs.model_eval.get_s3_config", return_value=config):
                asyncio.run(ModelEvalBackend()._execute(ctx))
            assert ctx.progress["status"] == "failed"
            assert error in ctx.progress["error"]
            client.put_object.assert_not_called()

    run_one_row.assert_not_awaited()


def test_completed_status_requires_result_identity():
    registry = ModelEvalTaskRegistry()
    checker = ModelEvalStatusChecker(eval_registry=registry)

    async def check(progress):
        ctx = _ctx()
        ctx.progress = progress
        await registry.register(ctx)
        try:
            return await checker.check_status(_attempt(), _job({}))
        finally:
            await registry.remove(ctx.attempt_id)

    for result_key in ({}, {"s3_key": ""}, {"s3_key": 42}):
        progress = {"status": "completed", "pass_count": 8, **result_key}
        result = asyncio.run(check(progress))
        assert result.status == "failed"
        assert "non-empty string s3_key" in result.exit_reason

    progress = {
        "status": "completed",
        "pass_count": 8,
        "fail_count": 2,
        "s3_key": "jobs/job-e1/attempt_1/eval_results.jsonl",
        "size_bytes": 128,
        "content_hash": hashlib.sha256(b"eval results").hexdigest(),
    }
    result = asyncio.run(check(progress))
    assert result.status == "succeeded"
    assert result.metrics == progress


def test_completed_status_requires_result_digest():
    registry = ModelEvalTaskRegistry()
    checker = ModelEvalStatusChecker(eval_registry=registry)
    valid_identity = {
        "s3_key": "jobs/job-e1/attempt_1/eval_results.jsonl",
        "size_bytes": 128,
        "content_hash": hashlib.sha256(b"eval results").hexdigest(),
    }
    invalid_identities = [
        {"s3_key": valid_identity["s3_key"], "content_hash": valid_identity["content_hash"]},
        {"s3_key": valid_identity["s3_key"], "size_bytes": 128},
        {**valid_identity, "size_bytes": ""},
        {**valid_identity, "size_bytes": None},
        {**valid_identity, "size_bytes": "128"},
        {**valid_identity, "size_bytes": 1.5},
        {**valid_identity, "size_bytes": True},
        {**valid_identity, "size_bytes": -1},
        {**valid_identity, "content_hash": ""},
        {**valid_identity, "content_hash": None},
        {**valid_identity, "content_hash": 42},
        {**valid_identity, "content_hash": "not-a-sha256"},
        {**valid_identity, "content_hash": "a" * 63},
        {**valid_identity, "content_hash": "a" * 65},
        {**valid_identity, "content_hash": "g" * 64},
        {**valid_identity, "content_hash": "A" * 64},
    ]

    async def check(progress):
        ctx = _ctx()
        ctx.progress = progress
        await registry.register(ctx)
        try:
            result = await checker.check_status(_attempt(), _job({}))
            assert await registry.get(ctx.attempt_id) is ctx
            repeated = await checker.check_status(_attempt(), _job({}))
            assert repeated.status == result.status
            assert repeated.exit_reason == result.exit_reason
            assert await registry.get(ctx.attempt_id) is ctx
            return result
        finally:
            await registry.remove(ctx.attempt_id)

    for identity in invalid_identities:
        progress = {"status": "completed", "pass_count": 8, **identity}
        result = asyncio.run(check(progress))
        assert result.status == "failed"
        assert "completed status requires" in result.exit_reason

    progress = {"status": "completed", "pass_count": 8, **valid_identity}
    result = asyncio.run(check(progress))
    assert result.status == "succeeded"
    assert result.metrics == progress


class TestStatusChecker:
    def test_unknown_stays_running(self):
        asyncio.run(get_eval_registry().remove("att-e1"))
        checker = ModelEvalStatusChecker()
        result = asyncio.run(checker.check_status(_attempt(), _job({})))
        assert result.status == "running"

    def test_completed_passes_counts(self):
        ctx = _ctx()
        ctx.progress = {
            "status": "completed",
            "pass_count": 8,
            "fail_count": 2,
            "s3_key": "jobs/job-e1/attempt_1/eval_results.jsonl",
            "size_bytes": 128,
            "content_hash": hashlib.sha256(b"eval results").hexdigest(),
        }
        asyncio.run(get_eval_registry().register(ctx))
        try:
            result = asyncio.run(ModelEvalStatusChecker().check_status(_attempt(), _job({})))
        finally:
            asyncio.run(get_eval_registry().remove(ctx.attempt_id))
        assert result.status == "succeeded"
        assert result.metrics["pass_count"] == 8

    def test_finished_job_reports_success_with_result_key_then_is_removed(self):
        registry = ModelEvalTaskRegistry()
        backend = ModelEvalBackend(eval_registry=registry)
        ctx = _ctx()
        ctx.bench = [
            {"prompt": "p1", "expected": "right"},
            {"prompt": "p2", "expected": "right"},
        ]
        store = MagicMock()
        config = MagicMock(bucket="eval-results")
        config.get_client.return_value = store

        async def execute_and_check():
            await registry.register(ctx)
            with (
                patch("umrs.jobs.model_eval.get_s3_config", return_value=config),
                patch("umrs.jobs.model_eval.get_eval_registry", return_value=registry),
                patch(
                    "umrs.jobs.model_eval._run_one_row",
                    new=AsyncMock(
                        side_effect=[
                            {"ok": True, "output": "right"},
                            {"ok": True, "output": "wrong"},
                        ]
                    ),
                ),
            ):
                await backend._execute(ctx)
                checker = ModelEvalStatusChecker()
                attempt = _attempt()
                job = _job({})
                result = await checker.check_status(attempt, job)
                assert await registry.get(ctx.attempt_id) is ctx
                await checker._post_commit_terminal_result(attempt, job, result)
            assert await registry.get(ctx.attempt_id) is None
            return result

        result = asyncio.run(execute_and_check())

        assert result.status == "succeeded"
        assert result.metrics["pass_count"] == 1
        assert result.metrics["fail_count"] == 1
        assert result.metrics["s3_key"] == "jobs/job-e1/attempt_1/eval_results.jsonl"
        assert store.put_object.call_args.kwargs["Key"] == result.metrics["s3_key"]

    @pytest.mark.parametrize(
        ("progress", "expected_status", "expected_reason"),
        [
            (
                {"status": "failed", "error": "evaluation failed"},
                "failed",
                "evaluation failed",
            ),
            (
                {"status": "cancelled", "cancel_reason": "stop requested"},
                "cancelled",
                "cancelled: stop requested",
            ),
        ],
    )
    def test_failed_and_cancelled_jobs_keep_exit_reason_then_are_removed(
        self, progress, expected_status, expected_reason
    ):
        registry = ModelEvalTaskRegistry()
        ctx = _ctx()
        ctx.progress = progress

        async def register_and_check():
            await registry.register(ctx)
            with patch("umrs.jobs.model_eval.get_eval_registry", return_value=registry):
                checker = ModelEvalStatusChecker()
                attempt = _attempt()
                job = _job({})
                result = await checker.check_status(attempt, job)
                assert await registry.get(ctx.attempt_id) is ctx
                await checker._post_commit_terminal_result(attempt, job, result)
            assert await registry.get(ctx.attempt_id) is None
            return result

        result = asyncio.run(register_and_check())

        assert result.status == expected_status
        assert result.exit_reason == expected_reason

    def test_running_job_stays_registered(self):
        registry = ModelEvalTaskRegistry()
        ctx = _ctx()
        ctx.progress = {"status": "running"}

        async def register_and_check():
            await registry.register(ctx)
            with patch("umrs.jobs.model_eval.get_eval_registry", return_value=registry):
                result = await ModelEvalStatusChecker().check_status(_attempt(), _job({}))
            assert await registry.get(ctx.attempt_id) is ctx
            return result

        result = asyncio.run(register_and_check())

        assert result.status == "running"


def test_failed_status_preserves_progress_metrics():
    registry = ModelEvalTaskRegistry()
    ctx = _ctx()
    ctx.progress = {
        "status": "failed",
        "error": "evaluation failed after partial results",
        "rows_total": 3,
        "rows_ok": 2,
        "rows_failed": 1,
        "pass_count": 1,
        "fail_count": 1,
        "s3_key": "jobs/job-e1/attempt_1/partial-eval-results.jsonl",
    }

    async def register_and_check():
        await registry.register(ctx)
        with patch("umrs.jobs.model_eval.get_eval_registry", return_value=registry):
            checker = ModelEvalStatusChecker()
            attempt = _attempt()
            job = _job({})
            result = await checker.check_status(attempt, job)
            assert await registry.get(ctx.attempt_id) is ctx
            await checker._post_commit_terminal_result(attempt, job, result)
        assert await registry.get(ctx.attempt_id) is None
        return result

    result = asyncio.run(register_and_check())

    assert result.status == "failed"
    assert result.exit_reason == "evaluation failed after partial results"
    assert result.metrics == ctx.progress


def _terminal_eval_context(state):
    ctx = _ctx()
    ctx.progress = {
        "status": state,
        "rows_total": 2,
        "rows_ok": 2,
        "pass_count": 1,
        "fail_count": 1,
        "s3_key": (
            "jobs/job-e1/attempt_1/eval_results.jsonl"
            if state == "completed"
            else "jobs/job-e1/attempt_1/partial-eval-results.jsonl"
        ),
        "size_bytes": 128,
    }
    if state == "failed":
        ctx.progress["error"] = "evaluation failed after partial results"
    elif state == "cancelled":
        ctx.progress["cancel_reason"] = "stop requested"
    elif state == "completed":
        ctx.progress["content_hash"] = hashlib.sha256(b"eval results").hexdigest()
    return ctx


def _assert_terminal_result(result, expected_status, progress):
    assert result.status == expected_status
    assert result.metrics == progress
    if expected_status == "failed":
        assert result.exit_reason == "evaluation failed after partial results"
    elif expected_status == "cancelled":
        assert result.exit_reason == "cancelled: stop requested"


def _assert_succeeded_store_update(ctx, terminal_update):
    committed_metrics = [call.kwargs["metrics"] for call in terminal_update.call_args_list]
    assert committed_metrics == [ctx.progress, ctx.progress]


def _assert_failed_store_update(terminal_update):
    expected = "evaluation failed after partial results"
    assert terminal_update.call_args_list[1].kwargs["exit_reason"] == expected


def _assert_cancelled_store_update(attempt, ctx, store, terminal_update):
    assert terminal_update.call_args_list[1].kwargs == {
        "reason": "stop requested",
        "attempt_id": attempt.attempt_id,
    }
    assert store.update_attempt_metrics.call_count == 2
    expected_metrics = [(attempt.attempt_id, ctx.progress)] * 2
    assert [call.args for call in store.update_attempt_metrics.call_args_list] == expected_metrics


def _assert_terminal_store_update(state, attempt, ctx, store, terminal_update):
    assert terminal_update.call_count == 2
    if state == "completed":
        _assert_succeeded_store_update(ctx, terminal_update)
    elif state == "failed":
        _assert_failed_store_update(terminal_update)
    else:
        _assert_cancelled_store_update(attempt, ctx, store, terminal_update)


@pytest.mark.parametrize(
    ("state", "expected_status", "store_method"),
    [
        ("completed", "succeeded", "mark_attempt_succeeded"),
        ("failed", "failed", "mark_attempt_failed"),
        ("cancelled", "cancelled", "cancel_job"),
    ],
)
def test_terminal_context_is_consumed_only_after_monitor_commit(
    state, expected_status, store_method
):
    registry = ModelEvalTaskRegistry()
    ctx = _terminal_eval_context(state)
    attempt = _attempt()
    job = _job({})
    checker = ModelEvalStatusChecker(eval_registry=registry)
    composite = CompositeStatusChecker()
    composite.register(JobType.MODEL_EVAL, checker)
    store = MagicMock()
    store.get_job.return_value = job
    terminal_update = getattr(store, store_method)
    terminal_update.side_effect = [RuntimeError("terminal store unavailable"), None]
    remove = AsyncMock(wraps=registry.remove)
    registry.remove = remove
    monitor = AttemptMonitor(job_store=store, status_checker=composite)

    async def exercise():
        await registry.register(ctx)
        with patch.object(monitor, "_autopin_result_artifacts"):
            await monitor._check_attempt(attempt)
            assert await registry.get(ctx.attempt_id) is ctx
            remove.assert_not_awaited()

            result = await checker.check_status(attempt, job)
            _assert_terminal_result(result, expected_status, ctx.progress)

            await monitor._check_attempt(attempt)
            assert await registry.get(ctx.attempt_id) is None
            remove.assert_awaited_once_with(attempt.attempt_id)

            missing = await checker.check_status(attempt, job)
            assert missing.status == "running"
            remove.assert_awaited_once_with(attempt.attempt_id)

    asyncio.run(exercise())

    assert remove.await_count == 1
    _assert_terminal_store_update(state, attempt, ctx, store, terminal_update)
