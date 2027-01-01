"""WP-09 EXEC-1 pins: BatchInferBackend contract (fail-without-change)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from umrs.jobs.batch_infer import (
    BatchInferBackend,
    BatchInferStatusChecker,
    BatchTaskContext,
    BatchTaskRegistry,
    _build_context,
    _read_prompts_from_s3,
    _run_one_row,
    get_batch_registry,
)
from umrs.jobs.models import (
    AttemptStatus,
    Job,
    JobAttempt,
    JobStatus,
    JobType,
    RestartPolicy,
)


def _job(spec: dict, job_id: str = "job-b1") -> Job:
    return Job(
        job_id=job_id,
        job_type=JobType.BATCH_INFER,
        project_id="proj-9",
        user_id="u-9",
        spec=spec,
        idempotency_key="",
        status=JobStatus.QUEUED,
        restart_policy=RestartPolicy.ON_CRASH,
        desired_max_attempts=1,
    )


def _attempt(attempt_id: str = "att-b1") -> JobAttempt:
    return JobAttempt(
        attempt_id=attempt_id,
        job_id="job-b1",
        attempt_no=1,
        backend="batch_infer",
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


def _ctx(**kw) -> BatchTaskContext:
    params = dict(
        job_id="job-b1",
        attempt_id="att-b1",
        attempt_no=1,
        project_id="proj-9",
        model="qwen3-8b",
        prompts_ref="",
        prompts=["p1", "p2", "p3"],
        max_content_len=8000,
        continue_on_error=True,
        endpoint_host="compute-1",
        endpoint_port=11434,
        endpoint_model="qwen3-8b",
        endpoint_tier="user",
    )
    params.update(kw)
    return BatchTaskContext(**params)


class TestBuildContext:
    def test_requires_model(self):
        with pytest.raises(ValueError, match="requires spec.model"):
            _build_context(_job({"prompts": ["a"]}), _attempt())

    def test_prompt_xor_ref(self):
        with pytest.raises(ValueError, match="XOR"):
            _build_context(
                _job({"model": "m", "prompts": ["a"], "prompts_ref": "s3://b/k"}),
                _attempt(),
            )

    def test_inline_cap_enforced(self):
        from umrs.jobs.batch_infer import _MAX_INLINE_PROMPTS

        with pytest.raises(ValueError, match="capped"):
            _build_context(
                _job({"model": "m", "prompts": ["x"] * (_MAX_INLINE_PROMPTS + 1)}),
                _attempt(),
            )

    def test_ready_endpoint_discovery(self):
        ep = _endpoint()
        registry = MagicMock()
        registry.list_all.return_value = [ep]
        with patch("umrs.jobs.batch_infer.get_registry", return_value=registry):
            ctx = _build_context(_job({"model": "qwen3-8b", "prompts": ["a"]}), _attempt())
        assert ctx.endpoint_host == "compute-1"
        assert ctx.endpoint_port == 11434
        assert ctx.endpoint_tier == "user"

    def test_no_endpoint_fails_honestly(self):
        registry = MagicMock()
        registry.list_all.return_value = []
        with (
            patch("umrs.jobs.batch_infer.get_registry", return_value=registry),
            pytest.raises(ValueError, match="no READY/DEGRADED endpoint"),
        ):
            _build_context(_job({"model": "m", "prompts": ["a"]}), _attempt())

    def test_execution_options_require_declared_types(self):
        spec = {"model": "qwen3-8b", "prompts": ["a"]}
        invalid_max_content_len = (0, -1, True, False, 1.5, 1.0, "8000", "many", None)
        invalid_continue_on_error = (0, 1, 0.0, 1.0, "false", "true", None)

        with patch(
            "umrs.jobs.batch_infer._resolve_ready_endpoint", return_value=_endpoint()
        ) as resolve_endpoint:
            for value in invalid_max_content_len:
                with pytest.raises(ValueError, match="max_content_len"):
                    _build_context(_job({**spec, "max_content_len": value}), _attempt())
            resolve_endpoint.assert_not_called()

            for value in invalid_continue_on_error:
                with pytest.raises(ValueError, match="continue_on_error"):
                    _build_context(_job({**spec, "continue_on_error": value}), _attempt())
            resolve_endpoint.assert_not_called()

            default_ctx = _build_context(_job(spec), _attempt())
            explicit_ctx = _build_context(
                _job({**spec, "max_content_len": 120, "continue_on_error": False}),
                _attempt(),
            )

        assert default_ctx.max_content_len == 8000
        assert default_ctx.continue_on_error is True
        assert explicit_ctx.max_content_len == 120
        assert explicit_ctx.continue_on_error is False
        assert resolve_endpoint.call_count == 2


class TestExecuteLoop:
    def test_continue_on_error_completes_with_partial_failure(self):
        backend = BatchInferBackend(batch_registry=BatchTaskRegistry())
        ctx = _ctx()
        rows = [
            {"ok": True, "prompt": "p1", "output": "out1", "usage": {}},
            {"ok": False, "error": "upstream_status_500", "prompt": "p2"},
            {"ok": True, "prompt": "p3", "output": "out3", "usage": {}},
        ]
        with (
            patch("umrs.jobs.batch_infer._iter_s3_prompts", return_value=["p1", "p2", "p3"]),
            patch("umrs.jobs.batch_infer._run_one_row", new=AsyncMock(side_effect=rows)),
            patch(
                "umrs.jobs.batch_infer._upload_results",
                new=AsyncMock(return_value="jobs/job-b1/attempt_1/results.jsonl"),
            ),
        ):
            asyncio.run(backend._execute(ctx))
        assert ctx.progress["status"] == "completed"
        assert ctx.progress["rows_failed"] == 1
        assert ctx.progress["rows_ok"] == 2
        assert ctx.progress["s3_key"].endswith("results.jsonl")

    def test_fail_fast_stops_at_first_error(self):
        backend = BatchInferBackend(batch_registry=BatchTaskRegistry())
        ctx = _ctx(continue_on_error=False)
        rows = [
            {"ok": True, "prompt": "p1", "output": "out1", "usage": {}},
            {"ok": False, "error": "upstream_status_500", "prompt": "p2"},
        ]
        with (
            patch("umrs.jobs.batch_infer._iter_s3_prompts", return_value=["p1", "p2", "p3"]),
            patch("umrs.jobs.batch_infer._run_one_row", new=AsyncMock(side_effect=rows)),
            patch("umrs.jobs.batch_infer._upload_results", new=AsyncMock()),
        ):
            asyncio.run(backend._execute(ctx))
        assert ctx.progress["status"] == "failed"
        assert "upstream_status_500" in ctx.progress["error"]

    def test_cancel_marks_cancelled_mid_loop(self):
        backend = BatchInferBackend(batch_registry=BatchTaskRegistry())
        ctx = _ctx()
        backend._cancelled.add(ctx.attempt_id)
        with patch("umrs.jobs.batch_infer._iter_s3_prompts", return_value=["p1", "p2"]):
            asyncio.run(backend._execute(ctx))
        assert ctx.progress["status"] == "cancelled"
        assert "cancelled" in ctx.progress["cancel_reason"]


def test_failed_batch_uploads_rows_completed_before_error():
    ctx = _ctx()
    first_row = {"ok": True, "output": "first answer", "usage": {}}
    config = MagicMock()
    config.bucket = "test-results"
    client = config.get_client.return_value

    with (
        patch("umrs.jobs.batch_infer.get_s3_config", return_value=config),
        patch("umrs.jobs.batch_infer._iter_s3_prompts", return_value=["first", "second"]),
        patch(
            "umrs.jobs.batch_infer._run_one_row",
            new=AsyncMock(side_effect=[first_row, RuntimeError("second row exploded")]),
        ),
    ):
        asyncio.run(BatchInferBackend()._execute(ctx))

    assert ctx.progress["status"] == "failed"
    assert ctx.progress["error"] == "second row exploded"
    assert ctx.progress["rows_done"] == 1
    expected_key = "jobs/job-b1/attempt_1/results.jsonl"
    assert ctx.progress["s3_key"] == expected_key
    client.put_object.assert_called_once()
    upload = client.put_object.call_args.kwargs
    assert upload["Key"] == expected_key
    assert upload["Body"].count(b"\n") == 1
    expected_payload = (json.dumps(first_row, ensure_ascii=False) + "\n").encode("utf-8")
    assert upload["Body"] == expected_payload
    assert (ctx.progress["size_bytes"], ctx.progress["content_hash"]) == (
        len(upload["Body"]),
        hashlib.sha256(expected_payload).hexdigest(),
    )


def test_file_backed_prompt_rows_obey_inline_cap():
    def load(text: str) -> list[str]:
        body = MagicMock()
        body.read.return_value = text.encode("utf-8")
        client = MagicMock()
        client.get_object.return_value = {"Body": body}
        return _read_prompts_from_s3("s3://prompt-bucket/prompts.jsonl", client)

    prompts = [f"prompt-{index}" for index in range(499)] + ["plain prompt"]
    lines = [json.dumps({"prompt": prompt}) for prompt in prompts[:-1]] + [prompts[-1]]
    assert load("\n\n" + "\n\n".join(lines) + "\n") == prompts

    with pytest.raises(ValueError, match="prompts_ref capped at 500 file rows"):
        load("\n".join([*lines, "one prompt too many"]))


def test_batch_storage_resolver_uses_project_for_prompts_and_results():
    from umrs.jobs.batch_infer import _iter_s3_prompts, _upload_results

    ctx = _ctx(prompts=[], prompts_ref="s3://prompt-bucket/prompts.jsonl")
    default_config = MagicMock(bucket="default-results")
    default_client = default_config.get_client.return_value
    input_config = MagicMock(bucket="bound-input")
    input_client = input_config.get_client.return_value
    output_config = MagicMock(bucket="bound-results")
    output_client = output_config.get_client.return_value
    body = MagicMock()
    body.read.return_value = b'{"prompt":"hello"}\n'
    input_client.get_object.return_value = {"Body": body}

    with (
        patch("umrs.jobs.batch_infer.get_s3_config", return_value=default_config),
        patch(
            "umrs.jobs.batch_infer.resolve_bucket_store",
            side_effect=[input_config, output_config],
        ) as resolve,
    ):
        prompts = _iter_s3_prompts(ctx, default_config)
        key = asyncio.run(_upload_results(ctx, [{"ok": True, "output": "answer"}]))

    assert prompts == ["hello"]
    assert resolve.call_args_list == [
        call("prompt-bucket", "proj-9", default=default_config),
        call("default-results", "proj-9", default=default_config),
    ]
    input_client.get_object.assert_called_once_with(
        Bucket="prompt-bucket", Key="prompts.jsonl"
    )
    output_client.put_object.assert_called_once()
    assert output_client.put_object.call_args.kwargs["Bucket"] == "bound-results"
    assert key == "jobs/job-b1/attempt_1/results.jsonl"
    default_client.get_object.assert_not_called()
    default_client.put_object.assert_not_called()


@pytest.mark.parametrize(
    "row",
    [{}, {"prompt": 42}],
    ids=["missing-prompt", "non-string-prompt"],
)
def test_prompt_file_rejects_object_without_prompt(row):
    body = MagicMock()
    body.read.return_value = json.dumps(row).encode("utf-8")
    client = MagicMock()
    client.get_object.return_value = {"Body": body}

    with pytest.raises(ValueError, match="object rows must contain a string prompt"):
        _read_prompts_from_s3("s3://prompt-bucket/prompts.jsonl", client)


class TestSpecValidation:
    def test_file_backed_prompt_bytes_are_bounded(self):
        max_bytes = 1024 * 1024

        class FakeS3Body:
            def __init__(self, payload):
                self.payload = payload
                self.read_size = None

            def read(self, size=-1):
                self.read_size = size
                return self.payload

        boundary_body = FakeS3Body(b"x" * max_bytes)
        client = MagicMock()
        client.get_object.return_value = {"Body": boundary_body}

        assert _read_prompts_from_s3("s3://prompt-bucket/prompts.jsonl", client) == [
            "x" * max_bytes
        ]
        assert boundary_body.read_size == max_bytes + 1

        class UndecodableBytes(bytes):
            def decode(self, *_args, **_kwargs):
                raise AssertionError("oversized prompts_ref must not be decoded")

        oversized_body = FakeS3Body(UndecodableBytes(b"x" * (max_bytes + 1)))
        client.get_object.return_value = {"Body": oversized_body}

        with (
            patch("umrs.jobs.batch_infer.json.loads") as parse_json,
            pytest.raises(ValueError, match="prompts_ref exceeds 1048576-byte limit"),
        ):
            _read_prompts_from_s3("s3://prompt-bucket/prompts.jsonl", client)

        assert oversized_body.read_size == max_bytes + 1
        parse_json.assert_not_called()


def test_batch_results_record_sha256():
    ctx = _ctx()
    ctx.prompts = ["p1", "p2"]
    rows = [
        {"ok": True, "prompt": "p1", "output": "héllo 世界", "usage": {}},
        {"ok": False, "error": "upstream_status_500", "prompt": "p2"},
    ]
    client = MagicMock()
    config = MagicMock(bucket="batch-results")
    config.get_client.return_value = client

    with (
        patch("umrs.jobs.batch_infer.get_s3_config", return_value=config),
        patch("umrs.jobs.batch_infer._run_one_row", new=AsyncMock(side_effect=rows)),
    ):
        asyncio.run(BatchInferBackend(batch_registry=BatchTaskRegistry())._execute(ctx))

    expected_payload = (
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    ).encode("utf-8")
    upload = client.put_object.call_args.kwargs
    assert ctx.progress["status"] == "completed"
    assert upload["Body"] == expected_payload
    assert ctx.progress["size_bytes"] == len(expected_payload)
    assert ctx.progress["content_hash"] == hashlib.sha256(expected_payload).hexdigest()


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {},
        {"choices": None},
        {"choices": []},
        {"choices": [None]},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": "answer"}}], "usage": []},
    ],
)
def test_malformed_success_response_is_a_row_error(body):
    response = MagicMock(status_code=200)
    response.json.return_value = body
    client = MagicMock()
    client.post = AsyncMock(return_value=response)

    row = asyncio.run(_run_one_row(client, _ctx(), "original prompt"))

    assert row["prompt"] == "original prompt"
    assert row["ok"] is False
    assert row["error"].startswith("shape_mismatch:")


@pytest.mark.parametrize(
    ("body", "diagnostic"),
    [
        ([], "response must be an object"),
        ({"choices": {}}, "choices must be a non-empty list"),
        ({"choices": [[]]}, "selected choice must be an object"),
        ({"choices": [{"message": []}]}, "message must be an object"),
        (
            {"choices": [{"message": {"content": 7}}]},
            "message content must be a string",
        ),
    ],
)
def test_invalid_success_response_shape_is_a_row_error(body, diagnostic):
    malformed_response = MagicMock(status_code=200)
    malformed_response.json.return_value = body
    valid_response = MagicMock(status_code=200)
    valid_response.json.return_value = {
        "choices": [{"message": {"content": "later answer"}}],
        "usage": {"total_tokens": 2},
    }
    client = MagicMock()
    client.post = AsyncMock(side_effect=[malformed_response, valid_response])
    client_context = MagicMock()
    client_context.__aenter__ = AsyncMock(return_value=client)
    client_context.__aexit__ = AsyncMock(return_value=None)
    upload_results = AsyncMock(return_value="jobs/job-b1/attempt_1/results.jsonl")
    ctx = _ctx(prompts=["bad", "good"], continue_on_error=True)

    with (
        patch("umrs.jobs.batch_infer.httpx.AsyncClient", return_value=client_context),
        patch("umrs.jobs.batch_infer.get_s3_config", return_value=MagicMock()),
        patch("umrs.jobs.batch_infer._iter_s3_prompts", return_value=["bad", "good"]),
        patch("umrs.jobs.batch_infer._upload_results", new=upload_results),
    ):
        asyncio.run(BatchInferBackend(batch_registry=BatchTaskRegistry())._execute(ctx))

    assert client.post.await_count == 2
    assert upload_results.await_args.args[1] == [
        {
            "ok": False,
            "prompt": "bad",
            "error": f"shape_mismatch: {diagnostic}",
        },
        {
            "ok": True,
            "prompt": "good",
            "output": "later answer",
            "usage": {"total_tokens": 2},
        },
    ]
    assert ctx.progress["status"] == "completed"
    assert ctx.progress["rows_done"] == 2
    assert ctx.progress["rows_failed"] == 1
    assert ctx.progress["rows_ok"] == 1
    assert ctx.progress["s3_key"] == "jobs/job-b1/attempt_1/results.jsonl"


def test_invalid_success_response_shape_fail_fast_uploads_partial_results():
    first_response = MagicMock(status_code=200)
    first_response.json.return_value = {
        "choices": [{"message": {"content": "first answer"}}],
        "usage": {},
    }
    malformed_response = MagicMock(status_code=200)
    malformed_response.json.return_value = {"choices": [{"message": None}]}
    later_response = MagicMock(status_code=200)
    later_response.json.return_value = {
        "choices": [{"message": {"content": "must not run"}}],
        "usage": {},
    }
    client = MagicMock()
    client.post = AsyncMock(side_effect=[first_response, malformed_response, later_response])
    client_context = MagicMock()
    client_context.__aenter__ = AsyncMock(return_value=client)
    client_context.__aexit__ = AsyncMock(return_value=None)
    upload_results = AsyncMock(return_value="jobs/job-b1/attempt_1/results.jsonl")
    ctx = _ctx(prompts=["first", "bad", "later"], continue_on_error=False)

    with (
        patch("umrs.jobs.batch_infer.httpx.AsyncClient", return_value=client_context),
        patch("umrs.jobs.batch_infer.get_s3_config", return_value=MagicMock()),
        patch(
            "umrs.jobs.batch_infer._iter_s3_prompts",
            return_value=["first", "bad", "later"],
        ),
        patch("umrs.jobs.batch_infer._upload_results", new=upload_results),
    ):
        asyncio.run(BatchInferBackend(batch_registry=BatchTaskRegistry())._execute(ctx))

    assert client.post.await_count == 2
    assert upload_results.await_args.args[1] == [
        {
            "ok": True,
            "prompt": "first",
            "output": "first answer",
            "usage": {},
        },
        {
            "ok": False,
            "prompt": "bad",
            "error": "shape_mismatch: message must be an object",
        },
    ]
    assert ctx.progress["status"] == "failed"
    assert (
        ctx.progress["error"]
        == "batch_infer stopped at row 2/3: shape_mismatch: message must be an object"
    )
    assert ctx.progress["rows_ok"] == 1
    assert ctx.progress["s3_key"] == "jobs/job-b1/attempt_1/results.jsonl"


def test_well_formed_success_response_preserves_content_and_usage():
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "choices": [{"message": {"content": "answer"}}],
        "usage": usage,
    }
    client = MagicMock()
    client.post = AsyncMock(return_value=response)

    row = asyncio.run(_run_one_row(client, _ctx(), "original prompt"))

    assert row == {
        "prompt": "original prompt",
        "ok": True,
        "output": "answer",
        "usage": usage,
    }


class TestStatusChecker:
    def test_unknown_stays_running(self):
        checker = BatchInferStatusChecker()
        result = asyncio.run(checker.check_status(_attempt(), _job({})))
        assert result.status == "running"
        asyncio.run(get_batch_registry().remove(_attempt().attempt_id))

    def test_completed_status_passes_through_metrics(self):
        ctx = _ctx()
        ctx.progress = {
            "status": "completed",
            "rows_ok": 3,
            "s3_key": "jobs/job-b1/attempt_1/results.jsonl",
            "size_bytes": 128,
            "content_hash": hashlib.sha256(b"batch results").hexdigest(),
        }
        asyncio.run(get_batch_registry().register(ctx))
        try:
            checker = BatchInferStatusChecker()
            result = asyncio.run(checker.check_status(_attempt(), _job({})))
        finally:
            asyncio.run(get_batch_registry().remove(ctx.attempt_id))
        assert result.status == "succeeded"
        assert result.metrics["rows_ok"] == 3


def test_completed_status_requires_result_identity():
    registry = BatchTaskRegistry()
    checker = BatchInferStatusChecker(batch_registry=registry)

    async def check(progress):
        ctx = _ctx()
        ctx.progress = progress
        await registry.register(ctx)
        try:
            return await checker.check_status(_attempt(), _job({}))
        finally:
            await registry.remove(ctx.attempt_id)

    for result_key in ({}, {"s3_key": ""}, {"s3_key": 42}):
        progress = {"status": "completed", "rows_ok": 3, **result_key}
        result = asyncio.run(check(progress))
        assert result.status == "failed"
        assert "non-empty string s3_key" in result.exit_reason

    progress = {
        "status": "completed",
        "rows_ok": 3,
        "s3_key": "jobs/job-b1/attempt_1/results.jsonl",
        "size_bytes": 128,
        "content_hash": hashlib.sha256(b"batch results").hexdigest(),
    }
    result = asyncio.run(check(progress))
    assert result.status == "succeeded"
    assert result.metrics == progress


def test_completed_status_requires_result_digest():
    registry = BatchTaskRegistry()
    checker = BatchInferStatusChecker(batch_registry=registry)
    valid_identity = {
        "s3_key": "jobs/job-b1/attempt_1/results.jsonl",
        "size_bytes": 128,
        "content_hash": hashlib.sha256(b"batch results").hexdigest(),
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
        progress = {"status": "completed", "rows_ok": 3, **identity}
        result = asyncio.run(check(progress))
        assert result.status == "failed"
        assert "completed status requires" in result.exit_reason

    progress = {"status": "completed", "rows_ok": 3, **valid_identity}
    result = asyncio.run(check(progress))
    assert result.status == "succeeded"
    assert result.metrics == progress


def test_failed_status_preserves_progress_metrics():
    registry = BatchTaskRegistry()
    ctx = _ctx()
    ctx.progress = {
        "status": "failed",
        "error": "inference failed after partial results",
        "rows_total": 3,
        "rows_ok": 2,
        "rows_failed": 1,
        "s3_key": "jobs/job-b1/attempt_1/partial-results.jsonl",
    }

    async def register_and_check():
        await registry.register(ctx)
        attempt = _attempt()
        job = _job({})
        checker = BatchInferStatusChecker()
        with patch("umrs.jobs.batch_infer.get_batch_registry", return_value=registry):
            result = await checker.check_status(attempt, job)
            assert await registry.get(ctx.attempt_id) is ctx
            await checker._post_commit_terminal_result(attempt, job, result)
        assert await registry.get(ctx.attempt_id) is None
        return result

    result = asyncio.run(register_and_check())

    assert result.status == "failed"
    assert result.exit_reason == "inference failed after partial results"
    assert result.metrics == ctx.progress
