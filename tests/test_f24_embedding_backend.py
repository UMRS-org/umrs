"""F-24: durable EMBEDDING_BATCH execution without optional model packages."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime
from unittest.mock import MagicMock
from urllib.parse import quote

import pytest
import umrs.jobs.adapters as adapters
from umrs.jobs.adapters import (
    EmbeddingBatchBackend,
    EmbeddingBatchStatusChecker,
    create_backend_factory,
)
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType
from umrs.jobs.scheduler import Scheduler


class FakeInference:
    def __init__(self):
        self.calls = []

    def compute_embeddings(self, texts):
        self.calls.append(list(texts))
        return [[float(len(text)), 0.25] for text in texts]


def _job(input_path, output_path):
    return Job(
        job_id="job-embedding",
        project_id="project",
        user_id="user",
        job_type=JobType.EMBEDDING_BATCH,
        spec={
            "model": "test-embedder",
            "input_path": str(input_path),
            "output_path": str(output_path),
        },
        idempotency_key="embedding-key",
        status=JobStatus.QUEUED,
    )


def _attempt(backend_ref=None):
    return JobAttempt(
        attempt_id="attempt-embedding",
        job_id="job-embedding",
        attempt_no=1,
        backend="embedding_batch",
        backend_ref=backend_ref,
        status=AttemptStatus.SUBMITTED,
        started_at=datetime.utcnow(),
    )


def _factory(inference):
    return create_backend_factory(
        orchestrator=MagicMock(),
        registry=MagicMock(),
        port_manager=MagicMock(),
        embedding_backend=inference,
    )


def test_embedding_batch_dispatches_to_backend(tmp_path):
    """The real Scheduler selects the registered backend and submits the job."""
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text(
        '{"id":"a","text":"four"}\n{"id":"b","text":"three"}\n', encoding="utf-8"
    )
    job = _job(input_path, output_path)
    attempt = _attempt()
    inference = FakeInference()
    store = MagicMock()
    store.get_job.return_value = job
    store.create_attempt.return_value = attempt.attempt_id
    store.get_attempt.return_value = attempt
    store.mark_attempt_submitted.side_effect = (
        lambda _attempt_id, backend_ref: setattr(attempt, "backend_ref", backend_ref)
    )
    scheduler = Scheduler(store, backend_factory=_factory(inference))

    asyncio.run(scheduler._schedule_job(job.job_id))

    assert inference.calls == [["four", "three"]]
    assert attempt.backend_ref.startswith("embedding_batch|")
    store.mark_attempt_submitted.assert_called_once()
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {"id": "a", "model": "test-embedder", "text": "four", "vector": [4.0, 0.25]},
        {"id": "b", "model": "test-embedder", "text": "three", "vector": [5.0, 0.25]},
    ]
    assert attempt.metrics["count"] == 2
    assert attempt.metrics["sha256"] == hashlib.sha256(output_path.read_bytes()).hexdigest()


def test_scheduler_marks_embedding_submission_failure_failed(tmp_path):
    input_path = tmp_path / "input.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    job = _job(input_path, tmp_path / "output.jsonl")
    attempt = _attempt()
    store = MagicMock()
    store.get_job.return_value = job
    store.create_attempt.return_value = attempt.attempt_id
    store.get_attempt.return_value = attempt

    class BrokenInference:
        def compute_embeddings(self, _texts):
            raise RuntimeError("inference unavailable")

    asyncio.run(Scheduler(store, backend_factory=_factory(BrokenInference()))._schedule_job(job.job_id))

    store.mark_attempt_failed.assert_called_once()
    reason = store.mark_attempt_failed.call_args.kwargs["exit_reason"]
    assert "embedding_batch_inference_failed: inference unavailable" in reason
    store.mark_attempt_submitted.assert_not_called()


def test_embedding_batch_status_reconstructs_success(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    job = _job(input_path, output_path)
    attempt = _attempt()
    attempt.backend_ref = asyncio.run(EmbeddingBatchBackend(FakeInference()).submit_job(job, attempt))

    result = asyncio.run(EmbeddingBatchStatusChecker().check_status(attempt, job))

    assert result.status == "succeeded"
    assert result.metrics["verified_after_submit"] is True
    assert result.metrics["result_path"] == str(output_path)


def test_embedding_compute_uses_bounded_inference_batches(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    texts = [f"text-{index}" for index in range(130)]
    input_path.write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in texts),
        encoding="utf-8",
    )
    inference = FakeInference()
    job = _job(input_path, output_path)
    attempt = _attempt()

    attempt.backend_ref = asyncio.run(
        EmbeddingBatchBackend(inference_backend=inference).submit_job(job, attempt)
    )

    assert inference.calls == [texts[:64], texts[64:128], texts[128:]]
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    expected_rows = [
        {
            "id": index,
            "text": text,
            "model": "test-embedder",
            "vector": [float(len(text)), 0.25],
        }
        for index, text in enumerate(texts)
    ]
    assert rows == expected_rows
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    assert attempt.metrics == {
        "output_path": str(output_path),
        "result_path": str(output_path),
        "model": "test-embedder",
        "count": 130,
        "sha256": digest,
    }
    assert attempt.backend_ref == (
        f"embedding_batch|output_path={quote(str(output_path), safe='')}"
        f"|model=test-embedder|count=130|sha256={digest}"
    )


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        ({}, "model is required"),
        ({"model": "m"}, "input path is required"),
        ({"model": "m", "input_path": "in"}, "output path is required"),
    ],
)
def test_embedding_batch_rejects_malformed_specs(spec, reason):
    job = _job("in", "out")
    job.spec = spec

    with pytest.raises(ValueError, match=reason):
        asyncio.run(EmbeddingBatchBackend(FakeInference()).submit_job(job, _attempt()))


def test_embedding_batch_unreadable_input_is_an_explicit_failure(tmp_path):
    job = _job(tmp_path / "missing.jsonl", tmp_path / "out.jsonl")

    with pytest.raises(RuntimeError, match="embedding_batch_input_read_failed"):
        asyncio.run(EmbeddingBatchBackend(FakeInference()).submit_job(job, _attempt()))


def test_embedding_batch_rejects_input_file_over_cap(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_bytes(b'{"text":"' + b"x" * (1024 * 1024) + b'"}\n')
    inference = FakeInference()

    with pytest.raises(
        ValueError,
        match="embedding_batch_invalid_spec: input JSONL exceeds 1048576-byte limit",
    ):
        asyncio.run(EmbeddingBatchBackend(inference).submit_job(_job(input_path, output_path), _attempt()))

    assert inference.calls == []
    assert not output_path.exists()


def test_embedding_batch_rejects_input_file_over_row_cap(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"row"}\n' * 501, encoding="utf-8")
    inference = FakeInference()

    with pytest.raises(
        ValueError, match="embedding_batch_invalid_spec: input JSONL capped at 500 rows"
    ):
        asyncio.run(EmbeddingBatchBackend(inference).submit_job(_job(input_path, output_path), _attempt()))

    assert inference.calls == []
    assert not output_path.exists()


def test_embedding_batch_row_cap_stops_before_oversized_tail(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_bytes(b'{"text":"row"}\n' * 501 + b"x" * (1024 * 1024))

    with pytest.raises(ValueError, match="input JSONL capped at 500 rows"):
        asyncio.run(
            EmbeddingBatchBackend(FakeInference()).submit_job(
                _job(input_path, output_path), _attempt()
            )
        )

    assert not output_path.exists()


def test_embedding_batch_preserves_unicode_line_separator_in_input_text(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    text = "before\u2028after"
    input_path.write_text(json.dumps({"text": text}, ensure_ascii=False) + "\n", encoding="utf-8")
    inference = FakeInference()
    job = _job(input_path, output_path)
    attempt = _attempt()

    attempt.backend_ref = asyncio.run(
        EmbeddingBatchBackend(inference).submit_job(job, attempt)
    )

    assert inference.calls == [[text]]
    assert json.loads(output_path.read_text(encoding="utf-8"))["text"] == text


def test_embedding_batch_inference_failure_is_explicit(tmp_path):
    input_path = tmp_path / "input.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    job = _job(input_path, tmp_path / "out.jsonl")

    class BrokenInference:
        def compute_embeddings(self, _texts):
            raise RuntimeError("inference exploded")

    with pytest.raises(RuntimeError, match="embedding_batch_inference_failed.*inference exploded"):
        asyncio.run(EmbeddingBatchBackend(BrokenInference()).submit_job(job, _attempt()))


def test_embedding_batch_rejects_per_row_embed_fallback(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"one"}\n{"text":"two"}\n', encoding="utf-8")

    class EmbedOnlyInference:
        def __init__(self):
            self.embed = MagicMock(return_value=[1.0])

    inference = EmbedOnlyInference()
    with pytest.raises(RuntimeError, match="embedding_batch_inference_failed.*no compute_embeddings"):
        asyncio.run(EmbeddingBatchBackend(inference).submit_job(_job(input_path, output_path), _attempt()))

    inference.embed.assert_not_called()
    assert not output_path.exists()


def test_embedding_batch_output_failure_is_explicit(tmp_path):
    input_path = tmp_path / "input.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    output_path = tmp_path / "directory"
    output_path.mkdir()
    job = _job(input_path, output_path)

    with pytest.raises(RuntimeError, match="embedding_batch_output_write_failed"):
        asyncio.run(EmbeddingBatchBackend(FakeInference()).submit_job(job, _attempt()))


def test_embedding_batch_rejects_generated_output_over_byte_cap(tmp_path, monkeypatch):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_payload = b'{"text":"hello"}\n'
    input_path.write_bytes(input_payload)
    original = b"pre-existing output\n"
    output_path.write_bytes(original)
    replace = MagicMock(wraps=adapters.os.replace)
    monkeypatch.setattr(adapters.os, "replace", replace)
    cap = len(input_payload)
    monkeypatch.setattr(adapters, "_EMBEDDING_BATCH_MAX_FILE_BYTES", cap)

    with pytest.raises(ValueError, match=f"embedding_batch_output_too_large:.*{cap}-byte limit"):
        asyncio.run(
            EmbeddingBatchBackend(FakeInference()).submit_job(
                _job(input_path, output_path), _attempt()
            )
        )

    replace.assert_not_called()
    assert output_path.read_bytes() == original


def test_embedding_batch_publishes_generated_output_at_byte_cap(tmp_path, monkeypatch):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    row = {"id": 0, "model": "test-embedder", "text": "hello", "vector": [5.0, 0.25]}
    payload = (
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    monkeypatch.setattr(adapters, "_EMBEDDING_BATCH_MAX_FILE_BYTES", len(payload))

    asyncio.run(
        EmbeddingBatchBackend(FakeInference()).submit_job(
            _job(input_path, output_path), _attempt()
        )
    )

    assert output_path.read_bytes() == payload


def test_embedding_batch_status_rejects_missing_and_inconsistent_results(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    job = _job(input_path, output_path)
    attempt = _attempt()
    attempt.backend_ref = asyncio.run(EmbeddingBatchBackend(FakeInference()).submit_job(job, attempt))
    checker = EmbeddingBatchStatusChecker()

    output_path.unlink()
    missing = asyncio.run(checker.check_status(attempt, job))
    assert missing.status == "failed"
    assert "embedding_batch_result_missing" in missing.exit_reason

    output_path.write_text('{"id":0,"model":"other","text":"hello","vector":[1.0]}\n')
    inconsistent = asyncio.run(checker.check_status(attempt, job))
    assert inconsistent.status == "failed"
    assert "embedding_batch_result_inconsistent" in inconsistent.exit_reason


def _result_attempt(output_path, payload, count):
    digest = hashlib.sha256(payload).hexdigest()
    return _attempt(
        f"embedding_batch|output_path={quote(str(output_path), safe='')}"
        f"|model=test-embedder|count={count}|sha256={digest}"
    )


def test_embedding_batch_rejects_result_file_over_cap(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    row = {"id": 0, "model": "test-embedder", "text": "x" * (1024 * 1024), "vector": [1.0]}
    payload = (json.dumps(row) + "\n").encode("utf-8")
    output_path.write_bytes(payload)

    result = asyncio.run(
        EmbeddingBatchStatusChecker().check_status(
            _result_attempt(output_path, payload, 1), _job(input_path, output_path)
        )
    )

    assert result.status == "failed"
    assert "embedding_batch_result_inconsistent: result JSONL exceeds 1048576-byte limit" in result.exit_reason


def test_embedding_batch_rejects_invalid_result_utf8_as_inconsistent(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    payload = b"\xff\n"
    output_path.write_bytes(payload)

    result = asyncio.run(
        EmbeddingBatchStatusChecker().check_status(
            _result_attempt(output_path, payload, 1), _job(input_path, output_path)
        )
    )

    assert result.status == "failed"
    assert "embedding_batch_result_inconsistent" in result.exit_reason
    assert "embedding_batch_result_missing" not in result.exit_reason


def test_embedding_batch_rejects_result_file_over_row_cap(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    payload = "".join(
        json.dumps({"id": index, "model": "test-embedder", "text": "row", "vector": [1.0]})
        + "\n"
        for index in range(501)
    ).encode("utf-8")
    output_path.write_bytes(payload)

    result = asyncio.run(
        EmbeddingBatchStatusChecker().check_status(
            _result_attempt(output_path, payload, 501), _job(input_path, output_path)
        )
    )

    assert result.status == "failed"
    assert "embedding_batch_result_inconsistent: result JSONL capped at 500 rows" in result.exit_reason


def test_embedding_batch_rejects_result_splitlines_row_cap(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    rows = [
        json.dumps(
            {"id": index, "model": "test-embedder", "text": "hello", "vector": [1.0]},
            separators=(",", ":"),
        )
        for index in range(501)
    ]
    payload = "\v".join(rows).encode("utf-8")
    output_path.write_bytes(payload)

    result = asyncio.run(
        EmbeddingBatchStatusChecker().check_status(
            _result_attempt(output_path, payload, 501), _job(input_path, output_path)
        )
    )

    assert result.status == "failed"
    assert "embedding_batch_result_inconsistent: result JSONL capped at 500 rows" in result.exit_reason


def test_embedding_batch_accepts_row_budget_boundary(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text("".join(f'{{"text":"row-{index}"}}\n' for index in range(500)), encoding="utf-8")
    job = _job(input_path, output_path)
    attempt = _attempt()
    attempt.backend_ref = asyncio.run(EmbeddingBatchBackend(FakeInference()).submit_job(job, attempt))

    result = asyncio.run(EmbeddingBatchStatusChecker().check_status(attempt, job))

    assert result.status == "succeeded"
    assert result.metrics["count"] == 500


def test_embedding_batch_status_rejects_model_from_another_job(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    job = _job(input_path, output_path)
    attempt = _attempt()
    attempt.backend_ref = asyncio.run(
        EmbeddingBatchBackend(inference_backend=FakeInference()).submit_job(job, attempt)
    )
    job.spec["model"] = "different-model"

    result = asyncio.run(EmbeddingBatchStatusChecker().check_status(attempt, job))

    assert result.status == "failed"
    assert "model differs from job spec" in result.exit_reason
