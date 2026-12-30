"""F-24: validated EMBEDDING_BATCH submission through service and REST."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from umrs.api import jobs as jobs_api
from umrs.jobs.models import JobType
from umrs.jobs.service import JobService, validate_embedding_batch_spec


def _embedding_request(spec: dict[str, Any]) -> jobs_api.JobCreateRequest:
    return jobs_api.JobCreateRequest(
        project_id="project",
        user_id="user",
        job_type="embedding_batch",
        spec=spec,
        enqueue_immediately=False,
    )


def _assert_aliases_accepted(store: MagicMock) -> None:
    alias_specs = [
        {
            "model_name": "embedder",
            "input": "/data/input.jsonl",
            "output": "/data/output.jsonl",
        },
        {
            "model_name": "embedder",
            "input": {"file": "/data/input.jsonl"},
            "output": {"path": "/data/output.jsonl"},
            "input_format": "JSONLINES",
            "output_format": "jsonl",
            "input_key": "text",
        },
        {
            "model": "embedder",
            "input_path": {"path": "/data/input.jsonl"},
            "output_path": {"file": "/data/output.jsonl"},
        },
    ]
    for spec in alias_specs:
        assert validate_embedding_batch_spec(spec) == (
            "embedder",
            "/data/input.jsonl",
            "/data/output.jsonl",
        )
        store.create_job.reset_mock()
        response = asyncio.run(jobs_api.create_job(_embedding_request(spec), store=store))
        assert response.job_id == "job-embedding"
        store.create_job.assert_called_once()


def _assert_malformed_specs_rejected(store: MagicMock, canonical_spec: dict[str, Any]) -> None:
    malformed_specs = [
        {"input_path": "/data/input.jsonl", "output_path": "/data/output.jsonl"},
        {**canonical_spec, "input_path": 42},
        {**canonical_spec, "output_path": {"path": ["not", "a", "path"]}},
        {**canonical_spec, "input_path": "/data/bad\x00input.jsonl"},
        {**canonical_spec, "output_path": "/data/bad\x00output.jsonl"},
        {**canonical_spec, "output_path": "/data/input.jsonl"},
        {**canonical_spec, "input_format": "json"},
        {**canonical_spec, "output_format": "text"},
        {**canonical_spec, "input_format": None},
        {**canonical_spec, "input_key": None},
        {**canonical_spec, "input_key": "content"},
    ]
    for spec in malformed_specs:
        store.create_job.reset_mock()
        store.enqueue_job.reset_mock()
        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(jobs_api.create_job(_embedding_request(spec), store=store))
        assert excinfo.value.status_code == 400
        assert "embedding_batch_invalid_spec" in str(excinfo.value.detail)
        store.create_job.assert_not_called()
        store.enqueue_job.assert_not_called()


def test_embedding_batch_submission_is_dispatchable(monkeypatch) -> None:
    store = MagicMock()
    store.db_pool = None
    store.create_job.return_value = "job-embedding"
    service = JobService.__new__(JobService)
    service._job_store = store

    job_id = service.submit_embedding_batch(
        "project",
        "user",
        "/data/input.jsonl",
        "/data/output.jsonl",
        embedding_model="embedder",
    )

    assert job_id == "job-embedding"
    created = store.create_job.call_args.kwargs
    assert created["job_type"] == JobType.EMBEDDING_BATCH
    assert created["spec"] == {
        "input_path": "/data/input.jsonl",
        "output_path": "/data/output.jsonl",
        "model": "embedder",
    }
    store.enqueue_job.assert_called_once_with("job-embedding")
    jobs_api._enforce_dispatchable_job_type(JobType.EMBEDDING_BATCH)

    monkeypatch.setattr(
        jobs_api,
        "_resolve_job_create_identity_primitive",
        lambda *_args: ("project", "user", False),
    )
    monkeypatch.setattr(jobs_api, "_autopin_catalog", lambda *_args: None)
    canonical_spec = {
        "input_path": "/data/input.jsonl",
        "output_path": "/data/output.jsonl",
        "model": "embedder",
    }
    store.create_job.reset_mock()
    response = asyncio.run(jobs_api.create_job(_embedding_request(canonical_spec), store=store))
    assert response.job_id == "job-embedding"
    assert store.create_job.call_args.kwargs["job_type"] == JobType.EMBEDDING_BATCH

    _assert_aliases_accepted(store)
    _assert_malformed_specs_rejected(store, canonical_spec)
