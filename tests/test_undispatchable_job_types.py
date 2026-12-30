"""Regression tests for #216: job types without a dispatch backend must be
rejected at submission, not accepted and exploded at dispatch time."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from umrs.api.jobs import _UNDISPATCHABLE_JOB_TYPES, _enforce_dispatchable_job_type
from umrs.jobs.models import JobType
from umrs.jobs.service import JobService


def test_undispatchable_types_rejected_with_400() -> None:
    for job_type in _UNDISPATCHABLE_JOB_TYPES:
        with pytest.raises(HTTPException) as excinfo:
            _enforce_dispatchable_job_type(job_type)
        assert excinfo.value.status_code == 400
        assert "not implemented" in excinfo.value.detail.lower()


def test_implemented_types_pass_the_guard() -> None:
    for job_type in JobType:
        if job_type in _UNDISPATCHABLE_JOB_TYPES:
            continue
        if job_type == JobType.FRONTEND_SESSION:
            continue  # registered/disabled/unconstructible cases have focused tests
        _enforce_dispatchable_job_type(job_type)  # must not raise


def test_submit_embedding_batch_is_dispatchable() -> None:
    service = JobService.__new__(JobService)
    service._job_store = MagicMock()
    service._job_store.create_job.return_value = "job-embedding"

    assert service.submit_embedding_batch("p", "u", "/in", "/out") == "job-embedding"
    created = service._job_store.create_job.call_args.kwargs
    assert created["job_type"] == JobType.EMBEDDING_BATCH
    service._job_store.enqueue_job.assert_called_once_with("job-embedding")


def test_index_build_remains_dispatchable() -> None:
    assert JobType.INDEX_BUILD not in _UNDISPATCHABLE_JOB_TYPES
    _enforce_dispatchable_job_type(JobType.INDEX_BUILD)


def test_domain_benchmark_graduated() -> None:
    """D-44: the benchmark lane graduated 2026-09-23 — the executor
    (DomainBenchmarkBackend) + suite format landed, so the kind must
    pass the submit guard (never a typed-400 phenom again)."""
    assert JobType.DOMAIN_BENCHMARK.value == "domain_benchmark"
    assert JobType.DOMAIN_BENCHMARK not in _UNDISPATCHABLE_JOB_TYPES
    _enforce_dispatchable_job_type(JobType.DOMAIN_BENCHMARK)  # must not raise


def test_retired_companion_worker_is_refused_at_submission() -> None:
    """U3 S4a (D6): the worker backend is deleted and no front claims the
    reserved value, so a submission would queue forever; it is a typed 400."""
    assert JobType.COMPANION_WORKER in _UNDISPATCHABLE_JOB_TYPES
    with pytest.raises(HTTPException) as excinfo:
        _enforce_dispatchable_job_type(JobType.COMPANION_WORKER)
    assert excinfo.value.status_code == 400
