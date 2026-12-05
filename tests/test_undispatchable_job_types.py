"""Regression tests for #216: job types without a dispatch backend must be
rejected at submission, not accepted and exploded at dispatch time."""

from __future__ import annotations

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


def test_submit_embedding_batch_fails_fast() -> None:
    service = object.__new__(JobService)  # guard runs before any state touch
    with pytest.raises(NotImplementedError, match="not implemented"):
        service.submit_embedding_batch("p", "u", "/in", "/out")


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
    with pytest.raises(HTTPException) as excinfo:
        _enforce_dispatchable_job_type(JobType.COMPANION_WORKER)
    assert excinfo.value.status_code == 400
