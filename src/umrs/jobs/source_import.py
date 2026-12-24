"""Durable ``SOURCE_IMPORT`` job: one file from an external data source
(ADR-131 D-4, wave S-5).

``POST /umrs/sources/{id}/import`` makes a fan-out parent with one child per
file, so one failed file retries alone. This lane hands a child's attempt to
the transfer worker (``umrs.transfer``) and collects its result. The server
process never contacts the source and cannot open its credential.

Spec of a child: ``source_id``, ``path`` (on the source), ``bucket``, ``key``
and an optional ``batch_id``. Only that route makes such a job: the generic
submit paths refuse the type (``job_tracking_handler.spec_resource_refusal``).

A worker that does not know an attempt lost it to a restart: the attempt
fails and is retried. A worker that does not answer says nothing about the
attempt, which stays as it is until the worker answers again.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from umrs.sources.worker_client import (
    TransferWorkerClient,
    WorkerRefused,
    WorkerUnavailable,
    configured_client,
)

from .models import Job, JobAttempt, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker
from .scheduler import OrchestratorBackend

logger = logging.getLogger(__name__)

BACKEND_NAME = "source_import"
SPEC_FIELDS = ("source_id", "path", "bucket", "key")


def validate_spec(spec: dict[str, Any]) -> None:
    """ValueError unless *spec* names a source, a path and a destination."""
    for name in SPEC_FIELDS:
        value = spec.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"source_import spec.{name} is required")


def _client() -> TransferWorkerClient:
    client = configured_client()
    if client is None:
        raise WorkerUnavailable("this server has no transfer worker")
    return client


class SourceImportBackend(OrchestratorBackend):
    """Hands the attempt to the transfer worker, which runs it."""

    @property
    def backend_name(self) -> str:
        return BACKEND_NAME

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        validate_spec(job.spec or {})
        await asyncio.to_thread(_client().start, job.job_id, attempt.attempt_id)
        return f"{BACKEND_NAME}|attempt={attempt.attempt_id}"


def _result(answer: dict[str, Any]) -> AttemptCheckResult:
    state = answer.get("state")
    if state == "succeeded":
        return AttemptCheckResult.succeeded(metrics=dict(answer.get("metrics") or {}))
    if state == "failed":
        return AttemptCheckResult.failed(f"source_import: {answer.get('reason')}")
    return AttemptCheckResult.running(str(answer.get("detail") or "importing"))


class SourceImportStatusChecker(BackendStatusChecker):
    """Asks the worker how an attempt stands."""

    @property
    def job_type(self) -> JobType:
        return JobType.SOURCE_IMPORT

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        try:
            answer = await asyncio.to_thread(_client().attempt, attempt.attempt_id)
        except (WorkerUnavailable, WorkerRefused) as exc:
            logger.warning("transfer worker: attempt %s: %s", attempt.attempt_id, exc)
            return AttemptCheckResult.unknown()
        if answer is None:
            return AttemptCheckResult.failed(
                "source_import: the transfer worker lost this attempt "
                "(it restarted): retried"
            )
        return _result(answer)


__all__ = [
    "BACKEND_NAME",
    "SourceImportBackend",
    "SourceImportStatusChecker",
    "validate_spec",
]
