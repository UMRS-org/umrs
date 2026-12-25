"""Durable ``OBJECT_VERIFY`` job (ADR-115 D-2/D-5, slice MB-S2c).

One job re-reads one object inside UMRS, hashes it, and records the verdict
on the object's provenance row (``umrs.data_catalog.provenance``):

* ``verified``: the bytes match the version's ETag, the hash UMRS recorded
  when it stored them, and the hash the spec declares (if any);
* ``mismatch``: one of those differs (a tampered or corrupted object); the
  reason is named;
* a legacy object (no row) is attested on demand: it gets a row with the
  hash UMRS just computed.

Spec: ``{"bucket": ..., "key": ..., "sha256": <optional declared hash>}``. The
intake's completion adds ``etag`` and ``intake_upload`` (its record's id): the
job then judges that upload's object only, and its verdict names the upload.
The object is read from the store holding the bucket for the job's own
project (a bound project's store, ADR-077), the same resolver as
``DATA_INGESTION``. The submit paths admit only a bucket the caller may use
(``job_tracking_handler.spec_resource_refusal``).

A verdict is the job's result, so a ``mismatch`` is a *completed* job whose
metrics say ``sha256_state=mismatch``; the job fails only when there is no
verdict (no database, object gone, object changed while read).

The submit starts the re-read and returns (the scheduler submits one job
after another, so it must never wait on a read); the status checker
collects the verdict. A malformed spec or a missing database fails at
submit; the HTTP seam refuses a malformed spec with 400 (``api.jobs``).

Registered in ``jobs.adapters`` (a lazy lane); ``jobs.store`` is untouched.
The intake's completion and a workflow selection of never-verified objects
(:func:`queue_objects`, ADR-115 D-7) enqueue this job.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import weakref
from dataclasses import replace
from typing import Any

from .models import Job, JobAttempt, JobType, VerifyJobs, compute_idempotency_key
from .monitor import AttemptCheckResult, BackendStatusChecker
from .scheduler import OrchestratorBackend
from .tries import VERIFY_WAITING_DETAIL

logger = logging.getLogger(__name__)

BACKEND_NAME = "object_verify"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def validate_spec(spec: dict[str, Any]) -> None:
    """Raise ValueError unless *spec* names a bucket and key (and, when it
    declares one, a lowercase hex SHA-256). Shared with the submit seam."""
    for field in ("bucket", "key"):
        value = spec.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"object_verify spec.{field} is required")
    declared = spec.get("sha256", "")
    if declared and not (isinstance(declared, str) and _SHA256.match(declared)):
        raise ValueError("object_verify spec.sha256 must be 64 lowercase hex characters")


#: How often a selection queues ``OBJECT_VERIFY`` for one object version that
#: gets no verdict (the bound of the intake's completion).
VERIFY_ROUNDS = 3


class VerificationExhausted(RuntimeError):
    """Every round of these objects ended without a verdict: *failed* holds
    ``((bucket, key, etag), jobs)``."""

    def __init__(self, failed: list[tuple[tuple[str, str, str], VerifyJobs]]) -> None:
        super().__init__(f"{len(failed)} object(s) could not be verified")
        self.failed = failed


def queue_objects(
    store: Any, project_id: str, user_id: str, objects: list[tuple[str, str, str]]
) -> list[VerifyJobs]:
    """The jobs of each ``(bucket, key, etag)``, in order; ``job_id`` is the
    caller's queued or running one, else a new one. Two concurrent calls make
    one job: the key names the newest finished job of the object. Raises
    :class:`VerificationExhausted`, and queues nothing, when an object without
    an open job failed :data:`VERIFY_ROUNDS` times."""
    known = store.newest_verify_jobs(project_id, user_id, objects)
    jobs = [known.get((bucket, key), VerifyJobs()) for bucket, key, _etag in objects]
    failed = [
        (ref, past)
        for ref, past in zip(objects, jobs, strict=True)
        if not past.is_open and past.failures >= VERIFY_ROUNDS
    ]
    if failed:
        raise VerificationExhausted(failed)
    return [
        past if past.is_open else _queue_next(store, project_id, user_id, ref, past)
        for ref, past in zip(objects, jobs, strict=True)
    ]


def _queue_next(
    store: Any,
    project_id: str,
    user_id: str,
    ref: tuple[str, str, str],
    past: VerifyJobs,
) -> VerifyJobs:
    spec = dict(zip(("bucket", "key", "etag"), ref, strict=True))
    job_id = _create(store, project_id, user_id, spec, after=past.job_id)
    return replace(past, job_id=job_id, is_open=True)


def _create(
    store: Any, project_id: str, user_id: str, spec: dict[str, Any], *, after: str
) -> str:
    from .store import DuplicateJobError, InvalidTransitionError

    identity = {**spec, "after": after, "site": str(store.site_name or "")}
    try:
        job_id = store.create_job(
            project_id=project_id,
            user_id=user_id,
            job_type=JobType.OBJECT_VERIFY,
            spec=spec,
            idempotency_key=compute_idempotency_key(
                project_id, user_id, JobType.OBJECT_VERIFY, identity
            ),
        )
    except DuplicateJobError as exc:
        job_id = exc.existing_job_id
    with contextlib.suppress(InvalidTransitionError):  # queued already
        store.enqueue_job(job_id)
    return str(job_id)


def _ref(attempt_id: str) -> str:
    """The backend ref names the attempt, never the key (a key may hold
    ``|``); the verdict is collected by the status checker."""
    return f"{BACKEND_NAME}|attempt={attempt_id}"


def parse_ref(ref: str) -> dict[str, str]:
    """``{"attempt": ...}`` from a backend ref."""
    parts = ref.split("|")[1:]
    return dict(part.split("=", 1) for part in parts if "=" in part)


def _verify(job: Job) -> Any:
    from umrs.data_catalog.provenance import provenance_pool, verify_object_pooled

    from .data_ingestion import _ingest_s3_client

    spec = job.spec or {}
    bucket, key = spec["bucket"].strip(), spec["key"].strip()
    client = _ingest_s3_client((job.project_id or "").strip(), bucket)
    return verify_object_pooled(
        provenance_pool(),
        client,
        bucket,
        key,
        declared_sha256=spec.get("sha256") or "",
        expected_etag=str(spec.get("etag") or "").strip('"'),
        upload_id=str(spec.get("intake_upload") or ""),
    )


def _preflight(job: Job) -> None:
    """What fails at once, before any byte moves: a malformed spec, no
    provenance database."""
    from umrs.data_catalog.provenance import ObjectUnreadable, provenance_pool

    validate_spec(job.spec or {})
    if provenance_pool() is None:
        raise ObjectUnreadable("no provenance database: OBJECT_VERIFY needs one")


#: Re-reads in flight in this process, by attempt id. The scheduler awaits
#: every submit in turn, so a submit that awaited an 8 GiB re-read held every
#: other job of the front for that long (review of MB-S2c, 2026-11-27): the
#: submit starts the re-read and returns, the status checker collects it. A
#: restart loses the entry, and the checker fails the attempt for a retry.
_IN_FLIGHT: dict[str, asyncio.Task[Any]] = {}
#: The attempts among them whose re-read has begun; the others wait for a slot,
#: and a restart does not cost those a try (``jobs.tries``).
_READING: set[str] = set()
#: At most two re-reads per event loop wait for a worker thread (the
#: provenance semaphore bounds the reads; this bounds the waiting threads).
_LOOP_SLOTS: weakref.WeakKeyDictionary[Any, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def _slots() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    slots = _LOOP_SLOTS.get(loop)
    if slots is None:
        slots = _LOOP_SLOTS[loop] = asyncio.Semaphore(2)
    return slots


async def _verify_in_thread(job: Job, attempt_id: str) -> Any:
    async with _slots():
        _READING.add(attempt_id)
        try:
            outcome = await asyncio.to_thread(_verify, job)
        finally:
            _READING.discard(attempt_id)
    logger.info(
        "OBJECT_VERIFY %s: job=%s state=%s reason=%s",
        outcome.bucket,
        job.job_id,
        outcome.sha256_state,
        outcome.reason,
    )
    return outcome


class ObjectVerifyBackend(OrchestratorBackend):
    """Starts the re-read in a worker thread (up to 8 GiB per object) and
    returns at once: neither the scheduler nor the event loop waits on it."""

    @property
    def backend_name(self) -> str:
        return BACKEND_NAME

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        _preflight(job)
        attempt_id = str(getattr(attempt, "attempt_id", "") or job.job_id)
        _IN_FLIGHT[attempt_id] = asyncio.create_task(_verify_in_thread(job, attempt_id))
        return _ref(attempt_id)


def _verdict_of(task: asyncio.Task[Any]) -> AttemptCheckResult:
    """A verified or mismatched object both complete the job (the metrics
    carry the state); no verdict fails the attempt."""
    if task.cancelled():
        return AttemptCheckResult.failed("object_verify re-read was cancelled")
    error = task.exception()
    if error is not None:
        return AttemptCheckResult.failed(f"object_verify: no verdict: {error}")
    outcome = task.result()
    return AttemptCheckResult.succeeded(
        metrics={
            "sha256_state": outcome.sha256_state,
            "sha256": outcome.observed_sha256,
            "reason": outcome.reason,
            "source_kind": outcome.source_kind,
        }
    )


class ObjectVerifyStatusChecker(BackendStatusChecker):
    """Collects the verdict of a re-read this process started."""

    @property
    def job_type(self) -> JobType:
        return JobType.OBJECT_VERIFY

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        ref = attempt.backend_ref or ""
        if not ref.startswith(f"{BACKEND_NAME}|"):
            return AttemptCheckResult.failed("Unexpected backend reference")
        attempt_id = parse_ref(ref).get("attempt", "")
        task = _IN_FLIGHT.get(attempt_id)
        if task is None:
            return AttemptCheckResult.failed(
                "object_verify re-read is not running in this process "
                "(lost to a restart): retried"
            )
        if not task.done():
            reading = attempt_id in _READING
            return AttemptCheckResult.running(
                "re-reading the object" if reading else VERIFY_WAITING_DETAIL
            )
        _IN_FLIGHT.pop(attempt_id, None)
        return _verdict_of(task)
