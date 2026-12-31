"""Which attempts use up a job's tries.

A job may be tried ``desired_max_attempts`` times. Attempt numbers only grow
(they name output prefixes), so the tries are counted: every attempt counts
but one marked ``metrics.not_counted``. Two things mark an attempt:

* a retry somebody asked for, which gives the job its whole budget again;
* a server restart that lost an attempt before its work began
  (:func:`never_began`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from .models import AttemptStatus, Job, JobAttempt, JobType

NOT_COUNTED = "not_counted"
RETRIED = "retried"
NEVER_BEGAN = "never_began"

#: The detail of a ``SOURCE_IMPORT`` attempt that waits for a free slot of the
#: transfer worker (``source_import._WorkerView``).
WAITING_DETAIL = "waiting for the transfer worker"
#: The detail of an ``OBJECT_VERIFY`` attempt that waits for its re-read.
VERIFY_WAITING_DETAIL = "waiting for its re-read"
#: The detail of a ``NATIVE_BUILD`` attempt whose job is the person's gate's:
#: a restart loses only the server's watch of it, and the next attempt finds
#: the same job again by ``lookup`` (``umrs.jobs.native_build``).
BUILD_WAITING_DETAIL = "the build runs at the person's gate"
_WAITING = {
    JobType.NATIVE_BUILD: BUILD_WAITING_DETAIL,
    JobType.SOURCE_IMPORT: WAITING_DETAIL,
    JobType.OBJECT_VERIFY: VERIFY_WAITING_DETAIL,
}
#: Restarts in one budget that cost a waiting attempt nothing. After these
#: each one counts, so a job that takes the server down with it still ends.
FREE_RESTARTS = 20


def _mark_of(attempt: Any) -> Any:
    return (getattr(attempt, "metrics", None) or {}).get(NOT_COUNTED)


def tries_of(attempts: Iterable[Any]) -> int:
    """How many of a job's attempts count."""
    return sum(1 for attempt in attempts if not _mark_of(attempt))


def tries_used(cur: Any, job_id: str) -> int:
    """:func:`tries_of` in the caller's transaction (a RealDictCursor)."""
    cur.execute(
        "SELECT COUNT(*) AS tries FROM job_attempts "
        "WHERE job_id = %s AND metrics->>%s IS NULL",
        (job_id, NOT_COUNTED),
    )
    return int(cur.fetchone()["tries"])


def renew_tries(cur: Any, job_ids: list[str]) -> None:
    """Give the jobs a new budget: no attempt made so far counts."""
    cur.execute(
        "UPDATE job_attempts SET metrics = COALESCE(metrics, '{}')::jsonb || %s::jsonb "
        "WHERE job_id = ANY(%s)",
        (json.dumps({NOT_COUNTED: RETRIED}), job_ids),
    )


def _waits(attempt: JobAttempt, detail: str) -> bool:
    if attempt.status in (AttemptStatus.CREATED, AttemptStatus.SUBMITTED):
        return True
    return attempt.status == AttemptStatus.RUNNING and attempt.status_detail == detail


def never_began(job: Job, attempt: JobAttempt, attempts: list[JobAttempt]) -> bool:
    """Whether a restart lost *attempt* before the transfer worker took it, or
    before its re-read began, and the job (*attempts* are all of its attempts)
    has free restarts left."""
    detail = _WAITING.get(job.job_type)
    if detail is None or not _waits(attempt, detail):
        return False
    return sum(_mark_of(a) == NEVER_BEGAN for a in attempts) < FREE_RESTARTS


__all__ = [
    "BUILD_WAITING_DETAIL",
    "FREE_RESTARTS",
    "NEVER_BEGAN",
    "NOT_COUNTED",
    "VERIFY_WAITING_DETAIL",
    "WAITING_DETAIL",
    "never_began",
    "renew_tries",
    "tries_of",
    "tries_used",
]
