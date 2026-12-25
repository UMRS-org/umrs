"""Verify the never-hashed objects of a selection on demand (ADR-115 D-7).

:mod:`umrs.server.workflow_selection` refuses a selection of ``legacy`` or
``pending`` objects. For a request that may write (a trigger, a commit),
:func:`queue_verification` turns that refusal into
``selection.input_verifying``: the caller's ``OBJECT_VERIFY`` jobs are queued,
the answer names them, and no run is planned or started. A plan and an
intent proposal never call it: they write nothing (ADR-105 D-4).

One request covers the first :data:`MAX_OBJECTS` objects, up to the bytes one
run may stage; jobs that still run count, so sending it again does not add
to them, and the rest follows as they end.
"""

from __future__ import annotations

import logging
from typing import Any

from umrs.server.workflow_selection import SelectionRefused

logger = logging.getLogger(__name__)

#: The most objects one request has verified.
MAX_OBJECTS = 100
#: When the caller may ask again.
RETRY_AFTER_SECONDS = 30
#: Job ids written out in the message; the answer's fields hold them all.
_NAMED_JOBS = 5


def _bounded(
    objects: tuple[tuple[str, str, str, int], ...],
) -> list[tuple[str, str, str]]:
    """The first objects within both bounds. One object always fits: a
    selection holding a larger one was refused ``too_large`` before."""
    from umrs.server.step_staging import DEFAULT_CAPS

    taken: list[tuple[str, str, str]] = []
    held = 0
    for bucket, key, etag, size in objects[:MAX_OBJECTS]:
        held += size
        if held > DEFAULT_CAPS.max_in_bytes:
            break
        taken.append((bucket, key, etag))
    return taken


def _verifying(
    total: int, objects: list[tuple[str, str, str]], job_ids: list[str]
) -> SelectionRefused:
    named = ", ".join(job_ids[:_NAMED_JOBS])
    more = ", ..." if len(job_ids) > _NAMED_JOBS else ""
    left = total - len(job_ids)
    rest = f" The other {left} are queued when you send it again." if left else ""
    return SelectionRefused(
        "input_verifying",
        f"{total} selected object(s) are not server-verified yet, so no run was "
        f"started. {len(job_ids)} verification job(s) are queued or running: "
        f"{named}{more}. When they have ended, send the same selection again (plan "
        f"again if you had planned it); a failed job says why.{rest}",
        verification={
            "retryable": True,
            "retry_after_seconds": RETRY_AFTER_SECONDS,
            "unverified": total,
            "not_queued": left,
            "verify_jobs": [
                {"job_id": job_id, "bucket": bucket, "key": key}
                for job_id, (bucket, key, _etag) in zip(job_ids, objects, strict=True)
            ],
        },
    )


def queue_verification(
    refused: ValueError, store: Any, *, owner: str, project: str | None
) -> ValueError:
    """The refusal to answer for *refused*: ``selection.input_verifying``
    with the queued jobs, or *refused* itself when a verification cannot
    settle it. *project* is the verified one the selection was read in: the
    job reads the same store. When nothing can be queued it stays
    ``input_unverified`` and says so."""
    if not isinstance(refused, SelectionRefused) or not refused.unverified:
        return refused
    from umrs.data_catalog.provenance import provenance_pool
    from umrs.jobs.object_verify import queue_objects

    objects = _bounded(refused.unverified)
    try:
        if store is None or provenance_pool() is None:
            raise RuntimeError("no job store or no provenance database")
        job_ids = queue_objects(store, project or "default", owner, objects)
    except Exception:  # still a refusal: nothing runs on an unverified object
        logger.warning("selection: verification not queued", exc_info=True)
        return SelectionRefused(
            refused.name, f"{refused}. This server could not queue the verification now"
        )
    return _verifying(len(refused.unverified), objects, job_ids)


__all__ = ["MAX_OBJECTS", "RETRY_AFTER_SECONDS", "queue_verification"]
