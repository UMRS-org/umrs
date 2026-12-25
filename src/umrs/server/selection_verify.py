"""Verify the never-hashed objects of a selection on demand (ADR-115 D-7).

:mod:`umrs.server.workflow_selection` refuses a selection of ``legacy`` or
``pending`` objects. For a request that may write (a trigger, a commit),
:func:`queue_verification` turns that refusal into
``selection.input_verifying``: the caller's ``OBJECT_VERIFY`` jobs are queued,
the answer names them, and no run is planned or started. A plan and an
intent proposal never call it: they write nothing (ADR-105 D-4). A request
refused for the graph it names (plan slice K5) queues nothing either.

One request covers the first :data:`MAX_OBJECTS` objects, up to the bytes one
run may stage; jobs that still run count, so sending it again does not add
to them, and the rest follows as they end. An object whose verification
failed ``object_verify.VERIFY_ROUNDS`` times is not queued again: the answer
is then ``selection.input_unverified``, not retryable, with the last failure.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from umrs.knowledge.run_graph import RunGraphRefused, admitted_run_graph
from umrs.server.workflow_selection import SelectionRefused

if TYPE_CHECKING:
    from umrs.jobs.models import VerifyJobs
    from umrs.jobs.object_verify import VerificationExhausted

logger = logging.getLogger(__name__)

#: The most objects one request has verified.
MAX_OBJECTS = 100
#: When the caller may ask again.
RETRY_AFTER_SECONDS = 30
#: Job ids written out in the message; the answer's fields hold them all.
_NAMED_JOBS = 5
#: How much of a failed job's reason the answer repeats.
_REASON_CHARS = 300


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


def _failure(jobs: VerifyJobs) -> dict[str, Any]:
    return {
        "job_id": jobs.failed_job_id,
        "reason": jobs.failed_reason[:_REASON_CHARS] or "no reason was recorded",
        "failures": jobs.failures,
    }


def _verify_job(ref: tuple[str, str, str], jobs: VerifyJobs) -> dict[str, Any]:
    named = {"job_id": jobs.job_id, "bucket": ref[0], "key": ref[1]}
    return {**named, "last_failure": _failure(jobs)} if jobs.failures else named


def _failed_before(queued: list[VerifyJobs]) -> str:
    failed = [_failure(jobs) for jobs in queued if jobs.failures]
    if not failed:
        return ""
    first = failed[0]
    return (
        f" {len(failed)} of these objects failed an earlier verification "
        f"(first: {first['job_id']}: {first['reason']})."
    )


def _verifying(
    total: int, objects: list[tuple[str, str, str]], queued: list[VerifyJobs]
) -> SelectionRefused:
    named = ", ".join(jobs.job_id for jobs in queued[:_NAMED_JOBS])
    more = ", ..." if len(queued) > _NAMED_JOBS else ""
    left = total - len(queued)
    rest = f" The other {left} are queued when you send it again." if left else ""
    return SelectionRefused(
        "input_verifying",
        f"{total} selected object(s) are not server-verified yet, so no run was "
        f"started. {len(queued)} verification job(s) are queued or running: "
        f"{named}{more}. When they have ended, send the same selection again (plan "
        f"again if you had planned it); a failed job says why."
        f"{_failed_before(queued)}{rest}",
        verification={
            "retryable": True,
            "retry_after_seconds": RETRY_AFTER_SECONDS,
            "unverified": total,
            "not_queued": left,
            "verify_jobs": [
                _verify_job(ref, jobs)
                for ref, jobs in zip(objects, queued, strict=True)
            ],
        },
    )


def _exhausted(total: int, exhausted: VerificationExhausted) -> SelectionRefused:
    """The final refusal: sending the selection again changes nothing."""
    failed = [
        {"bucket": bucket, "key": key, **_failure(jobs)}
        for (bucket, key, _etag), jobs in exhausted.failed
    ]
    first = failed[0]
    return SelectionRefused(
        "input_unverified",
        f"{len(failed)} selected object(s) could not be verified, so no run was "
        f"started and nothing was queued. s3://{first['bucket']}/{first['key']} "
        f"failed {first['failures']} times, last in {first['job_id']}: "
        f"{first['reason']}. Sending the selection again does not help: upload the "
        "file again, or submit an OBJECT_VERIFY job for it once the cause is gone",
        verification={
            "retryable": False,
            "unverified": total,
            "not_queued": total,
            "failed_jobs": failed,
        },
    )


def _graph_refusal(
    store: Any, graph_id: Any, owner: str, project: str | None
) -> RunGraphRefused | None:
    """Why the run may not name *graph_id*; None when it may, or names none."""
    pool = getattr(store, "db_pool", None)
    try:
        admitted_run_graph(pool, graph_id, user_id=owner, project_id=project)
    except RunGraphRefused as refused:
        return refused
    return None


def queue_verification(
    refused: ValueError,
    store: Any,
    *,
    owner: str,
    project: str | None,
    graph_id: Any = None,
) -> ValueError:
    """The refusal to answer for *refused*: ``selection.input_verifying``
    with the queued jobs, the final ``input_unverified`` when they failed too
    often, or *refused* itself when a verification cannot settle it. The
    refusal of the graph the run names (*graph_id*) comes before a job is
    queued. *project* is the verified one the selection was read in: the job
    reads the same store. When nothing can be queued it stays
    ``input_unverified`` and says so."""
    if not isinstance(refused, SelectionRefused) or not refused.unverified:
        return refused
    graph_refused = _graph_refusal(store, graph_id, owner, project)
    if graph_refused is not None:
        return graph_refused
    from umrs.data_catalog.provenance import provenance_pool
    from umrs.jobs.object_verify import VerificationExhausted, queue_objects

    objects = _bounded(refused.unverified)
    try:
        if store is None or provenance_pool() is None:
            raise RuntimeError("no job store or no provenance database")
        queued = queue_objects(store, project or "default", owner, objects)
    except VerificationExhausted as exhausted:
        return _exhausted(len(refused.unverified), exhausted)
    except Exception:  # still a refusal: nothing runs on an unverified object
        logger.warning("selection: verification not queued", exc_info=True)
        return SelectionRefused(
            refused.name, f"{refused}. This server could not queue the verification now"
        )
    return _verifying(len(refused.unverified), objects, queued)


__all__ = ["MAX_OBJECTS", "RETRY_AFTER_SECONDS", "queue_verification"]
