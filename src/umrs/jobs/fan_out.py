"""A fan-out parent and its children in the job store.

The rules, for every job type:

* The parent has no attempt. It is RUNNING until every child has ended, then
  FAILED if one failed, else CANCELLED if one was cancelled, else ALL_COMPLETE.
* A PLANNED child waits for its dependencies. When one of them failed or was
  cancelled the child can never run and is cancelled with it, and so are the
  children that wait for this one. Retrying the dependency plans them again.
* A cancel asked of the parent ends every child that has not ended, and stays:
  no child changes the parent's status after it, until the parent is retried.
* ``spec._fan_out.cancelled`` of a cancelled row says why:
  ``{"by": "request" | "parent" | "dependency", "reason": ...}``.

Every change runs in the caller's transaction, which locks in one order: the
parent's row, then its children's, then their attempts (:func:`lock_family`).
The parent's lock puts the changes of one family in a line, so the last child
to end sees how every other ended. ``create_attempt`` holds only the child's
row (and its advisory lock). A cancel updates the child's row first and reads
its attempts after: an attempt that was committed before is ended with the
job, and one that is not finds the job cancelled and is rolled back.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

from psycopg2.extras import RealDictCursor

from .models import ACTIVE_ATTEMPT_STATUSES, AttemptStatus, JobStatus
from .tries import renew_tries

_PLANNED = JobStatus.PLANNED.value
_QUEUED = JobStatus.QUEUED.value
_RUNNING = JobStatus.RUNNING.value
_FAILED = JobStatus.FAILED.value
_CANCELLED = JobStatus.CANCELLED.value

_LIVE = frozenset({_PLANNED, _QUEUED, _RUNNING})
_DONE = frozenset({JobStatus.COMPLETED.value, JobStatus.ALL_COMPLETE.value})
_STOPPED = frozenset({_FAILED, _CANCELLED})

_ACTIVE = sorted(status.value for status in ACTIVE_ATTEMPT_STATUSES)

#: Whether attempt ``a`` is the one job ``j`` runs on. A RUNNING row without an
#: active attempt runs on its newest one; a fan-out parent has none.
RUNS_ON = """
    (j.active_attempt_id = a.attempt_id
     OR (j.active_attempt_id IS NULL AND j.fan_out_child_job_ids IS NULL
         AND NOT EXISTS (SELECT 1 FROM job_attempts n
                         WHERE n.job_id = j.job_id
                           AND n.attempt_no > a.attempt_no)))
"""

_HAS_BLOCK = "jsonb_typeof(spec->'_fan_out') = 'object'"

#: ``spec.origin`` key of the time an explicit retry (``JobStore.retry_job``:
#: the reproduce and retry routes, a family's retry) started an approved job
#: again. The approval of a plan commit covers the job's first start only, so
#: the job receipt stops showing the approver once this is there (ADR-139 D-6).
RESTARTED_AT_KEY = "restarted_at"

#: Merge the mark into ``spec.origin`` (its other keys stay) of the rows that
#: carry an approval; no other row is written.
_MARK_RESTARTED_SQL = """
    UPDATE jobs SET spec = jsonb_set(
        spec,
        '{origin}',
        (CASE WHEN jsonb_typeof(spec->'origin') = 'object'
              THEN spec->'origin' ELSE '{}'::jsonb END)
        || jsonb_build_object(%s::text, %s::text)
    )
    WHERE job_id = ANY(%s) AND spec ? 'approved_by'
"""

Row = dict[str, Any]


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _cursor(conn: Any) -> Any:
    return conn.cursor(cursor_factory=RealDictCursor)


# ── the rules, without a database ───────────────────────────────────────────


def _block(row: Row) -> dict[str, Any]:
    """The ``_fan_out`` block a row was read with."""
    block = row.get("fan_out")
    return block if isinstance(block, dict) else {}


def _cancelled_by(row: Row) -> str | None:
    return (_block(row).get("cancelled") or {}).get("by")


def cancel_reason(spec: dict[str, Any]) -> str | None:
    """Why a member of a fan-out was cancelled; None for any other job."""
    block = spec.get("_fan_out")
    mark = block.get("cancelled") if isinstance(block, dict) else None
    return mark.get("reason") if isinstance(mark, dict) else None


def parent_status(statuses: Iterable[str]) -> str:
    """A parent's status from its children's."""
    found = set(statuses)
    if not found or found & _LIVE:
        return _RUNNING
    if _FAILED in found:
        return _FAILED
    if _CANCELLED in found:
        return _CANCELLED
    return JobStatus.ALL_COMPLETE.value


def _dependants(children: dict[str, Row]) -> dict[str, list[str]]:
    """``job id -> the children that wait for it``."""
    waiting: dict[str, list[str]] = {}
    for child_id, child in children.items():
        for dependency in _block(child).get("depends_on", []):
            waiting.setdefault(dependency, []).append(child_id)
    return waiting


def retry_reach(children: dict[str, Row], job_id: str) -> list[str]:
    """*job_id* and every child that waits for it, directly or through another:
    all that its retry can ever run, whatever their status is now."""
    waiting = _dependants(children)
    reached = [job_id]
    for dependency in reached:  # grows while it is read
        reached += [c for c in waiting.get(dependency, []) if c not in reached]
    return reached


def _stopped_dependency(child: Row, statuses: dict[str, str]) -> str | None:
    """The first dependency of *child* that failed or was cancelled."""
    for dependency in _block(child).get("depends_on", []):
        if statuses.get(dependency) in _STOPPED:
            return dependency
    return None


def _ended_text(children: dict[str, Row], job_id: str, status: str) -> str:
    name = _block(children[job_id]).get("name") or job_id
    ended = "failed" if status == _FAILED else "was cancelled"
    return f"dependency {name} ({job_id}) {ended}"


def ready_children(children: dict[str, Row], statuses: dict[str, str]) -> list[str]:
    """The PLANNED children whose every dependency completed."""
    return [
        child_id
        for child_id, child in children.items()
        if statuses[child_id] == _PLANNED
        and all(
            statuses.get(dependency) in _DONE
            for dependency in _block(child).get("depends_on", [])
        )
    ]


def blocked_children(
    children: dict[str, Row], statuses: dict[str, str]
) -> dict[str, dict[str, str]]:
    """The PLANNED children that can never run, directly or through another
    such child, each with its mark; *statuses* is updated with them."""
    waiting = _dependants(children)
    marks: dict[str, dict[str, str]] = {}
    ended = deque(job_id for job_id in children if statuses[job_id] in _STOPPED)
    while ended:
        dependency = ended.popleft()
        reason = _ended_text(children, dependency, statuses[dependency])
        for child_id in waiting.get(dependency, []):
            if statuses[child_id] == _PLANNED:
                marks[child_id] = {"by": "dependency", "reason": reason}
                statuses[child_id] = _CANCELLED
                ended.append(child_id)
    return marks


def replanned_children(
    children: dict[str, Row], statuses: dict[str, str], job_id: str
) -> list[str]:
    """*job_id* and the children cancelled for want of it, less those that
    still wait for another job that failed or was cancelled."""
    waiting = _dependants(children)
    statuses = {**statuses, job_id: _PLANNED}
    replanned = [job_id]
    for dependency in replanned:  # grows while it is read
        for child_id in waiting.get(dependency, []):
            if (
                statuses[child_id] == _CANCELLED
                and _cancelled_by(children[child_id]) == "dependency"
                and _stopped_dependency(children[child_id], statuses) is None
            ):
                statuses[child_id] = _PLANNED
                replanned.append(child_id)
    return replanned


# ── rows ────────────────────────────────────────────────────────────────────


def _lock_parent(cur: Any, parent_id: str) -> Row | None:
    cur.execute(
        "SELECT job_id, status, fan_out_child_job_ids, spec->'_fan_out' AS fan_out "
        "FROM jobs WHERE job_id = %s FOR NO KEY UPDATE",
        (parent_id,),
    )
    return cur.fetchone()


def lock_family(conn: Any, job_id: str) -> tuple[Row | None, Row | None]:
    """Lock a job for a change of its status: ``(its fan-out parent, the
    job)``, each None when there is none. Call it before the transaction
    writes to the job or to one of its attempts."""
    with _cursor(conn) as cur:
        cur.execute(
            "SELECT spec->'_fan_out'->>'parent_job_id' AS parent_id "
            "FROM jobs WHERE job_id = %s",
            (job_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None, None
        parent = _lock_parent(cur, row["parent_id"]) if row["parent_id"] else None
        if parent and job_id not in (parent["fan_out_child_job_ids"] or []):
            parent = None  # the spec of a submitted job may say anything
        return parent, _lock_parent(cur, job_id)


def lock_family_of_attempt(conn: Any, attempt_id: str) -> None:
    """:func:`lock_family` for the job of an attempt."""
    with _cursor(conn) as cur:
        cur.execute(
            "SELECT job_id FROM job_attempts WHERE attempt_id = %s", (attempt_id,)
        )
        row = cur.fetchone()
    if row is not None:
        lock_family(conn, row["job_id"])


def lock_running_on(conn: Any, job_id: str, attempt_id: str) -> bool:
    """:func:`lock_family`, and whether the job runs on that live attempt."""
    lock_family(conn, job_id)
    with _cursor(conn) as cur:
        cur.execute(
            f"""
            SELECT 1 FROM jobs j JOIN job_attempts a ON a.job_id = j.job_id
            WHERE j.job_id = %s AND a.attempt_id = %s
              AND j.status = %s AND a.status = ANY(%s) AND {RUNS_ON}
            """,
            (job_id, attempt_id, _RUNNING, _ACTIVE),
        )
        return cur.fetchone() is not None


def _read_children(cur: Any, parent: Row) -> tuple[dict[str, Row], dict[str, str]]:
    cur.execute(
        "SELECT job_id, status, spec->'_fan_out' AS fan_out FROM jobs "
        "WHERE job_id = ANY(%s)",
        (parent["fan_out_child_job_ids"],),
    )
    children = {row["job_id"]: row for row in cur.fetchall()}
    return children, {job_id: row["status"] for job_id, row in children.items()}


def _cancel_rows(
    cur: Any, marks: dict[str, dict[str, str]], statuses: Iterable[str]
) -> list[Row]:
    """Cancel the jobs of *marks* that are in one of *statuses*; their rows."""
    if not marks:
        return []
    cur.execute(
        f"""
            UPDATE jobs SET
                status = %s,
                active_attempt_id = NULL,
                last_state_change_at = %s,
                spec = CASE WHEN {_HAS_BLOCK} THEN jsonb_set(
                    spec, '{{_fan_out,cancelled}}', %s::jsonb->job_id
                ) ELSE spec END
            WHERE job_id = ANY(%s) AND status = ANY(%s)
            RETURNING *
        """,
        (_CANCELLED, _now(), json.dumps(marks), list(marks), sorted(statuses)),
    )
    return list(cur.fetchall())


def _end_attempts(cur: Any, rows: list[Row], reason: str) -> None:
    cur.execute(
        """
            UPDATE job_attempts SET status = %s, ended_at = %s, exit_reason = %s
            WHERE job_id = ANY(%s) AND status = ANY(%s)
        """,
        (
            AttemptStatus.FAILED.value,
            _now(),
            f"cancelled: {reason}",
            [row["job_id"] for row in rows],
            _ACTIVE,
        ),
    )


def _requeue_rows(
    cur: Any, job_ids: list[str], status: str, *, statuses: frozenset[str] = _STOPPED
) -> list[str]:
    """Set the jobs in *statuses* among *job_ids* to *status*, with a new
    budget of tries; their ids. Those that carry an approval are marked as
    started again (:data:`RESTARTED_AT_KEY`)."""
    now = _now()
    cur.execute(
        f"""
            UPDATE jobs SET
                status = %s,
                active_attempt_id = NULL,
                next_run_at = %s,
                last_state_change_at = %s,
                spec = CASE WHEN {_HAS_BLOCK}
                    THEN spec #- '{{_fan_out,cancelled}}' ELSE spec END
            WHERE job_id = ANY(%s) AND status = ANY(%s)
            RETURNING job_id
        """,
        (status, now, now, job_ids, sorted(statuses)),
    )
    requeued = [row["job_id"] for row in cur.fetchall()]
    if requeued:
        renew_tries(cur, requeued)
        # In the requeue's own transaction: a restart that cannot be marked
        # does not happen, so no restarted work keeps showing an approver.
        at = now.replace(tzinfo=timezone.utc).isoformat()
        cur.execute(_MARK_RESTARTED_SQL, (RESTARTED_AT_KEY, at, requeued))
    return requeued


# ── the changes ─────────────────────────────────────────────────────────────


def settle_parent(conn: Any, parent: Row) -> list[Row]:
    """Bring a locked parent and its waiting children up to date after a
    child changed. Returns the rows of the children this cancelled."""
    with _cursor(conn) as cur:
        children, statuses = _read_children(cur, parent)
        now = _now()
        ready = ready_children(children, statuses)
        if ready:
            cur.execute(
                "UPDATE jobs SET status = %s, next_run_at = %s, "
                "last_state_change_at = %s WHERE job_id = ANY(%s) AND status = %s",
                (_QUEUED, now, now, ready, _PLANNED),
            )
        cancelled = _cancel_rows(cur, blocked_children(children, statuses), [_PLANNED])
        if _cancelled_by(parent) != "request":
            cur.execute(
                "UPDATE jobs SET status = %s, last_state_change_at = %s "
                "WHERE job_id = %s",
                (parent_status(statuses.values()), now, parent["job_id"]),
            )
        return cancelled


def settle_parent_of(conn: Any, child_job_id: str) -> list[Row]:
    """:func:`settle_parent` for the parent of a child; nothing for any other
    job."""
    parent, _job = lock_family(conn, child_job_id)
    return settle_parent(conn, parent) if parent else []


def cancel_family(conn: Any, job_id: str, reason: str) -> list[Row]:
    """Cancel a job, the children of a parent that have not ended, and the
    children that waited for it. Returns the row of each, the job's first;
    empty when there is nothing left to cancel. A parent that has ended with
    children that have not is cancelled again, and they with it."""
    parent, job = lock_family(conn, job_id)
    if job is None or job["status"] in _DONE:
        return []
    with _cursor(conn) as cur:
        children = job["fan_out_child_job_ids"] or []
        by_parent = {"by": "parent", "reason": reason}
        rows = _cancel_rows(cur, dict.fromkeys(children, by_parent), _LIVE)
        if not rows and job["status"] in _STOPPED:
            return []
        mark = {job_id: {"by": "request", "reason": reason}}
        rows = _cancel_rows(cur, mark, _LIVE | _STOPPED) + rows
        _end_attempts(cur, rows, reason)
    return rows + (settle_parent(conn, parent) if parent else [])


def _retry_parent(conn: Any, parent: Row) -> str | None:
    """Requeue the failed and cancelled children, and only those: the parent
    itself is never run."""
    with _cursor(conn) as cur:
        requeued = _requeue_rows(cur, parent["fan_out_child_job_ids"], _PLANNED)
        if not requeued and _cancelled_by(parent) != "request":
            return "no child failed or was cancelled"
        _requeue_rows(cur, [parent["job_id"]], _RUNNING)
    _block(parent).pop("cancelled", None)
    settle_parent(conn, parent)
    return None


def _retry_child(conn: Any, parent: Row, job_id: str) -> str | None:
    with _cursor(conn) as cur:
        children, statuses = _read_children(cur, parent)
        dependency = _stopped_dependency(children[job_id], statuses)
        if dependency is not None:
            return _ended_text(children, dependency, statuses[dependency])
        _requeue_rows(cur, replanned_children(children, statuses, job_id), _PLANNED)
    settle_parent(conn, parent)
    return None


def _retry_locked_family(
    conn: Any, parent: Row | None, job: Row | None, job_id: str
) -> str | None:
    """Apply the ordinary failed/cancelled retry rules to locked rows."""
    if job and job["fan_out_child_job_ids"]:
        return _retry_parent(conn, job)
    if job is None or job["status"] not in _STOPPED:
        return "not in terminal status"
    if parent:
        return _retry_child(conn, parent, job_id)
    with _cursor(conn) as cur:
        _requeue_rows(cur, [job_id], _QUEUED)
    return None


def _reproduce_completed(
    conn: Any, parent: Row | None, job: Row, job_id: str
) -> str | None:
    """Requeue one completed standalone job without touching its commit."""
    if parent or job["fan_out_child_job_ids"]:
        return "completed fan-out jobs cannot be reproduced"
    with _cursor(conn) as cur:
        requeued = _requeue_rows(cur, [job_id], _QUEUED, statuses=_DONE)
    return None if requeued else "job is no longer completed"


def retry_family(
    conn: Any, job_id: str, *, include_completed: bool = False
) -> str | None:
    """Run a failed or cancelled job again, or a completed job when asked.

    Reproduction is an explicit mode: ordinary retries never requeue a
    completed job. The completed mode is limited to standalone jobs; fan-out
    parents and children retain their dependency rules.
    """
    parent, job = lock_family(conn, job_id)
    if include_completed and job and job["status"] in _DONE:
        return _reproduce_completed(conn, parent, job, job_id)
    return _retry_locked_family(conn, parent, job, job_id)


__all__ = [
    "RESTARTED_AT_KEY",
    "blocked_children",
    "cancel_family",
    "cancel_reason",
    "lock_family",
    "lock_family_of_attempt",
    "parent_status",
    "ready_children",
    "replanned_children",
    "retry_family",
    "retry_reach",
    "settle_parent",
    "settle_parent_of",
]
