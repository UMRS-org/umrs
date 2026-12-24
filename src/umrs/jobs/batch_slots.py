"""Chunk children of a chunked selection in the job store (ADR-115 D-7, S8).

A chunked selection is one fan-out parent and K ``workflow_run`` children,
all written by the server (:mod:`umrs.server.workflow_batch`). This module
holds what the store needs to know about them:

* the per-owner cap (site.yaml ``batch_runs.max_concurrent_children_per_owner``).
  It counts the owner's RUNNING chunks of **every** parent at this site, and
  is read from the ``jobs`` rows, so a restart loses nothing. The claim query
  leaves a chunk without a free slot QUEUED (:data:`CLAIM_SLOT_SQL`);
  :func:`take_slot` counts again under a per-owner lock in the transaction
  that starts the attempt, so two schedulers never both take the last slot;
* the status of the parent, which has no attempt of its own
  (:func:`parent_status`).

Only the server creates ``workflow_run`` jobs, so a ``workflow_run`` row with
``spec._fan_out.parent_job_id`` is always such a chunk.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Any

from .models import JobStatus, JobType

#: First key of the two-key advisory lock (the job locks use one-key locks).
_SLOT_LOCK_CLASS = 0x5338

_PARENT = "spec->'_fan_out'->>'parent_job_id'"
_IS_CHUNK = f"job_type = 'workflow_run' AND {{t}}{_PARENT} IS NOT NULL"

#: A claim predicate: true for every row but a chunk whose owner, or whose
#: own batch, has no free slot. Parameters: :func:`claim_slot_params`.
CLAIM_SLOT_SQL = f"""
    CASE WHEN jobs.{_IS_CHUNK.format(t="jobs.")} THEN (
        SELECT COUNT(*) < %s
           AND COUNT(*) FILTER (WHERE r.{_PARENT} = jobs.{_PARENT})
               < COALESCE((jobs.spec->'batch'->>'max_concurrent')::int, %s)
        FROM jobs r
        WHERE r.status = 'running' AND r.{_IS_CHUNK.format(t="r.")}
          AND r.user_id = jobs.user_id AND r.venue = jobs.venue
    ) ELSE TRUE END
"""

#: What an attempt's ``UPDATE jobs ... RETURNING job_id`` adds for
#: :func:`take_slot`; the parent id is NULL for any job but a chunk.
SLOT_COLUMNS = f"""
    CASE WHEN {_IS_CHUNK.format(t="")} THEN {_PARENT} END,
    user_id, venue, (spec->'batch'->>'max_concurrent')::int
"""

_RUNNING_SQL = f"""
    SELECT COUNT(*), COUNT(*) FILTER (WHERE r.{_PARENT} = %s)
    FROM jobs r
    WHERE r.status = 'running' AND r.{_IS_CHUNK.format(t="r.")}
      AND r.user_id = %s AND r.venue = %s
"""

_LIVE = frozenset(
    {JobStatus.PLANNED.value, JobStatus.QUEUED.value, JobStatus.RUNNING.value}
)


def owner_cap() -> int:
    """The site's cap on one owner's chunks running at once."""
    from umrs.orchestrator.site_config import get_site_config

    return get_site_config().batch_runs.max_concurrent_children_per_owner


def claim_slot_params() -> tuple[int, int]:
    """The parameters of :data:`CLAIM_SLOT_SQL`."""
    cap = owner_cap()
    return cap, cap


def _owner_key(user_id: str, venue: str) -> int:
    digest = hashlib.sha256(f"{venue}\0{user_id}".encode()).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=True)


def take_slot(cur: Any, slot: tuple[Any, ...]) -> bool:
    """Whether the job just set RUNNING in this transaction fits the caps;
    *slot* is its :data:`SLOT_COLUMNS`. The caller rolls back on False. The
    lock is held to the end of the transaction, so the next start by the same
    owner counts this one."""
    if not slot or slot[0] is None:
        return True
    parent_id, user_id, venue, batch_cap = slot
    cur.execute(
        "SELECT pg_advisory_xact_lock(%s, %s)",
        (_SLOT_LOCK_CLASS, _owner_key(user_id, venue)),
    )
    cur.execute(_RUNNING_SQL, (parent_id, user_id, venue))
    running, of_batch = cur.fetchone()
    cap = owner_cap()
    return running <= cap and of_batch <= (batch_cap or cap)


def parent_status(parent_type: str, statuses: Iterable[str]) -> str:
    """A fan-out parent's status from its children's: failed when any failed,
    else cancelled when all have ended and any was cancelled. The parent of
    chunks also waits for every chunk before it fails (one failed chunk stops
    no other, and a parent that has ended cannot be cancelled)."""
    found = set(statuses)
    if parent_type == JobType.WORKFLOW_RUN.value and found & _LIVE:
        return JobStatus.RUNNING.value
    if JobStatus.FAILED.value in found:
        return JobStatus.FAILED.value
    if not found or found & _LIVE:
        return JobStatus.RUNNING.value
    if JobStatus.CANCELLED.value in found:
        return JobStatus.CANCELLED.value
    return JobStatus.ALL_COMPLETE.value


__all__ = [
    "CLAIM_SLOT_SQL",
    "SLOT_COLUMNS",
    "claim_slot_params",
    "owner_cap",
    "parent_status",
    "take_slot",
]
