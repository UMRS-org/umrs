"""Merge or discard what a work level proposed (ADR-108 D-5, S-W3c).

When a level's branch is merged, its proposals move to the parent's scope;
when the branch is dropped, they are archived. Either way they stay proposed:
establishing is another, human-only step. Rows changed are the artifacts,
nodes (chunks and run records are nodes) and edges tagged with the scope
that are still proposed. Left as they are:

- established rows, and rows a second caller widened to another scope
  (``scope_tagging.widen_document``): they no longer carry this tag;
- tombstones of a redaction, and rows discarded before.

A **merge** moves the scope's own rows. Rows of a scope beneath it belong to
another branch, so it is refused while there are any (:class:`OpenBeneath`),
unless the caller says that they go along. A **discard** takes everything
beneath, as a revocation does. Nothing is deleted: a discarded row names the
event that says who, when and why.

A repeated call finds no row, changes nothing and records no event. It is
also how to take what a job of the level wrote after the first call:
``pending_jobs`` says how many may still write. A job that just ended counts
too: only after a run's end are the ingest of its outputs queued and the
record of its failure written.

Lock order as everywhere: the artifacts, then nodes, then edges.
No umrs.api or umrs.server imports (foundation boundary).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from umrs.jobs.models import TERMINAL_JOB_STATUSES

from .scope_overlay import parent_scope
from .scope_subtree import subtree_condition, subtree_like_pattern
from .scope_tagging import updated_count

#: Table -> (tier column, what is not a tombstone), in lock order.
_TABLES = {
    "artifacts": ("tier", "status <> 'redacted'"),
    "nodes": ("status", "invalid_reason IS DISTINCT FROM 'redacted'"),
    "edges": ("status", "TRUE"),
}
#: One decision at a time in a project: two on nested scopes share rows.
_ONE_AT_A_TIME_SQL = (
    "SELECT pg_advisory_xact_lock(hashtextextended('scope decision ' || $1, 0))"
)
_EVENT_SQL = (
    "INSERT INTO knowledge_events (event_id, event_type, details) "
    "VALUES ($1, $2, $3::text::jsonb)"
)
_PENDING_SQL = (
    "SELECT count(*) FROM jobs WHERE project_id = $1 AND "
    + subtree_condition("spec->>'scope_path'", 2)
    + " AND (status <> ALL($4::text[]) OR (updated_at > now() - interval '2 minutes' "
    "AND (status = 'failed' "
    "OR coalesce(spec->>'ingest_results', 'false') NOT IN ('false', ''))))"
)


class OpenBeneath(RuntimeError):
    """Scopes beneath the merged one still hold proposals of their own."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__(
            "scopes beneath this one still hold proposals: merge or discard them "
            "first, or merge with include_beneath"
        )
        self.paths = paths


@dataclass(frozen=True)
class Level:
    """The scope decided about, and the person who decides."""

    project_id: str
    path: str
    user: str


@dataclass(frozen=True)
class Outcome:
    changed: dict[str, int]
    pending_jobs: int
    #: The ``knowledge_events`` row; "" when nothing changed.
    event_id: str = ""


def _open_rows(name: str, scope: str) -> str:
    """Which proposals of ``$1`` (project) in ``scope`` a decision may change."""
    tier, not_erased = _TABLES[name]
    return (
        f"WHERE project_id = $1 AND {scope} "
        f"AND {tier} = 'proposed' AND discard_event IS NULL AND {not_erased}"
    )


# $2 is the path; $3, when used, its LIKE pattern.
_ITSELF = "scope_path = $2"
_SUBTREE = subtree_condition("scope_path", 2)
_BENEATH = r"scope_path LIKE $2 ESCAPE '\'"
_BENEATH_SQL = (
    " UNION ".join(
        f"SELECT scope_path FROM knowledge_{t} {_open_rows(t, _BENEATH)}"
        for t in _TABLES
    )
    + " ORDER BY 1"
)


def _lock_sql(scope: str) -> str:
    """The artifacts of the scope, and those its nodes were derived from: a
    trigger of migration 0178 locks the artifact of each node written."""
    return (
        "SELECT 1 FROM knowledge_artifacts WHERE artifact_id IN ("
        f"SELECT artifact_id FROM knowledge_artifacts {_open_rows('artifacts', scope)} "
        "UNION SELECT knowledge_node_artifact(content, source_ir) FROM knowledge_nodes "
        f"{_open_rows('nodes', scope)}) "
        "ORDER BY artifact_id FOR NO KEY UPDATE"
    )


async def _change(
    conn: Any, level: Level, column: str, value: str | None, *, subtree: bool
) -> dict[str, int]:
    """Set ``column`` on the open rows of the scope; the rows changed."""
    scope, args = _ITSELF, [level.project_id, level.path]
    if subtree:
        scope, args = _SUBTREE, [*args, subtree_like_pattern(level.path)]
    await conn.execute(_lock_sql(scope), *args)
    changed = {}
    for name in _TABLES:
        sql = (
            f"UPDATE knowledge_{name} SET {column} = ${len(args) + 1}::text "
            f"{_open_rows(name, scope)}"
        )
        changed[name] = updated_count(await conn.execute(sql, *args, value))
    return changed


async def _begin(conn: Any, level: Level) -> int:
    """Wait for this decision's turn; the jobs of the level that may still
    write. Counted before the rows are changed: what a job that ends in
    between wrote is then either changed too or announced."""
    await conn.execute(_ONE_AT_A_TIME_SQL, level.project_id)
    done = [status.value for status in TERMINAL_JOB_STATUSES]
    beneath = subtree_like_pattern(level.path)
    return int(
        await conn.fetchval(_PENDING_SQL, level.project_id, level.path, beneath, done)
    )


async def _outcome(
    conn: Any,
    level: Level,
    event_id: str,
    kind: str,
    changed: dict[str, int],
    pending: int,
    **details: Any,
) -> Outcome:
    """Record the decision when it changed something."""
    if any(changed.values()):
        details |= {"project_id": level.project_id, "scope": level.path}
        details |= {"actor": level.user, "changed": changed}
        await conn.execute(_EVENT_SQL, event_id, kind, json.dumps(details))
    else:
        event_id = ""
    return Outcome(changed, pending, event_id)


async def merge_scope(
    pool: Any, level: Level, *, include_beneath: bool = False
) -> Outcome:
    """Move the scope's proposals to its parent; those of a top-level scope
    lose their tag and wait, proposed, for the project."""
    parent = parent_scope(level.path)
    async with pool.acquire() as conn, conn.transaction():
        pending = await _begin(conn, level)
        if not include_beneath:
            beneath = await conn.fetch(
                _BENEATH_SQL, level.project_id, subtree_like_pattern(level.path)
            )
            if beneath:
                raise OpenBeneath([str(row[0]) for row in beneath])
        changed = await _change(
            conn, level, "scope_path", parent, subtree=include_beneath
        )
        return await _outcome(
            conn, level, uuid.uuid4().hex, "scope_merged", changed, pending, to=parent
        )


async def discard_scope(pool: Any, level: Level, *, reason: str) -> Outcome:
    """Archive the proposals of the scope and of every scope beneath it."""
    event_id = uuid.uuid4().hex
    async with pool.acquire() as conn, conn.transaction():
        pending = await _begin(conn, level)
        changed = await _change(conn, level, "discard_event", event_id, subtree=True)
        return await _outcome(
            conn, level, event_id, "scope_discarded", changed, pending, reason=reason
        )


__all__ = ["Level", "OpenBeneath", "Outcome", "discard_scope", "merge_scope"]
