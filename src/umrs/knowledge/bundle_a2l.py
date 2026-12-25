"""The A2L planes of a knowledge bundle (``a2l_links.jsonl``, ``a2l_refs.jsonl``).

Both tables key on ``knowledge_artifacts.id``, a row uuid every installation
mints for itself. A bundle row therefore names its artifact by the portable
``artifact_ref`` (the artifact id); the uuid it also carries means something
only in the installation that wrote it.

Export: rows are read with their artifact id and written as plain JSON (a
uuid or timestamp column used to fail the JSON writer, so a project with
A2L rows exported two empty files).

Import, inside the restore's transaction: a row binds to the target
project's own artifact row (by ``artifact_ref``, else by the legacy field as
an artifact id or as this installation's row uuid) or is not restored and
counted unbound; a row of another project is never bound. Collision
decision, as on the other planes (``bundle_collisions``): the identical row
is skipped, a differing row under the same key aborts the import.
"""

from __future__ import annotations

import datetime
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from umrs.scopes.visibility import shared_sql

from .bundle_collisions import BundleCollisionError, numbered_rows

LINKS_EXPORT_SQL = (
    "SELECT a.artifact_id AS artifact_ref, l.knowledge_artifact_id, "
    "l.a2l_artifact_id, l.job_id, l.attempt_id, l.edge_kind, l.link_status, "
    "l.derived_at FROM knowledge_a2l_links l "
    "JOIN knowledge_artifacts a ON a.id = l.knowledge_artifact_id "
    f"WHERE a.project_id = $1 AND {shared_sql('a', tier='tier')} "
    "ORDER BY a.artifact_id, l.a2l_artifact_id"
)
REFS_EXPORT_SQL = (
    "SELECT a.artifact_id AS artifact_ref, r.artifact_id, r.a2l_hash, r.a2l_id, "
    "r.source, r.synced_at FROM a2l_artifact_refs r "
    "JOIN knowledge_artifacts a ON a.id = r.artifact_id "
    f"WHERE a.project_id = $1 AND {shared_sql('a', tier='tier')} "
    "ORDER BY a.artifact_id, r.a2l_hash"
)


def _plain(value: Any) -> Any:
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    return value


def portable_row(record: Any) -> dict[str, Any]:
    """One A2L row as JSON-serialisable values."""
    return {key: _plain(value) for key, value in dict(record).items()}


@dataclass(frozen=True)
class A2LPlane:
    """One A2L table: its key columns and the fields a restore writes."""

    name: str
    table: str
    artifact_column: str
    second_key: str
    defaults: tuple[tuple[str, str], ...]

    def values(self, row: dict[str, Any]) -> dict[str, str]:
        """The written fields, defaulted as the store defaults them."""
        return {name: str(row.get(name) or default) for name, default in self.defaults}

    def reference(self, row: dict[str, Any]) -> str:
        """The artifact the row names (KeyError: a malformed row)."""
        return str(row.get("artifact_ref") or row[self.artifact_column])


LINKS = A2LPlane(
    name="a2l_links",
    table="knowledge_a2l_links",
    artifact_column="knowledge_artifact_id",
    second_key="a2l_artifact_id",
    defaults=(("job_id", ""), ("attempt_id", ""), ("edge_kind", "derived")),
)
REFS = A2LPlane(
    name="a2l_refs",
    table="a2l_artifact_refs",
    artifact_column="artifact_id",
    second_key="a2l_hash",
    defaults=(("a2l_id", ""), ("source", "auto")),
)

_LOCAL_SQL = (
    "SELECT id::text AS id, artifact_id FROM knowledge_artifacts "
    "WHERE project_id = $1 "
    "AND (artifact_id = ANY($2::text[]) OR id::text = ANY($2::text[]))"
)

#: ``insert(row uuid, second key, written fields) -> written``.
Insert = Callable[[str, str, dict[str, str]], Awaitable[bool]]
Stored = dict[tuple[str, str], dict[str, str]]


@dataclass
class A2LCounts:
    written: int = 0
    unbound: int = 0


def _parsed(plane: A2LPlane, path: Path) -> list[tuple[str, str, dict[str, str]]]:
    """``(artifact reference, second key, fields)`` per well-formed row."""
    out = []
    for _line, row in numbered_rows(path):
        try:
            out.append(
                (
                    plane.reference(row),
                    str(row.get(plane.second_key) or ""),
                    plane.values(row),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue  # a malformed row is skipped, as before
    return out


async def _local_ids(conn: Any, project_id: str, refs: list[str]) -> dict[str, str]:
    """reference -> the target project's artifact row uuid."""
    found: dict[str, str] = {}
    for record in await conn.fetch(_LOCAL_SQL, project_id, refs):
        found[str(record["artifact_id"])] = str(record["id"])
        found.setdefault(str(record["id"]), str(record["id"]))
    return found


async def _stored(plane: A2LPlane, conn: Any, ids: list[str]) -> Stored:
    """The destination's rows of these artifacts, by key."""
    names = [name for name, _default in plane.defaults]
    records = await conn.fetch(
        f"SELECT {plane.artifact_column}::text AS artifact, "
        f"{plane.second_key} AS second, {', '.join(names)} FROM {plane.table} "
        f"WHERE {plane.artifact_column}::text = ANY($1::text[])",
        ids,
    )
    return {
        (str(r["artifact"]), str(r["second"])): {n: str(r[n] or "") for n in names}
        for r in records
    }


def _collision(
    plane: A2LPlane,
    key: tuple[str, str],
    ref: str,
    stored: dict[str, str],
    values: dict[str, str],
) -> BundleCollisionError:
    return BundleCollisionError(
        [
            {
                "plane": plane.name,
                "table": plane.table,
                "key": f"artifact+{plane.second_key}",
                "id": f"{ref} / {key[1]}",
                "kind": "existing_row_differs",
                "fields": {
                    name: {"existing": stored.get(name, ""), "incoming": value}
                    for name, value in values.items()
                    if stored.get(name, "") != value
                },
            }
        ]
    )


async def restore_plane(
    plane: A2LPlane, path: Path, pool: Any, project_id: str, insert: Insert
) -> A2LCounts:
    """Restore one A2L table; raises :class:`BundleCollisionError` on a row
    that differs from the stored row of its key (the transaction rolls back).

    Without a pool (a store with no database) the reference is passed on
    unchanged, as before."""
    counts = A2LCounts()
    rows = _parsed(plane, path)
    if not rows:
        return counts
    local: dict[str, str] | None = None
    stored: Stored = {}
    if pool is not None:
        async with pool.acquire() as conn:
            local = await _local_ids(conn, project_id, sorted({r[0] for r in rows}))
            stored = await _stored(plane, conn, sorted(set(local.values())))
    for ref, second, values in rows:
        row_id = ref if local is None else local.get(ref)
        if row_id is None:
            counts.unbound += 1
            continue
        key = (row_id, second)
        held = stored.get(key)
        if held is None:
            counts.written += int(await insert(row_id, second, values))
            stored[key] = values
        elif held != values:
            raise _collision(plane, key, ref, held, values)
    return counts


__all__ = [
    "LINKS",
    "LINKS_EXPORT_SQL",
    "REFS",
    "REFS_EXPORT_SQL",
    "A2LCounts",
    "A2LPlane",
    "portable_row",
    "restore_plane",
]
