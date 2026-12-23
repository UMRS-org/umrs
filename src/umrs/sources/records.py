"""The external data source record (table ``data_sources``, migration 0165).

One row per source, the same for every kind (ADR-131 D-1). Two hard rules:

1. No statement in this module reads ``dek_wrapped``, ``nonce`` or
   ``ciphertext``. They are written once at create and erased at delete;
   the read that unseals belongs to the transfer worker, not to this store.
   ``has_credential`` answers "is one stored" for every metadata read.
2. Delete is a tombstone that erases the sealed columns in the same
   statement, so a deleted source's credential cannot be recovered.

Who may see a row is decided by :func:`visible_to`; the list query applies
the same rule in SQL. All SQL is parameterized.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from umrs.security.seal import SealedBlob

SCOPE_USER = "user"
SCOPE_PROJECT = "project"
LANE_SERVER = "server"
LANE_CLIENT = "client"

#: Live sources one user or one project may hold.
MAX_SOURCES_PER_OWNER = 64

METADATA_COLUMNS = (
    "id, kind, scope, owner, project_id, name, base_url, root_path, host, lane, "
    "has_credential, seal_key_id, created_at, updated_at, tombstoned_at"
)

_INSERT_SQL = """
INSERT INTO data_sources (
    id, kind, scope, owner, project_id, name, base_url, root_path, host, lane,
    has_credential, seal_key_id, dek_wrapped, nonce, ciphertext
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
RETURNING created_at, updated_at
"""

_LIST_SQL = f"""
SELECT {METADATA_COLUMNS}
  FROM data_sources
 WHERE tombstoned_at IS NULL
   AND ((scope = 'user' AND owner = %s)
        OR (scope = 'project' AND project_id = %s AND project_id <> ''))
 ORDER BY created_at, id
"""

_GET_SQL = f"""
SELECT {METADATA_COLUMNS}
  FROM data_sources
 WHERE id = %s AND tombstoned_at IS NULL
"""

_COUNT_USER_SQL = """
SELECT count(*) AS live FROM data_sources
 WHERE scope = 'user' AND owner = %s AND tombstoned_at IS NULL
"""

_COUNT_PROJECT_SQL = """
SELECT count(*) AS live FROM data_sources
 WHERE scope = 'project' AND project_id = %s AND tombstoned_at IS NULL
"""

_TOMBSTONE_SQL = """
UPDATE data_sources
   SET tombstoned_at = now(), updated_at = now(), has_credential = false,
       dek_wrapped = NULL, nonce = NULL, ciphertext = NULL
 WHERE id = %s AND tombstoned_at IS NULL
RETURNING id
"""

_UNIQUE_VIOLATION = "23505"


class SourceStoreUnavailable(RuntimeError):
    """No database pool: the source store cannot work."""


class SourceNameTaken(Exception):
    """A live source of that name already exists for the same owner."""


@dataclass(frozen=True)
class SourceRecord:
    """A source's metadata. It never carries key material."""

    id: str
    kind: str
    scope: str
    owner: str
    project_id: str
    name: str
    base_url: str
    root_path: str
    host: str
    lane: str
    has_credential: bool = False
    seal_key_id: str | None = None
    created_at: Any = None
    updated_at: Any = None

    @property
    def principal(self) -> str:
        """Who the source belongs to, as bound into a sealed credential."""
        if self.scope == SCOPE_PROJECT:
            return f"project:{self.project_id}"
        return f"user:{self.owner}"

    def to_dict(self) -> dict[str, Any]:
        def _iso(value: Any) -> Any:
            return value.isoformat() if hasattr(value, "isoformat") else value

        return {
            "id": self.id,
            "kind": self.kind,
            "scope": self.scope,
            "owner": self.owner,
            "project_id": self.project_id,
            "name": self.name,
            "base_url": self.base_url,
            "root_path": self.root_path,
            "host": self.host,
            "lane": self.lane,
            "has_credential": self.has_credential,
            "seal_key_id": self.seal_key_id,
            "created_at": _iso(self.created_at),
            "updated_at": _iso(self.updated_at),
        }


def new_source_id() -> str:
    return f"src-{uuid.uuid4().hex[:16]}"


def visible_to(record: SourceRecord, user_id: str, project_id: str) -> bool:
    """A user-scope source is its owner's alone; a project-scope source is
    its project's. Nobody else sees either, an admin included."""
    if record.scope == SCOPE_USER:
        return bool(user_id) and record.owner == user_id
    return bool(project_id) and record.project_id == project_id


def _record(row: Any) -> SourceRecord:
    return SourceRecord(
        id=str(row["id"]),
        kind=str(row["kind"]),
        scope=str(row["scope"]),
        owner=str(row["owner"]),
        project_id=str(row["project_id"] or ""),
        name=str(row["name"]),
        base_url=str(row["base_url"]),
        root_path=str(row["root_path"]),
        host=str(row["host"]),
        lane=str(row["lane"]),
        has_credential=bool(row["has_credential"]),
        seal_key_id=str(row["seal_key_id"]) if row["seal_key_id"] else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _insert_params(record: SourceRecord, sealed: SealedBlob | None) -> tuple:
    envelope = (
        (sealed.seal_key_id, sealed.dek_wrapped, sealed.nonce, sealed.ciphertext)
        if sealed is not None
        else (None, None, None, None)
    )
    return (
        record.id,
        record.kind,
        record.scope,
        record.owner,
        record.project_id,
        record.name,
        record.base_url,
        record.root_path,
        record.host,
        record.lane,
        sealed is not None,
        *envelope,
    )


class PgSourceStore:
    """Postgres store for source records (plain psycopg2 pool)."""

    def __init__(self, pool: Any) -> None:
        if pool is None:
            raise SourceStoreUnavailable(
                "the source store requires the shared umrs_db pool"
            )
        self._pool = pool

    def _run(self, sql: str, params: tuple) -> list[Any]:
        conn = self._pool.getconn()
        try:
            from psycopg2.extras import RealDictCursor

            try:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall() or []
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return list(rows)
        finally:
            self._pool.putconn(conn)

    def insert(self, record: SourceRecord, sealed: SealedBlob | None) -> SourceRecord:
        """Write one row; the stored record (with its timestamps)."""
        try:
            rows = self._run(_INSERT_SQL, _insert_params(record, sealed))
        except Exception as exc:
            if getattr(exc, "pgcode", None) == _UNIQUE_VIOLATION:
                raise SourceNameTaken(record.name) from None
            raise
        stamps = rows[0] if rows else {}
        return SourceRecord(
            **{
                **record.__dict__,
                "has_credential": sealed is not None,
                "seal_key_id": sealed.seal_key_id if sealed is not None else None,
                "created_at": stamps.get("created_at"),
                "updated_at": stamps.get("updated_at"),
            }
        )

    def list_visible(self, user_id: str, project_id: str) -> list[SourceRecord]:
        rows = self._run(_LIST_SQL, (user_id, project_id))
        records = [_record(row) for row in rows]
        return [r for r in records if visible_to(r, user_id, project_id)]

    def get(self, source_id: str) -> SourceRecord | None:
        """The live row of *source_id*; the caller checks :func:`visible_to`."""
        rows = self._run(_GET_SQL, (source_id,))
        return _record(rows[0]) if rows else None

    def count_live(self, scope: str, owner: str, project_id: str) -> int:
        if scope == SCOPE_PROJECT:
            rows = self._run(_COUNT_PROJECT_SQL, (project_id,))
        else:
            rows = self._run(_COUNT_USER_SQL, (owner,))
        return int(rows[0]["live"]) if rows else 0

    def tombstone(self, source_id: str) -> bool:
        """Mark deleted and erase the sealed columns; False when not live."""
        return bool(self._run(_TOMBSTONE_SQL, (source_id,)))


__all__ = [
    "LANE_CLIENT",
    "LANE_SERVER",
    "MAX_SOURCES_PER_OWNER",
    "METADATA_COLUMNS",
    "SCOPE_PROJECT",
    "SCOPE_USER",
    "PgSourceStore",
    "SourceNameTaken",
    "SourceRecord",
    "SourceStoreUnavailable",
    "new_source_id",
    "visible_to",
]
