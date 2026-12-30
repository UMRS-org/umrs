"""Persistent audit event store backed by Postgres.

Provides durable storage for audit events with indexed queries by
request_id, event, actor, project_id, and time range. The in-memory
ring buffer in audit_events.py remains as a fast-path for recent events;
this store is the durable persistence layer.

Schema:
    audit_events table — one row per audit event, indexed for trace queries.
    audit_schema_version table — tracks schema migrations.

Schema evolution:
    Each version bump is a forward-only migration. The ensure_audit_schema()
    function checks the current stored version and applies migrations in
    sequence. Downgrades are not supported — rollback by restoring from backup.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from umrs.shared.pg_calls import PgCalls
from umrs.shared.schema_ledger import (
    SchemaNewerThanCodeError,
    current_ledger_version,
    schema_ddl_lock,
)

logger = logging.getLogger(__name__)

AUDIT_STORE_SCHEMA_VERSION = 2

CREATE_AUDIT_EVENTS_TABLE = """
CREATE TABLE IF NOT EXISTS audit_events (
    event_id VARCHAR(64) PRIMARY KEY,
    schema_version VARCHAR(8) NOT NULL DEFAULT '1',
    ts DOUBLE PRECISION NOT NULL,
    event VARCHAR(256) NOT NULL,
    actor VARCHAR(128) NOT NULL DEFAULT '',
    project_id VARCHAR(128) NOT NULL DEFAULT '',
    request_id VARCHAR(128) NOT NULL DEFAULT '',
    venue VARCHAR(64) NOT NULL DEFAULT '',
    outcome VARCHAR(32) NOT NULL DEFAULT 'success',
    scope VARCHAR(32) NOT NULL DEFAULT '',
    details JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

CREATE_AUDIT_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_audit_events_ts ON audit_events(ts DESC);
CREATE INDEX IF NOT EXISTS idx_audit_events_request_id ON audit_events(request_id)
    WHERE request_id != '';
CREATE INDEX IF NOT EXISTS idx_audit_events_venue ON audit_events(venue);
CREATE INDEX IF NOT EXISTS idx_audit_events_event ON audit_events(event);
CREATE INDEX IF NOT EXISTS idx_audit_events_actor ON audit_events(actor)
    WHERE actor != '';
CREATE INDEX IF NOT EXISTS idx_audit_events_project ON audit_events(project_id)
    WHERE project_id != '';
CREATE INDEX IF NOT EXISTS idx_audit_events_outcome ON audit_events(outcome);
"""

CREATE_AUDIT_SCHEMA_VERSION_TABLE = """
CREATE TABLE IF NOT EXISTS audit_schema_version (
    id INTEGER PRIMARY KEY DEFAULT 1,
    version INTEGER NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    CHECK (id = 1)
);
"""


AUDIT_TABLES: tuple[str, ...] = ("audit_events",)


def ensure_audit_schema(conn) -> None:
    """Create audit tables and indexes if they don't exist.

    Performs forward-only schema migration: checks current stored version,
    applies any pending migrations, and updates the version record.

    Raises :class:`SchemaNewerThanCodeError` (a RuntimeError) if the stored
    version is *newer* than the code (a rollback that needs manual
    intervention).

    2026-12-04: a database already at this version returns after a read-only
    check, with no DDL (the old bootstrap ran ``CREATE INDEX IF NOT EXISTS``
    every time, which takes a SHARE lock on audit_events and queued every
    writer behind any open transaction) and no ledger rewrite. The DDL path
    holds :func:`schema_ddl_lock`, so a booting server and the migration
    runner do not race on a fresh database.
    """
    with conn.cursor() as cur:
        stored = current_ledger_version(cur, "audit_schema_version", AUDIT_TABLES)
    if stored is not None and stored > AUDIT_STORE_SCHEMA_VERSION:
        conn.rollback()
        raise SchemaNewerThanCodeError(_audit_downgrade_message(stored))
    if stored == AUDIT_STORE_SCHEMA_VERSION:
        conn.commit()
        logger.debug("Audit schema is current (version %d)", stored)
        return
    with schema_ddl_lock(conn):
        _ensure_audit_schema_locked(conn)


def _audit_downgrade_message(stored_version: int) -> str:
    return (
        f"Audit schema version {stored_version} is newer than code version "
        f"{AUDIT_STORE_SCHEMA_VERSION}. Cannot downgrade. "
        "Deploy the newer code version or restore from backup."
    )


def _ensure_audit_schema_locked(conn) -> None:
    """Bootstrap DDL, forward steps and the ledger upsert (slow path)."""
    cur = conn.cursor()
    try:
        # Bootstrap tables. Indexes are created after migrations so an
        # existing version-1 table gains venue before its venue index.
        cur.execute(CREATE_AUDIT_EVENTS_TABLE)
        cur.execute(CREATE_AUDIT_SCHEMA_VERSION_TABLE)
        conn.commit()

        # Check existing version
        cur.execute("SELECT version FROM audit_schema_version WHERE id = 1")
        row = cur.fetchone()
        stored_version = row[0] if row else 0

        if stored_version > AUDIT_STORE_SCHEMA_VERSION:
            raise SchemaNewerThanCodeError(_audit_downgrade_message(stored_version))

        if stored_version < AUDIT_STORE_SCHEMA_VERSION:
            _apply_audit_migrations(
                conn, cur, stored_version, AUDIT_STORE_SCHEMA_VERSION
            )

        cur.execute(CREATE_AUDIT_INDEXES)

        # Upsert version
        cur.execute(
            "INSERT INTO audit_schema_version (id, version) VALUES (1, %s) "
            "ON CONFLICT (id) DO UPDATE SET version = EXCLUDED.version, "
            "updated_at = NOW()",
            (AUDIT_STORE_SCHEMA_VERSION,),
        )
        conn.commit()
        logger.info(
            "Audit schema ensured (version %d, migrated from %d)",
            AUDIT_STORE_SCHEMA_VERSION,
            stored_version,
        )
    except RuntimeError:
        conn.rollback()
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()


def _apply_audit_migrations(conn, cur, from_version: int, to_version: int) -> None:
    """Apply sequential migrations between versions.

    Each migration is a function keyed by target version number.
    Add new migrations here as the schema evolves.
    """
    migrations: dict[int, str] = {
        # Version 1: initial schema (tables already created above)
        2: "ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS venue VARCHAR(64) NOT NULL DEFAULT ''",
    }

    for version in range(from_version + 1, to_version + 1):
        sql = migrations.get(version)
        if sql:
            logger.info("Applying audit schema migration to version %d", version)
            cur.execute(sql)
            conn.commit()


class AuditStore:
    """Postgres-backed persistent audit event store.

    ``pool`` (preferred): every call borrows its own connection and ends its
    transaction (umrs.shared.pg_calls). Thread-safe: no connection or
    transaction is shared between calls. The boot-leased ``conn`` it replaced
    sat idle in a read transaction until R-14's reaper killed it; after that
    every write was dropped (logged at debug) and every query fell back to
    the in-memory buffer until a restart.
    """

    def __init__(self, conn=None, *, pool=None) -> None:
        self.conn = conn
        self._calls = PgCalls(pool=pool, conn=conn, label="audit store")

    def write(self, record: dict[str, Any]) -> None:
        """Persist a single audit event record."""
        params = (
            record.get("event_id", ""),
            record.get("schema_version", "1"),
            record.get("ts", time.time()),
            record.get("event", ""),
            record.get("actor", ""),
            record.get("project_id", ""),
            record.get("request_id", ""),
            record.get("venue", ""),
            record.get("outcome", "success"),
            record.get("scope", ""),
            json.dumps(record.get("details", {}), default=str),
        )

        def _insert(cur) -> None:
            cur.execute(
                "INSERT INTO audit_events "
                "(event_id, schema_version, ts, event, actor, project_id, "
                " request_id, venue, outcome, scope, details) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (event_id) DO NOTHING",
                params,
            )

        try:
            self._calls.run(_insert, write=True)
        except Exception as exc:
            # The message of a database error can quote the row: type only.
            logger.warning("Audit row not stored: %s", type(exc).__name__)
            logger.debug("Audit write failed", exc_info=True)

    def query(
        self,
        *,
        request_id: str = "",
        event: str = "",
        actor: str = "",
        project_id: str = "",
        since: float = 0.0,
        until: float = 0.0,
        outcome: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query persisted audit events with indexed filters.

        Parameters
        ----------
        since : float
            Unix timestamp lower bound (inclusive).
        until : float
            Unix timestamp upper bound (inclusive).

        Returns most-recent-first, skipping ``offset`` rows and limited to
        ``limit`` rows.
        """
        # (clause, active, bound value) — one row per indexed filter.
        filters = (
            ("request_id = %s", request_id, request_id),
            ("event LIKE %s", event, f"%{event}%"),
            ("actor = %s", actor, actor),
            ("project_id = %s", project_id, project_id),
            ("ts >= %s", since > 0, since),
            ("ts <= %s", until > 0, until),
            ("outcome = %s", outcome, outcome),
        )
        active = [(clause, value) for clause, on, value in filters if on]
        where = " AND ".join(clause for clause, _ in active) or "TRUE"
        params: list[Any] = [value for _, value in active]
        params.append(min(limit, 500))
        params.append(offset)

        sql = (
            f"SELECT event_id, schema_version, ts, event, actor, project_id, "
            f"request_id, venue, outcome, scope, details "
            f"FROM audit_events WHERE {where} "
            f"ORDER BY ts DESC, event_id DESC LIMIT %s OFFSET %s"
        )

        def _select(cur) -> list[Any]:
            cur.execute(sql, params)
            return cur.fetchall()

        try:
            rows = self._calls.run(_select)
        except Exception:
            logger.debug("Audit query failed", exc_info=True)
            return []

        return [_audit_row_to_record(r) for r in rows]

    def count(self) -> int:
        """Return total number of persisted audit events."""

        def _count(cur) -> int:
            cur.execute("SELECT COUNT(*) FROM audit_events")
            return cur.fetchone()[0]

        try:
            return self._calls.run(_count)
        except Exception:
            logger.debug("Audit count failed", exc_info=True)
            return 0

    def delete_before(self, cutoff_ts: float) -> int:
        """Delete audit events older than cutoff_ts. Returns count deleted."""

        def _delete(cur) -> int:
            cur.execute(
                "DELETE FROM audit_events WHERE ts < %s",
                (cutoff_ts,),
            )
            return cur.rowcount

        try:
            return self._calls.run(_delete, write=True)
        except Exception:
            logger.warning("Audit retention cleanup failed", exc_info=True)
            return 0


def _audit_row_to_record(r: Any) -> dict[str, Any]:
    """Decode current rows and the pre-venue shape used by old readers."""
    has_venue = len(r) > 10
    offset = 1 if has_venue else 0
    details = r[9 + offset]
    return {
        "event_id": r[0],
        "schema_version": r[1],
        "ts": r[2],
        "event": r[3],
        "actor": r[4],
        "project_id": r[5],
        "request_id": r[6],
        "venue": r[7] if has_venue else "",
        "outcome": r[7 + offset],
        "scope": r[8 + offset],
        "details": details if isinstance(details, dict) else {},
    }
