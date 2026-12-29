"""The capability record of a site (migration 0186; ADR-141 D-3).

One record per venue: what the check-up measured, the execution flags and a
digest (:mod:`umrs.server.site_checkup` builds it). A new record replaces the
earlier one; nothing is merged.

Every umrs-front shares ``umrs_db``. A store is bound to one venue and every
statement it runs names that venue, so one front never reads or replaces
another front's record.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable
from typing import Any

COLUMNS = ("venue", "record", "digest", "measured_at", "updated_at")

_GET_SQL = "SELECT record FROM site_capabilities WHERE venue = %s"
_PUT_SQL = (
    "INSERT INTO site_capabilities (venue, record, digest, measured_at)"
    " VALUES (%s, %s::jsonb, %s, %s::timestamptz)"
    " ON CONFLICT (venue) DO UPDATE SET record = EXCLUDED.record,"
    " digest = EXCLUDED.digest, measured_at = EXCLUDED.measured_at,"
    " updated_at = now()"
)


def _record_keys(record: dict[str, Any]) -> tuple[str, str]:
    """The record's digest and measured_at: the two values the table keeps
    beside the record. A record without them is not stored."""
    if not isinstance(record, dict):
        raise TypeError("a capability record is a JSON object")
    digest, measured_at = record.get("digest"), record.get("measured_at")
    if not isinstance(digest, str) or not digest:
        raise ValueError("a capability record needs its digest")
    if not isinstance(measured_at, str) or not measured_at:
        raise ValueError("a capability record needs its measured_at")
    return digest, measured_at


class SiteCapabilityStore:
    """``site_capabilities`` of one venue over a psycopg2 pool (``getconn`` /
    ``putconn``)."""

    def __init__(self, pool: Any, venue: str) -> None:
        if not venue:
            raise ValueError("a site capability store needs its venue (site name)")
        self._pool = pool
        self.venue = venue

    def _rows(self, sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall() if cur.description else []
            conn.commit()
            return list(rows)
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def get(self) -> dict[str, Any] | None:
        """This venue's record, or None when no check-up has stored one."""
        rows = self._rows(_GET_SQL, (self.venue,))
        if not rows:
            return None
        record = rows[0][0]
        # A driver without the JSONB adapter hands the column over as text.
        return json.loads(record) if isinstance(record, str) else record

    def put(self, record: dict[str, Any]) -> None:
        """Store *record* as this venue's record; the earlier one is gone."""
        digest, measured_at = _record_keys(record)
        self._rows(_PUT_SQL, (self.venue, json.dumps(record), digest, measured_at))


class InMemorySiteCapabilityStore:
    """The same two methods over a dict. Pass one ``records`` to several
    venues' stores to model the shared database."""

    def __init__(
        self, venue: str = "", records: dict[str, dict[str, Any]] | None = None
    ) -> None:
        self.venue = venue
        self.records: dict[str, dict[str, Any]] = {} if records is None else records

    def get(self) -> dict[str, Any] | None:
        record = self.records.get(self.venue)
        return copy.deepcopy(record) if record is not None else None

    def put(self, record: dict[str, Any]) -> None:
        _record_keys(record)
        # Through JSON, as the table does: what cannot be stored fails here too.
        self.records[self.venue] = json.loads(json.dumps(record))


# ── factory ───────────────────────────────────────────────────────────────

#: ``venue -> store``; None builds a Postgres store over a lazily created
#: pool. Tests install an ``InMemorySiteCapabilityStore`` factory.
_store_factory: Callable[[str], Any] | None = None
_pool_lock = threading.Lock()
_pool: Any = None


def set_site_capability_store_factory(factory: Callable[[str], Any] | None) -> None:
    """Install (tests) or forget the site capability store factory."""
    global _store_factory
    _store_factory = factory


def _venue() -> str:
    from umrs.admin.user_store import site_venue

    return site_venue()


def _database_configured() -> bool:
    """Whether the process environment names a database at all (the rule of
    the knowledge pool: no variable means no database, not localhost)."""
    from umrs.api._asyncpg_pool import _resolve_knowledge_dsn

    return bool(_resolve_knowledge_dsn()[0])


def _shared_pool() -> Any:
    global _pool
    with _pool_lock:
        if _pool is None:
            from umrs.shared.pg import build_durable_job_db_pool_from_env

            _pool = build_durable_job_db_pool_from_env()
        return _pool


def get_site_capability_store() -> (
    SiteCapabilityStore | InMemorySiteCapabilityStore | None
):
    """This site's capability store. None when the site has no name (records
    are kept per venue) or no database is configured."""
    venue = _venue()
    if _store_factory is not None:
        return _store_factory(venue)
    if not venue or not _database_configured():
        return None
    return SiteCapabilityStore(_shared_pool(), venue)


__all__ = [
    "COLUMNS",
    "InMemorySiteCapabilityStore",
    "SiteCapabilityStore",
    "get_site_capability_store",
    "set_site_capability_store_factory",
]
