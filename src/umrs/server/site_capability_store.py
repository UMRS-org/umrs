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

#: ``venue -> store``; None builds a Postgres store over the process's
#: shared ``umrs_db`` pool. Tests install an ``InMemorySiteCapabilityStore``
#: factory.
_store_factory: Callable[[str], Any] | None = None


def set_site_capability_store_factory(factory: Callable[[str], Any] | None) -> None:
    """Install (tests) or forget the site capability store factory."""
    global _store_factory
    _store_factory = factory


def _venue() -> str:
    from umrs.admin.user_store import site_venue

    return site_venue()


def _shared_pool() -> Any:
    """The pool the site account store uses
    (``umrs.shared.hpc_user_work_access``): one pool per process, so the
    capability record is kept in the database that holds the site accounts,
    whatever environment variables name it."""
    from umrs.shared import hpc_user_work_access

    return hpc_user_work_access._shared_pool()


def get_site_capability_store() -> (
    SiteCapabilityStore | InMemorySiteCapabilityStore | None
):
    """This site's capability store. None when the site has no name (records
    are kept per venue).

    The database is the one of the site account store, decided the same
    way: nothing is read from the environment here to say whether one is
    configured. A database that cannot be reached raises on the first call
    (the driver's own error); the API turns that into a typed refusal.
    """
    venue = _venue()
    if _store_factory is not None:
        return _store_factory(venue)
    if not venue:
        return None
    return SiteCapabilityStore(_shared_pool(), venue)


__all__ = [
    "COLUMNS",
    "InMemorySiteCapabilityStore",
    "SiteCapabilityStore",
    "get_site_capability_store",
    "set_site_capability_store_factory",
]
