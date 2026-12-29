"""The capability record of a site (migration 0186; ADR-141 D-3).

One record per venue: what the check-up measured, the execution flags and a
digest (:mod:`umrs.server.site_checkup` builds it). A new record replaces the
earlier one; nothing is merged.

A check-up round (ADR-141 slice 2; migration 0187) keeps its private progress
in the ``checkup`` column of the same row: job ids, workdirs and wall-clock
times. ``start_round`` writes the record and the progress in one statement,
``amend`` changes both under the row lock, and ``get`` never reads the
progress, so nothing of it is served.

Every umrs-front shares ``umrs_db``. A store is bound to one venue and every
statement it runs names that venue, so one front never reads or replaces
another front's record.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

COLUMNS = ("venue", "record", "digest", "measured_at", "updated_at")
#: The private column of a check-up round (migration 0187).
ROUND_COLUMN = "checkup"
#: A round still marked running after this long has lost its driver: the
#: next check-up takes the row over.
ROUND_EXPIRY_SEC = 2400
#: The shortest time between the starts of two rounds of one venue.
MIN_ROUND_INTERVAL_SEC = 600

Change = Callable[
    [dict[str, Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]
]

_GET_SQL = "SELECT record FROM site_capabilities WHERE venue = %s"
_PUT_SQL = (
    "INSERT INTO site_capabilities (venue, record, digest, measured_at)"
    " VALUES (%s, %s::jsonb, %s, %s::timestamptz)"
    " ON CONFLICT (venue) DO UPDATE SET record = EXCLUDED.record,"
    " digest = EXCLUDED.digest, measured_at = EXCLUDED.measured_at,"
    " updated_at = now()"
)
_PROGRESS_SQL = f"SELECT {ROUND_COLUMN} FROM site_capabilities WHERE venue = %s"
#: The row is written when it holds no round, when its running round started
#: at or before the first bound, or when its finished round started at or
#: before the second. A start time that is not a number counts as 0.
_START_SQL = (
    f"INSERT INTO site_capabilities (venue, record, digest, measured_at, {ROUND_COLUMN})"
    " VALUES (%s, %s::jsonb, %s, %s::timestamptz, %s::jsonb)"
    " ON CONFLICT (venue) DO UPDATE SET record = EXCLUDED.record,"
    " digest = EXCLUDED.digest, measured_at = EXCLUDED.measured_at,"
    f" {ROUND_COLUMN} = EXCLUDED.{ROUND_COLUMN}, updated_at = now()"
    f" WHERE COALESCE(CASE WHEN jsonb_typeof(site_capabilities.{ROUND_COLUMN}->'started_at')"
    f" = 'number' THEN (site_capabilities.{ROUND_COLUMN}->>'started_at')::float8 END, 0)"
    f" <= CASE WHEN site_capabilities.{ROUND_COLUMN}->>'state' = 'running'"
    " THEN %s::float8 ELSE %s::float8 END"
    " RETURNING venue"
)
_LOCK_SQL = (
    f"SELECT record, {ROUND_COLUMN} FROM site_capabilities WHERE venue = %s FOR UPDATE"
)
_AMEND_SQL = (
    f"UPDATE site_capabilities SET record = %s::jsonb, digest = %s, {ROUND_COLUMN} = %s::jsonb,"
    " updated_at = now() WHERE venue = %s"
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


def _started_at(progress: dict[str, Any]) -> float:
    started = progress.get("started_at")
    if isinstance(started, bool) or not isinstance(started, (int, float)):
        return 0.0
    return float(started)


def round_block(progress: dict[str, Any] | None, *, now: float) -> str:
    """Why a new round may not start over *progress*: ``running`` (a round
    younger than ``ROUND_EXPIRY_SEC`` is running), ``too_soon`` (the last
    round started less than ``MIN_ROUND_INTERVAL_SEC`` ago) or "". This is
    the rule ``_START_SQL`` states in its WHERE clause."""
    if not isinstance(progress, dict):
        return ""
    age = now - _started_at(progress)
    if progress.get("state") == "running":
        return "running" if age < ROUND_EXPIRY_SEC else ""
    return "too_soon" if age < MIN_ROUND_INTERVAL_SEC else ""


def _round_keys(progress: dict[str, Any]) -> str:
    """The round id of *progress*; a progress without one is not stored."""
    if not isinstance(progress, dict):
        raise TypeError("a round's progress is a JSON object")
    round_id = progress.get("round")
    if not isinstance(round_id, str) or not round_id:
        raise ValueError("a round's progress needs its round")
    return round_id


def _is_round(progress: Any, round_id: str) -> bool:
    return isinstance(progress, dict) and progress.get("round") == round_id


def _json(value: Any) -> Any:
    """A JSONB column as an object: a driver without the JSONB adapter hands
    the column over as text."""
    return json.loads(value) if isinstance(value, str) else value


class SiteCapabilityStore:
    """``site_capabilities`` of one venue over a psycopg2 pool (``getconn`` /
    ``putconn``)."""

    def __init__(self, pool: Any, venue: str) -> None:
        if not venue:
            raise ValueError("a site capability store needs its venue (site name)")
        self._pool = pool
        self.venue = venue

    @contextmanager
    def _cursor(self) -> Iterator[Any]:
        """One transaction on a leased connection: committed when the block
        ends, rolled back when it raises."""
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def _rows(self, sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        with self._cursor() as cur:
            cur.execute(sql, params)
            return list(cur.fetchall()) if cur.description else []

    def get(self) -> dict[str, Any] | None:
        """This venue's record, or None when no check-up has stored one."""
        rows = self._rows(_GET_SQL, (self.venue,))
        return _json(rows[0][0]) if rows else None

    def put(self, record: dict[str, Any]) -> None:
        """Store *record* as this venue's record; the earlier one is gone."""
        digest, measured_at = _record_keys(record)
        self._rows(_PUT_SQL, (self.venue, json.dumps(record), digest, measured_at))

    def progress(self) -> dict[str, Any] | None:
        """The private progress of this venue's last round, or None. It holds
        job ids and workdirs: no route serves it."""
        rows = self._rows(_PROGRESS_SQL, (self.venue,))
        return _json(rows[0][0]) if rows else None

    def start_round(
        self, record: dict[str, Any], progress: dict[str, Any], *, now: float
    ) -> str:
        """Store *record* and *progress* as a new round, in one statement:
        ``started``, or ``running`` / ``too_soon`` (:func:`round_block`) with
        nothing written."""
        digest, measured_at = _record_keys(record)
        _round_keys(progress)
        params = (
            self.venue,
            json.dumps(record),
            digest,
            measured_at,
            json.dumps(progress),
            now - ROUND_EXPIRY_SEC,
            now - MIN_ROUND_INTERVAL_SEC,
        )
        if self._rows(_START_SQL, params):
            return "started"
        # The statement wrote nothing: the stored round says which refusal
        # this is. A round that ended in between still reads as one.
        return round_block(self.progress(), now=now) or "running"

    def amend(self, round_id: str, change: Change) -> bool:
        """Change the record and the progress of round *round_id* together,
        with the row locked. False, with nothing written, when the stored
        progress is of another round. The ``measured_at`` column stays."""
        with self._cursor() as cur:
            cur.execute(_LOCK_SQL, (self.venue,))
            rows = cur.fetchall()
            stored = [_json(value) for value in rows[0]] if rows else [None, None]
            if not _is_round(stored[1], round_id):
                return False
            record, progress = change(stored[0], stored[1])
            digest, _ = _record_keys(record)
            _round_keys(progress)
            params = (json.dumps(record), digest, json.dumps(progress), self.venue)
            cur.execute(_AMEND_SQL, params)
        return True


#: Stands for the row lock: the in-memory stores of one process share it.
_MEMORY_LOCK = threading.RLock()


class InMemorySiteCapabilityStore:
    """The same methods over two dicts. Pass one ``records`` (and one
    ``rounds``) to several venues' stores to model the shared database."""

    def __init__(
        self,
        venue: str = "",
        records: dict[str, dict[str, Any]] | None = None,
        rounds: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.venue = venue
        self.records: dict[str, dict[str, Any]] = {} if records is None else records
        self.rounds: dict[str, dict[str, Any]] = {} if rounds is None else rounds

    def get(self) -> dict[str, Any] | None:
        record = self.records.get(self.venue)
        return copy.deepcopy(record) if record is not None else None

    def put(self, record: dict[str, Any]) -> None:
        _record_keys(record)
        # Through JSON, as the table does: what cannot be stored fails here too.
        self.records[self.venue] = json.loads(json.dumps(record))

    def progress(self) -> dict[str, Any] | None:
        progress = self.rounds.get(self.venue)
        return copy.deepcopy(progress) if progress is not None else None

    def start_round(
        self, record: dict[str, Any], progress: dict[str, Any], *, now: float
    ) -> str:
        _record_keys(record)
        _round_keys(progress)
        with _MEMORY_LOCK:
            block = round_block(self.rounds.get(self.venue), now=now)
            if not block:
                self.records[self.venue] = json.loads(json.dumps(record))
                self.rounds[self.venue] = json.loads(json.dumps(progress))
        return block or "started"

    def amend(self, round_id: str, change: Change) -> bool:
        with _MEMORY_LOCK:
            if not _is_round(self.rounds.get(self.venue), round_id):
                return False
            record, progress = change(self.get(), self.progress())
            _record_keys(record)
            _round_keys(progress)
            self.records[self.venue] = json.loads(json.dumps(record))
            self.rounds[self.venue] = json.loads(json.dumps(progress))
        return True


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
    "MIN_ROUND_INTERVAL_SEC",
    "ROUND_COLUMN",
    "ROUND_EXPIRY_SEC",
    "InMemorySiteCapabilityStore",
    "SiteCapabilityStore",
    "get_site_capability_store",
    "round_block",
    "set_site_capability_store_factory",
]
