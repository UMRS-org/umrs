"""Where host assignments are kept (ADR-098 D-3, slice SH-H3b).

The two backends of ``umrs.hosts.work.HostWork``: in memory (tests, dev) and
Postgres (the migration ``<n>_host_assignments.sql``). They only read, lock and
write rows; every rule is in ``umrs.hosts.work``.

Each call takes the transaction it runs in (``tx``): on Postgres a cursor,
the caller's own (a route spends its host token in the same transaction) or a
new one; in memory a lock. Rows are read ``FOR UPDATE``, and the host's row
before any assignment of that host, so two claims of one host, a claim and a
drain, or an offer and a removal are decided one after the other.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any

ASSIGNMENT_STATES = ("offered", "claimed", "running", "stopping", "ended")
#: Timestamp columns a transition may stamp with the store's clock.
STAMPS = ("claimed_at", "started_at", "reported_at", "stop_requested_at", "ended_at")

_COLUMNS = (
    "assignment_id",
    "venue",
    "host_id",
    "role",
    "session_id",
    "job_id",
    "owner",
    "project",
    "state",
    "sandbox",
    "worker",
    "lease_id",
    "stop_reason",
    "end_reason",
    "offered_at",
    *STAMPS,
)
_LIST = ", ".join(_COLUMNS)


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Assignment:
    """One sandbox placed on an agent host. References only."""

    assignment_id: str
    venue: str
    host_id: str
    session_id: str
    role: str = "session"
    job_id: str = ""
    owner: str = ""
    project: str = ""
    state: str = "offered"
    sandbox: dict[str, Any] = field(default_factory=dict)
    worker: dict[str, Any] = field(default_factory=dict)
    lease_id: str = ""
    stop_reason: str = ""
    end_reason: str = ""
    offered_at: datetime | None = None
    claimed_at: datetime | None = None
    started_at: datetime | None = None
    reported_at: datetime | None = None
    stop_requested_at: datetime | None = None
    ended_at: datetime | None = None

    @property
    def live(self) -> bool:
        return self.state != "ended"


@dataclass(frozen=True)
class HostFacts:
    """What an offer or a claim needs to know of the host, read under lock."""

    state: str
    launch_mode: str
    roles: tuple[str, ...]


def _json_obj(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value or "{}")
    return dict(value or {})


def _assignment(row: Any) -> Assignment:
    data = dict(zip(_COLUMNS, row, strict=True))
    data["sandbox"] = _json_obj(data["sandbox"])
    data["worker"] = _json_obj(data["worker"])
    return Assignment(**data)


# ── memory ────────────────────────────────────────────────────────────────


class MemoryWork:
    """Assignments in this process; host facts come from the registry."""

    def __init__(self, registry: Any) -> None:
        self._registry = registry
        self._rows: dict[str, Assignment] = {}
        self._lock = threading.RLock()

    @contextmanager
    def tx(self, _cur: Any = None) -> Iterator[Any]:
        with self._lock:
            yield None

    def host(self, _tx: Any, _venue: str, host_id: str) -> HostFacts | None:
        record = self._registry.get(host_id)
        if record is None:
            return None
        return HostFacts(record.state, record.launch_mode, tuple(record.roles))

    def insert(self, _tx: Any, item: Assignment) -> bool:
        if self.live_session(None, item.venue, item.session_id) is not None:
            return False
        self._rows[item.assignment_id] = replace(item, offered_at=_now())
        return True

    def one(self, _tx: Any, venue: str, assignment_id: str) -> Assignment | None:
        found = self._rows.get(assignment_id)
        return replace(found) if found and found.venue == venue else None

    def live_session(self, _tx: Any, venue: str, session_id: str) -> Assignment | None:
        for row in self._rows.values():
            if (row.venue, row.session_id) == (venue, session_id) and row.live:
                return replace(row)
        return None

    def latest_session(
        self, _tx: Any, venue: str, session_id: str
    ) -> Assignment | None:
        rows = [
            r
            for r in self._rows.values()
            if (r.venue, r.session_id) == (venue, session_id)
        ]
        return replace(rows[-1]) if rows else None

    def mcp_assignment(
        self,
        _tx: Any,
        venue: str,
        job_id: str,
        project: str,
        host_id: str,
    ) -> Assignment | None:
        rows = [
            r
            for r in self._rows.values()
            if (r.venue, r.job_id, r.project, r.host_id, r.role)
            == (venue, job_id, project, host_id, "mcp")
        ]
        rows.sort(key=lambda r: (r.offered_at, r.assignment_id), reverse=True)
        return replace(rows[0]) if rows else None

    def on_host(
        self,
        _tx: Any,
        venue: str,
        host_id: str,
        states: tuple[str, ...],
        limit: int = 0,
    ) -> list[Assignment]:
        rows = [
            replace(r)
            for r in self._rows.values()
            if (r.venue, r.host_id) == (venue, host_id) and r.state in states
        ]
        rows.sort(key=lambda r: (r.offered_at, r.assignment_id))
        return rows[:limit] if limit else rows

    def older(
        self, _tx: Any, venue: str, state: str, stamp: str, seconds: float
    ) -> list[Assignment]:
        cutoff = _now() - timedelta(seconds=seconds)
        return [
            replace(r)
            for r in self._rows.values()
            if (r.venue, r.state) == (venue, state)
            and (getattr(r, stamp) or cutoff) < cutoff
        ]

    def save(
        self, _tx: Any, item: Assignment, stamps: tuple[str, ...] = ()
    ) -> Assignment:
        now = _now()
        stored = replace(item, **dict.fromkeys(stamps, now))
        self._rows[item.assignment_id] = stored
        return replace(stored)


# ── Postgres ──────────────────────────────────────────────────────────────

_HOST_SQL = (
    "SELECT state, launch_mode, roles FROM hosts WHERE venue = %s AND host_id = %s"
    " FOR UPDATE"
)
# The partial unique index (one live assignment per session) decides a race.
_INSERT_SQL = (
    "INSERT INTO host_assignments (assignment_id, venue, host_id, role, session_id,"
    " job_id, owner, project, sandbox, worker)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)"
    " ON CONFLICT DO NOTHING RETURNING assignment_id"
)
_ONE_SQL = (
    f"SELECT {_LIST} FROM host_assignments WHERE venue = %s AND assignment_id = %s"
    " FOR UPDATE"
)
_SESSION_SQL = (
    f"SELECT {_LIST} FROM host_assignments WHERE venue = %s AND session_id = %s"
    " AND state <> 'ended' FOR UPDATE"
)
# A read: the caller projects it and changes nothing here.
_LATEST_SQL = (
    f"SELECT {_LIST} FROM host_assignments WHERE venue = %s AND session_id = %s"
    " ORDER BY offered_at DESC, assignment_id DESC LIMIT 1"
)
_MCP_ASSIGNMENT_SQL = (
    f"SELECT {_LIST} FROM host_assignments"
    " WHERE venue = %s AND job_id = %s AND project = %s AND host_id = %s"
    " AND role = 'mcp' ORDER BY offered_at DESC, assignment_id DESC LIMIT 1"
)
_ON_HOST_SQL = (
    f"SELECT {_LIST} FROM host_assignments WHERE venue = %s AND host_id = %s"
    " AND state = ANY(%s) ORDER BY offered_at, assignment_id"
)
_SAVE_SQL = (
    "UPDATE host_assignments SET state = %s, lease_id = %s, stop_reason = %s,"
    " end_reason = %s"
)


def _older_sql(stamp: str) -> str:
    """Age on the database clock, the one that wrote ``stamp``."""
    column = stamp if stamp in STAMPS else "offered_at"
    return (
        f"SELECT {_LIST} FROM host_assignments WHERE venue = %s AND state = %s"
        f" AND {column} < now() - make_interval(secs => %s)"
        " ORDER BY offered_at, assignment_id FOR UPDATE"
    )


def _save_sql(stamps: tuple[str, ...]) -> str:
    stamped = "".join(f", {name} = now()" for name in stamps if name in STAMPS)
    return f"{_SAVE_SQL}{stamped} WHERE assignment_id = %s RETURNING {_LIST}"


class PgWork:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    @contextmanager
    def tx(self, cur: Any = None) -> Iterator[Any]:
        """``cur`` when the caller already holds a transaction, else a new
        one, committed at the end and rolled back on an error."""
        if cur is not None:
            yield cur
            return
        conn = self._pool.getconn()
        try:
            with conn.cursor() as own:
                yield own
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def host(self, tx: Any, venue: str, host_id: str) -> HostFacts | None:
        tx.execute(_HOST_SQL, (venue, host_id))
        row = tx.fetchone()
        if row is None:
            return None
        return HostFacts(str(row[0]), str(row[1]), tuple(row[2] or ()))

    def insert(self, tx: Any, item: Assignment) -> bool:
        params = (
            item.assignment_id,
            item.venue,
            item.host_id,
            item.role,
            item.session_id,
            item.job_id,
            item.owner,
            item.project,
            json.dumps(item.sandbox),
            json.dumps(item.worker),
        )
        tx.execute(_INSERT_SQL, params)
        return tx.fetchone() is not None

    def one(self, tx: Any, venue: str, assignment_id: str) -> Assignment | None:
        tx.execute(_ONE_SQL, (venue, assignment_id))
        row = tx.fetchone()
        return _assignment(row) if row else None

    def live_session(self, tx: Any, venue: str, session_id: str) -> Assignment | None:
        tx.execute(_SESSION_SQL, (venue, session_id))
        row = tx.fetchone()
        return _assignment(row) if row else None

    def latest_session(
        self, tx: Any, venue: str, session_id: str
    ) -> Assignment | None:
        tx.execute(_LATEST_SQL, (venue, session_id))
        row = tx.fetchone()
        return _assignment(row) if row else None

    def mcp_assignment(
        self,
        tx: Any,
        venue: str,
        job_id: str,
        project: str,
        host_id: str,
    ) -> Assignment | None:
        tx.execute(_MCP_ASSIGNMENT_SQL, (venue, job_id, project, host_id))
        row = tx.fetchone()
        return _assignment(row) if row else None

    def on_host(
        self, tx: Any, venue: str, host_id: str, states: tuple[str, ...], limit: int = 0
    ) -> list[Assignment]:
        tail = " LIMIT %s FOR UPDATE" if limit else " FOR UPDATE"
        params: tuple[Any, ...] = (venue, host_id, list(states))
        tx.execute(_ON_HOST_SQL + tail, (*params, limit) if limit else params)
        return [_assignment(r) for r in tx.fetchall()]

    def older(
        self, tx: Any, venue: str, state: str, stamp: str, seconds: float
    ) -> list[Assignment]:
        tx.execute(_older_sql(stamp), (venue, state, float(seconds)))
        return [_assignment(r) for r in tx.fetchall()]

    def save(
        self, tx: Any, item: Assignment, stamps: tuple[str, ...] = ()
    ) -> Assignment:
        params = (
            item.state,
            item.lease_id,
            item.stop_reason,
            item.end_reason,
            item.assignment_id,
        )
        tx.execute(_save_sql(stamps), params)
        return _assignment(tx.fetchone())


__all__ = [
    "ASSIGNMENT_STATES",
    "STAMPS",
    "Assignment",
    "HostFacts",
    "MemoryWork",
    "PgWork",
]
