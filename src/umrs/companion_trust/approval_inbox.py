"""Durable approval inbox — psycopg production store, sqlite fallback.

ADR-036 amendment (a) (WP-05 round 1): pending tool-grain approval intents
raised by UMRS-hosted loop drivers, keyed by ``approval_id`` and carrying the
loop / job / attempt they belong to plus the loop owner's ``user_id``. Both
the intent and its terminal decision are rows (migration 0081), so a UMRS
restart neither loses the question nor the answer — the parked loop reads the
recorded decision and continues instead of re-asking.

Sync facade like the trust store (``umrs_r4.trust.store.TrustAllowlistStore``):
HTTP handlers and the engine driver thread call sync methods; tests and
DB-less deployments run on the sqlite3 fallback. One lock serialises every
operation — the store is shared between the driver thread and the request
threadpool on purpose (single chokepoint, honest ``durability``).

Semantics:
- ``request`` is idempotent under ``approval_id`` (rehydration after restart
  returns the existing row, decided or not — decided rows are terminal)
- ``decide`` transitions ``pending → approved|rejected`` exactly once;
  unknown id → ``KeyError``; already decided → ``ValueError``
- ``pending(user_id=…)`` returns the caller's rows plus ownerless rows
  (loops started without a gateway identity); never another owner's rows
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypeVar
from uuid import uuid4

from umrs.shared.pg_calls import PgCalls

from .schema import CREATE_APPROVAL_INBOX_TABLE
from .schema import sqliteify as _sqliteify

_T = TypeVar("_T")

# Decision vocabulary (kept identical to the companion route contract).
APPROVED_DECISIONS = frozenset({"once", "always"})
REJECTED_DECISIONS = frozenset({"no"})
VALID_DECISIONS = APPROVED_DECISIONS | REJECTED_DECISIONS

_COLUMNS = (
    "approval_id",
    "loop_id",
    "iteration",
    "user_id",
    "job_id",
    "attempt_id",
    "action",
    "status",
    "decision",
    "decided_by",
    "decided_at",
    "created_at",
    "deciding_session_id",
)
_SELECT = "SELECT " + ", ".join(_COLUMNS) + " FROM companion_approval_inbox"


def _iso(value: Any) -> str:
    if value is None or value == "":
        return ""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _action_dict(raw: Any) -> dict[str, Any]:
    """JSONB arrives parsed (psycopg) or as text (sqlite)."""
    if isinstance(raw, (str, bytes)):
        raw = json.loads(raw or "{}")
    return dict(raw or {})


def _row_to_record(row: Any) -> dict[str, Any]:
    data = dict(zip(_COLUMNS, list(row)))  # sqlite3.Row / psycopg tuples: positional
    text = {
        k: (data[k] or "")
        for k in (
            "user_id",
            "job_id",
            "attempt_id",
            "decision",
            "decided_by",
        )
    }
    return {
        "id": data["approval_id"],
        "loop_id": data["loop_id"],
        "iteration": int(data["iteration"] or 0),
        "action": _action_dict(data["action"]),
        "status": data["status"],
        "decided_at": _iso(data["decided_at"]),
        "created_at": _iso(data["created_at"]),
        "deciding_session_id": data.get("deciding_session_id") or "",
        **text,
    }


class ApprovalInboxStore:
    """Sync store over a DB-API connection (psycopg or sqlite3).

    ``conn`` may be a plain connection or a pool with ``getconn``/``putconn``
    (preferred on Postgres: every call borrows its own connection).
    Placeholders are written ``%s`` — sqlite needs ``?`` (translated in ``_q``).
    """

    def __init__(self, conn=None, *, path: str | None = None) -> None:
        self._lock = threading.RLock()
        self._pool = conn if hasattr(conn, "getconn") else None
        self._path = path
        if conn is None and path is not None:
            self._conn = sqlite3.connect(path, check_same_thread=False)
            self._sqlite = True
        elif conn is not None and self._pool is None:
            self._conn = conn
            self._sqlite = isinstance(conn, sqlite3.Connection)
        elif self._pool is not None:
            self._conn = None
            self._sqlite = False
        else:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._sqlite = True

        self._init_sqlite_schema()
        self._calls = PgCalls(pool=self._pool, conn=self._conn, label="approval inbox")

    def _init_sqlite_schema(self) -> None:
        if not self._sqlite or self._conn is None:
            return
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_sqliteify(CREATE_APPROVAL_INBOX_TABLE))
        columns = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(companion_approval_inbox)")
        }
        if "deciding_session_id" not in columns:
            self._conn.execute(
                "ALTER TABLE companion_approval_inbox "
                "ADD COLUMN deciding_session_id TEXT NOT NULL DEFAULT ''"
            )
        self._conn.commit()

    @property
    def durability(self) -> str:
        """``postgres`` (durable), ``sqlite`` (file-durable), ``process``."""
        if not self._sqlite:
            return "postgres"
        return "sqlite" if self._path and self._path != ":memory:" else "process"

    # -- plumbing ------------------------------------------------------------ #

    def _run(self, work: Callable[[Any], _T], *, write: bool = False) -> _T:
        """One call, one transaction (umrs.shared.pg_calls), under the lock.

        Reads used to leave the boot-leased connection (shared with the trust
        store) idle in transaction; R-14's reaper killed it and both stores
        failed "connection already closed" until a restart.
        """
        with self._lock:
            return self._calls.run(work, write=write)

    def _q(self, sql: str) -> str:
        if not self._sqlite:
            return sql
        return sql.replace("%s", "?").replace("now()", "datetime('now')")

    def _json_param(self, payload: dict[str, Any]) -> Any:
        if self._sqlite:
            return json.dumps(payload)
        from psycopg2.extras import Json

        return Json(payload)

    def _fetch_one(self, cur, approval_id: str) -> dict[str, Any] | None:
        cur.execute(self._q(_SELECT + " WHERE approval_id = %s"), (approval_id,))
        row = cur.fetchone()
        return _row_to_record(row) if row is not None else None

    # -- API ----------------------------------------------------------------- #

    def request(
        self,
        loop_id: str,
        iteration: int,
        action: dict[str, Any],
        *,
        approval_id: str | None = None,
        user_id: str = "",
        job_id: str = "",
        attempt_id: str = "",
    ) -> dict[str, Any]:
        """Register an approval intent; idempotent when ``approval_id`` is given."""
        approval_id = approval_id or f"appr-{uuid4().hex[:12]}"

        def _insert(cur) -> dict[str, Any] | None:
            cur.execute(
                self._q(
                    "INSERT INTO companion_approval_inbox "
                    "(approval_id, loop_id, iteration, user_id, job_id, attempt_id, action) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (approval_id) DO NOTHING"
                ),
                (
                    approval_id,
                    loop_id,
                    int(iteration),
                    user_id or "",
                    job_id or "",
                    attempt_id or "",
                    self._json_param(dict(action)),
                ),
            )
            return self._fetch_one(cur, approval_id)  # same transaction, then commit

        record = self._run(_insert, write=True)
        assert record is not None  # the row was just inserted or already present
        return record

    def get(self, approval_id: str) -> dict[str, Any] | None:
        return self._run(lambda cur: self._fetch_one(cur, approval_id))

    def pending(
        self, *, loop_id: str | None = None, user_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Pending intents, optionally per loop and/or visible to one owner."""
        sql = _SELECT + " WHERE status = 'pending'"
        params: list[Any] = []
        if loop_id:
            sql += " AND loop_id = %s"
            params.append(loop_id)
        if user_id is not None:
            sql += " AND (user_id = %s OR user_id = '')"
            params.append(user_id)
        sql += " ORDER BY created_at, approval_id"

        def _select(cur) -> list[dict[str, Any]]:
            cur.execute(self._q(sql), tuple(params))
            return [_row_to_record(r) for r in cur.fetchall()]

        return self._run(_select)

    def decide(
        self,
        approval_id: str,
        decision: str,
        decided_by: str,
        deciding_session_id: str = "",
    ) -> dict[str, Any]:
        """Flip a pending intent to approved/rejected. Terminal transitions only."""
        if decision not in VALID_DECISIONS:
            raise ValueError(f"decision must be one of {sorted(VALID_DECISIONS)}")
        status = "approved" if decision in APPROVED_DECISIONS else "rejected"
        now = datetime.now(timezone.utc).isoformat()

        def _update(cur) -> tuple[bool, dict[str, Any] | None]:
            cur.execute(
                self._q(
                    "UPDATE companion_approval_inbox SET status = %s, decision = %s, "
                    "decided_by = %s, deciding_session_id = %s, decided_at = %s "
                    "WHERE approval_id = %s AND status = 'pending'"
                ),
                (status, decision, decided_by, deciding_session_id, now, approval_id),
            )
            changed = (cur.rowcount or 0) > 0
            return changed, self._fetch_one(cur, approval_id)

        changed, record = self._run(_update, write=True)
        if record is None:
            raise KeyError(f"approval not found: {approval_id}")
        if not changed:
            raise ValueError(f"approval {approval_id} already decided")
        return record

    def clear_all(self) -> None:
        """Test utility: wipe every intent."""
        self._run(
            lambda cur: cur.execute("DELETE FROM companion_approval_inbox"), write=True
        )


__all__ = [
    "APPROVED_DECISIONS",
    "REJECTED_DECISIONS",
    "VALID_DECISIONS",
    "ApprovalInboxStore",
]
