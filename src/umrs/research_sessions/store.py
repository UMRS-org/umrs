"""Research-session store — psycopg production store with sqlite3 fallback.

The sync facade mirrors the jobs/MCP stores: HTTP handlers call sync methods;
tests run without a Postgres pool thanks to the sqlite3 fallback (created in a
temp file, or shared memory when ``path=":memory:"``).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from umrs.shared.pg_calls import PgCalls

from .schema import CREATE_LOOPS_TABLE, CREATE_SESSIONS_TABLE

_T = TypeVar("_T")


def _sqliteify(sql: str) -> str:
    """Translate the Postgres DDL to sqlite3 (JSONB→TEXT, strip COMMENTs, etc.)."""
    import re

    # sqlite has no COMMENT ON TABLE syntax — drop the whole statement.
    sql = re.sub(r"COMMENT ON TABLE[^;]*;", "", sql, flags=re.DOTALL)
    return (
        sql.replace("JSONB", "TEXT")
        .replace("TIMESTAMPTZ", "TEXT")
        .replace("DEFAULT now()", "DEFAULT (datetime('now'))")
    )


@dataclass
class SessionLoopLink:
    session_id: str
    loop_id: str
    venue: str = "umrs"
    loop_role: str = "auto"
    attached_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "loop_id": self.loop_id,
            "venue": self.venue,
            "loop_role": self.loop_role,
            "attached_at": self.attached_at,
        }


@dataclass
class ResearchSession:
    session_id: str
    project_id: str
    title: str = ""
    research_goal: str = ""
    status: str = "active"
    authoritative_runtime: str = "umrs"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    archived_at: str | None = None
    loops: list[SessionLoopLink] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "project_id": self.project_id,
            "title": self.title,
            "research_goal": self.research_goal,
            "status": self.status,
            "authoritative_runtime": self.authoritative_runtime,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "archived_at": self.archived_at,
            "loops": [link.to_dict() for link in self.loops],
        }


_SESSION_COLUMNS = [
    "session_id",
    "project_id",
    "title",
    "research_goal",
    "status",
    "authoritative_runtime",
    "metadata",
    "created_at",
    "updated_at",
    "archived_at",
]


def _row_get(row: Any, key: str, columns: list[str], default: Any = None) -> Any:
    """Access one column from either a mapping row (sqlite3.Row/dict_row)
    or a plain tuple from a default psycopg cursor, by position."""
    try:
        return row[key]
    except TypeError:
        if isinstance(row, tuple) and key in columns:
            try:
                return row[columns.index(key)]
            except IndexError:
                return default
        return default
    except (IndexError, KeyError):
        return default


def _coerce_metadata(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if raw:
        return json.loads(raw)
    return {}


def _row_to_session(row: Any) -> ResearchSession:
    def _get(key: str, default: Any = None) -> Any:
        return _row_get(row, key, _SESSION_COLUMNS, default)

    return ResearchSession(
        session_id=_get("session_id", ""),
        project_id=_get("project_id", ""),
        title=_get("title") or "",
        research_goal=_get("research_goal") or "",
        status=_get("status") or "active",
        authoritative_runtime=_get("authoritative_runtime") or "umrs",
        metadata=_coerce_metadata(_get("metadata") or "{}"),
        created_at=str(_get("created_at") or ""),
        updated_at=str(_get("updated_at") or ""),
        archived_at=str(_get("archived_at")) if _get("archived_at") else None,
        loops=[],
    )


# U3 S3d: fn(cursor, session_id, archived_by), run inside the archive transaction.
ArchiveParticipant = Callable[[Any, str, str], None]
ARCHIVED_BY_PATCH = "research-sessions.patch"
DEFAULT_MAX_SESSIONS = 1000


def _registered_participants() -> list[ArchiveParticipant]:
    from umrs.extensions import get_extension_context

    return list(get_extension_context().session_archive_participants)


class SessionStore:
    """Sync store over a DB-API connection (psycopg or sqlite3).

    ``conn`` may be a plain connection or a connection pool with
    ``getconn``/``putconn`` (psycopg.pool-like; preferred on Postgres: every
    call borrows its own connection). Placeholders are written with ``%s`` —
    sqlite needs ``?`` so we translate on the sqlite path.
    """

    def __init__(self, conn: Any | None = None, *, path: str | None = None) -> None:
        self._pool = conn if hasattr(conn, "getconn") else None
        if conn is None and path is not None:
            self._conn = sqlite3.connect(path, check_same_thread=False)
            self._sqlite = True
        elif conn is not None and not hasattr(conn, "getconn"):
            self._conn = conn
            self._sqlite = isinstance(conn, sqlite3.Connection)
        elif self._pool is not None:
            self._conn = None
            self._sqlite = False
        else:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._sqlite = True

        if self._sqlite and self._conn is not None:
            self._conn.row_factory = sqlite3.Row
            # Use the same parser as the caller so non-standard JSON constants
            # such as NaN cannot bypass the pin exemption before LIMIT.
            self._conn.create_function(
                "umrs_session_row_is_pinned",
                1,
                lambda metadata: int(self._row_is_pinned(metadata or "")),
            )
            self._conn.executescript(_sqliteify(CREATE_SESSIONS_TABLE))
            self._conn.executescript(_sqliteify(CREATE_LOOPS_TABLE))
        self._calls = PgCalls(
            pool=self._pool, conn=self._conn, label="research-session store"
        )

    # -- low-level plumbing ------------------------------------------------ #

    def _run(self, work: Callable[[Any], _T], *, write: bool = False) -> _T:
        """One call, one transaction (umrs.shared.pg_calls): writes commit and
        reads end their transaction on both dialects.

        Writes used to commit only on sqlite; on Postgres the sidecar's
        boot-leased connection kept them in an open transaction until R-14's
        idle-in-transaction reaper killed the session and rolled them back
        (and every later call failed "connection already closed").
        """
        return self._calls.run(work, write=write)

    def _fetchall(self, sql: str, params: tuple) -> list[Any]:
        def _select(cur) -> list[Any]:
            cur.execute(self._q(sql), params)
            return cur.fetchall()

        return self._run(_select)

    def _q(self, sql: str) -> str:
        if not self._sqlite:
            return sql
        return sql.replace("%s", "?").replace("now()", "datetime('now')")

    # -- CRUD --------------------------------------------------------------- #

    def create(self, session: ResearchSession) -> ResearchSession:
        def _insert(cur) -> None:
            cur.execute(
                self._q(
                    """INSERT INTO research_sessions
                       (session_id, project_id, title, research_goal, status,
                        authoritative_runtime, metadata)
                       VALUES (%s,%s,%s,%s,%s,%s,%s)"""
                ),
                (
                    session.session_id,
                    session.project_id,
                    session.title,
                    session.research_goal,
                    session.status,
                    session.authoritative_runtime,
                    json.dumps(session.metadata),
                ),
            )
            for link in session.loops:
                self._attach_copy(cur, link)

        self._run(_insert, write=True)
        return session

    def get(self, session_id: str) -> ResearchSession | None:
        def _select(cur) -> ResearchSession | None:
            cur.execute(
                self._q("SELECT * FROM research_sessions WHERE session_id = %s"),
                (session_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            session = _row_to_session(row)
            session.loops = self._list_loops_on(cur, session_id)
            return session

        return self._run(_select)

    def list(
        self, project_id: str | None = None, status: str | None = None
    ) -> list[ResearchSession]:
        sql = "SELECT * FROM research_sessions"
        clauses: list[str] = []
        params: list[Any] = []
        if project_id:
            clauses.append("project_id = %s")
            params.append(project_id)
        if status:
            clauses.append("status = %s")
            params.append(status)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY updated_at DESC"
        return [_row_to_session(r) for r in self._fetchall(sql, tuple(params))]

    def update(
        self,
        session_id: str,
        *,
        title: str | None = None,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchSession | None:
        current = self.get(session_id)
        if current is None:
            return None

        def _update(cur) -> None:
            if title is not None:
                cur.execute(
                    self._q(
                        "UPDATE research_sessions SET title = %s, "
                        "updated_at = now() WHERE session_id = %s"
                    ),
                    (title, session_id),
                )
            if status is not None:
                archived = "now()" if status == "archived" else "NULL"
                cur.execute(
                    self._q(
                        f"UPDATE research_sessions SET status = %s, "
                        f"archived_at = {archived}, updated_at = now() "
                        f"WHERE session_id = %s"
                    ),
                    (status, session_id),
                )
            if metadata is not None:
                cur.execute(
                    self._q(
                        "UPDATE research_sessions SET metadata = %s, "
                        "updated_at = now() WHERE session_id = %s"
                    ),
                    (json.dumps(metadata), session_id),
                )

        self._run(_update, write=True)
        return self.get(session_id)

    def _aged_session_rows(
        self, max_days: int, max_sessions: int = DEFAULT_MAX_SESSIONS
    ) -> list[tuple[str, str]]:
        """Return at most max_sessions aged, non-pinned donor rows."""
        cutoff_sql = (
            "datetime('now', ?)" if self._sqlite else "now() - (%s * interval '1 day')"
        )
        cutoff_param = f"-{max_days} days" if self._sqlite else max_days
        limit_sql = "?" if self._sqlite else "%s"
        # SQLite uses the caller's parser so malformed metadata remains eligible
        # while every Python-truthy pin is excluded before the limit.
        pin_sql = (
            "NOT umrs_session_row_is_pinned(metadata)"
            if self._sqlite
            else "COALESCE(metadata->'pinned', 'null'::jsonb) "
            "IN ('false', 'null', '0', '\"\"', '[]', '{}')"
        )
        return self._fetchall(
            "SELECT session_id, metadata FROM research_sessions "
            "WHERE status != 'archived' "
            f"AND updated_at < {cutoff_sql} AND {pin_sql} "
            f"ORDER BY updated_at ASC LIMIT {limit_sql}",
            (cutoff_param, max_sessions),
        )

    @staticmethod
    def _row_is_pinned(metadata_raw: str) -> bool:
        """metadata.pinned check — false both on blank text and malformed json."""
        if not metadata_raw:
            return False
        import json as _json

        try:
            return bool(_json.loads(metadata_raw).get("pinned"))
        except (ValueError, TypeError):
            return False

    def archive_aged_sessions(
        self,
        *,
        max_days: int,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        participants: list[ArchiveParticipant] | None = None,
    ) -> list[str]:
        """Archive non-archived sessions older than max_days via the ADR-035
        item-8 cascade (ONE transaction per session: the archive plus every
        archive participant, e.g. the r4 trust revoke + tombstone).

        Rules:
        - max_days <= 0 → no-op (nothing archives without an explicit policy).
        - max_sessions bounds the aged rows fetched for this attempt.
        - Pinned rows (metadata.pinned = true) are exempt.
        - Already-archived rows are good, never re-cascaded (idempotent side).
        """
        if type(max_sessions) is not int or max_sessions <= 0:
            raise ValueError("max_sessions must be a positive integer")
        if max_days <= 0:
            return []
        ids: list[str] = []
        for session_id, metadata_raw in self._aged_session_rows(max_days, max_sessions):
            if self._row_is_pinned(metadata_raw or ""):
                continue
            session = self.archive_with_cascade(session_id, participants=participants)
            if session is not None:
                ids.append(session_id)
        return ids

    def archive_with_cascade(
        self,
        session_id: str,
        *,
        archived_by: str = ARCHIVED_BY_PATCH,
        participants: list[ArchiveParticipant] | None = None,
    ) -> ResearchSession | None:
        """Archive a session AND run every archive participant in ONE
        transaction (borrow → update → participants on the same cursor → commit).

        ADR-035 item-8: lifecycle consequences of a server-owned object are
        enforced where the object lives. A crash between archive and revoke
        would leave live grants on a dead session — exactly the state this
        exists to prevent, hence the shared commit.

        U3 S3d: participants come from the enabled extensions
        (``add_session_archive_participant``; r4: the trust revoke and the
        session tombstone) unless given explicitly.
        """
        run_participants = (
            _registered_participants() if participants is None else list(participants)
        )

        def _archive(cur) -> None:
            cur.execute(
                self._q(
                    "UPDATE research_sessions SET status = %s, "
                    "archived_at = now(), updated_at = now() "
                    "WHERE session_id = %s"
                ),
                ("archived", session_id),
            )
            for participant in run_participants:
                participant(cur, session_id, archived_by)

        # One transaction or not at all: anything between update and revoke
        # must not leave a live grant on a dead session (and vice versa) —
        # a raise rolls back the transaction _run opened, nothing commits.
        self._run(_archive, write=True)
        return self.get(session_id)

    def attach_loop(self, link: SessionLoopLink) -> None:
        def _insert(cur) -> None:
            self._attach_copy(cur, link)
            cur.execute(
                self._q(
                    "UPDATE research_sessions SET updated_at = now() WHERE session_id = %s"
                ),
                (link.session_id,),
            )

        self._run(_insert, write=True)

    def detach_loop(self, session_id: str, loop_id: str) -> None:
        def _delete(cur) -> None:
            cur.execute(
                self._q(
                    "DELETE FROM research_session_loops WHERE session_id = %s AND loop_id = %s"
                ),
                (session_id, loop_id),
            )

        self._run(_delete, write=True)

    def list_loops(self, session_id: str) -> list[SessionLoopLink]:
        return self._run(lambda cur: self._list_loops_on(cur, session_id))

    def session_for_loop(self, loop_id: str) -> SessionLoopLink | None:
        rows = self._fetchall(
            "SELECT * FROM research_session_loops WHERE loop_id = %s "
            "ORDER BY attached_at DESC LIMIT 1",
            (loop_id,),
        )
        return _row_to_link(rows[0]) if rows else None

    # -- helpers ------------------------------------------------------------ #

    def _attach_copy(self, cur, link: SessionLoopLink) -> None:
        cur.execute(
            self._q(
                """INSERT INTO research_session_loops
                   (session_id, loop_id, venue, loop_role)
                   VALUES (%s,%s,%s,%s)
                   ON CONFLICT (session_id, loop_id) DO NOTHING"""
            ),
            (link.session_id, link.loop_id, link.venue, link.loop_role),
        )

    def _list_loops_on(self, cur, session_id: str) -> list[SessionLoopLink]:
        cur.execute(
            self._q(
                "SELECT * FROM research_session_loops WHERE session_id = %s ORDER BY attached_at"
            ),
            (session_id,),
        )
        return [_row_to_link(r) for r in cur.fetchall()]


_LINK_COLUMNS = ["session_id", "loop_id", "venue", "loop_role", "attached_at"]


def _row_to_link(row: Any) -> SessionLoopLink:
    def _get(key: str, default: Any = "") -> Any:
        return _row_get(row, key, _LINK_COLUMNS, default)

    attached = _get("attached_at")
    return SessionLoopLink(
        session_id=_get("session_id"),
        loop_id=_get("loop_id"),
        venue=_get("venue") or "umrs",
        loop_role=_get("loop_role") or "auto",
        attached_at=str(attached) if attached else "",
    )
