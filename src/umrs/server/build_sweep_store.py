"""The records of toolchain sweeps (migration 0190; ADR-141 D-6).

One row per sweep: who committed it, for which workflow version, the bound
the person confirmed, and which build jobs are its members. A row holds ids
only. It is not a job store: the state of a job, its attempts and its build
receipt are read from the job store, never from here, and
:func:`checked_record` refuses a record that carries anything else.

A sweep committed again keeps its row: only ``members`` is written again
(the job ids of members queued by the later commit), and only by the person
and project the row belongs to.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

COLUMNS = (
    "sweep_id",
    "project_id",
    "user_id",
    "workflow_name",
    "version",
    "created_at",
    "bound",
    "members",
)
#: The columns a caller gives; ``created_at`` is the table's own.
GIVEN = tuple(name for name in COLUMNS if name != "created_at")
TEXT_COLUMNS = ("sweep_id", "project_id", "user_id", "workflow_name", "version")
MEMBER_KEYS = ("label", "job_id", "plan_id", "build_id")
BOUND_KEYS = ("builds", "cpus", "seconds_each", "cpu_seconds_total")
MAX_LIST = 200

_SELECT = f"SELECT {', '.join(COLUMNS)} FROM build_sweeps"
_GET_SQL = f"{_SELECT} WHERE sweep_id = %s"
_PUT_SQL = (
    f"INSERT INTO build_sweeps ({', '.join(GIVEN)})"
    " VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)"
    " ON CONFLICT (sweep_id) DO UPDATE SET members = EXCLUDED.members"
    " WHERE build_sweeps.project_id = EXCLUDED.project_id"
    " AND build_sweeps.user_id = EXCLUDED.user_id"
)
_ORDER = " ORDER BY created_at DESC, sweep_id LIMIT %s"
#: The optional filters of a list, in the order their values are given.
_FILTERS = ("user_id", "workflow_name")


def list_sql(*filters: str) -> str:
    """The list statement for a project and the named *filters*."""
    where = " AND ".join(f"{name} = %s" for name in ("project_id", *filters))
    return f"{_SELECT} WHERE {where}{_ORDER}"


def _given_filters(values: tuple[str | None, ...]) -> dict[str, str]:
    pairs = zip(_FILTERS, values, strict=True)
    return {name: value for name, value in pairs if value is not None}


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _exactly(value: Any, keys: tuple[str, ...], what: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{what} holds exactly {list(keys)}")
    return value


def _is_id(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _checked_member(member: Any) -> dict[str, Any]:
    """One member: exactly :data:`MEMBER_KEYS`, ids as text, ``job_id`` text
    or None (a member whose job was not queued)."""
    held = _exactly(member, MEMBER_KEYS, "a sweep member")
    if not all(_is_id(held[key]) for key in ("label", "plan_id", "build_id")):
        raise ValueError("a sweep member needs its label, plan_id and build_id")
    if held["job_id"] is not None and not _is_id(held["job_id"]):
        raise ValueError("a sweep member's job_id is a job id or null")
    return {key: held[key] for key in MEMBER_KEYS}


def _checked_members(members: Any) -> list[dict[str, Any]]:
    if not isinstance(members, list) or not members:
        raise ValueError("a sweep record needs its members")
    return [_checked_member(member) for member in members]


def _checked_bound(bound: Any) -> dict[str, int]:
    held = _exactly(bound, BOUND_KEYS, "a sweep's bound")
    if not all(_is_count(held[key]) for key in BOUND_KEYS):
        raise ValueError("a sweep's bound holds integers")
    return {key: held[key] for key in BOUND_KEYS}


def _checked_texts(record: dict[str, Any]) -> dict[str, Any]:
    if not all(isinstance(record[key], str) for key in TEXT_COLUMNS):
        raise ValueError("a sweep record's ids and names are text")
    if not record["sweep_id"] or not record["user_id"]:
        raise ValueError("a sweep record needs its sweep_id and user_id")
    return {key: record[key] for key in TEXT_COLUMNS}


def checked_record(record: Any) -> dict[str, Any]:
    """*record* with exactly the given columns (:data:`GIVEN`): five texts,
    the bound and the member ids. Anything else is refused, so nothing of a
    job's state can be kept here."""
    held = _exactly(record, GIVEN, "a sweep record")
    checked = _checked_texts(held)
    checked["bound"] = _checked_bound(held["bound"])
    checked["members"] = _checked_members(held["members"])
    return checked


def _json(value: Any) -> Any:
    """A JSONB column as an object: a driver without the JSONB adapter hands
    the column over as text."""
    return json.loads(value) if isinstance(value, str) else value


def _stamp(value: Any) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value or "")


def _from_row(row: tuple[Any, ...]) -> dict[str, Any]:
    record = dict(zip(COLUMNS, row, strict=True))
    record["created_at"] = _stamp(record["created_at"])
    record["bound"] = _json(record["bound"])
    record["members"] = _json(record["members"])
    return record


def _limit(limit: int) -> int:
    return max(1, min(int(limit), MAX_LIST))


class BuildSweepStore:
    """``build_sweeps`` over a psycopg2 pool (``getconn`` / ``putconn``)."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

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

    def get(self, sweep_id: str) -> dict[str, Any] | None:
        """The sweep's record, or None."""
        rows = self._rows(_GET_SQL, (sweep_id,))
        return _from_row(rows[0]) if rows else None

    def put(self, record: dict[str, Any]) -> None:
        """Store *record*. A sweep that has a row keeps it: its members are
        written again when the row is this person's in this project."""
        held = checked_record(record)
        texts = tuple(held[key] for key in TEXT_COLUMNS)
        params = (*texts, json.dumps(held["bound"]), json.dumps(held["members"]))
        self._rows(_PUT_SQL, params)

    def list_for(
        self,
        project_id: str,
        user_id: str | None = None,
        *,
        workflow_name: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """The sweeps of *project_id*, newest first; of one person and of
        one workflow when those are given."""
        given = _given_filters((user_id, workflow_name))
        params = (project_id, *given.values(), _limit(limit))
        rows = self._rows(list_sql(*given), params)
        return [_from_row(row) for row in rows]


def _owner(record: dict[str, Any]) -> tuple[str, str]:
    return record["project_id"], record["user_id"]


class InMemoryBuildSweepStore:
    """The same methods over one dict. Pass one ``records`` to several stores
    to model the shared database."""

    def __init__(self, records: dict[str, dict[str, Any]] | None = None) -> None:
        self.records: dict[str, dict[str, Any]] = {} if records is None else records
        self._lock = threading.RLock()

    def get(self, sweep_id: str) -> dict[str, Any] | None:
        record = self.records.get(sweep_id)
        return copy.deepcopy(record) if record is not None else None

    def put(self, record: dict[str, Any]) -> None:
        # Through JSON, as the table does: what cannot be stored fails here too.
        held = json.loads(json.dumps(checked_record(record)))
        with self._lock:
            earlier = self.records.get(held["sweep_id"])
            if earlier is None:
                stamp = datetime.now(timezone.utc).isoformat()
                self.records[held["sweep_id"]] = {**held, "created_at": stamp}
            elif _owner(earlier) == _owner(held):
                earlier["members"] = held["members"]

    def list_for(
        self,
        project_id: str,
        user_id: str | None = None,
        *,
        workflow_name: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        wanted = {"project_id": project_id, **_given_filters((user_id, workflow_name))}
        held = [r for r in self.records.values() if wanted.items() <= r.items()]
        newest = sorted(held, key=lambda r: r["sweep_id"])
        newest = sorted(newest, key=lambda r: r["created_at"], reverse=True)
        return copy.deepcopy(newest[: _limit(limit)])


# ── factory ───────────────────────────────────────────────────────────────

#: None builds a Postgres store over the process's shared ``umrs_db`` pool.
#: Tests install an ``InMemoryBuildSweepStore`` factory.
_store_factory: Callable[[], Any] | None = None


def set_build_sweep_store_factory(factory: Callable[[], Any] | None) -> None:
    """Install (tests) or forget the build sweep store factory."""
    global _store_factory
    _store_factory = factory


def _shared_pool() -> Any:
    """The pool of the site account store and the capability record
    (``umrs.shared.hpc_user_work_access``): the durable job database, so a
    sweep's row lies beside the jobs it names."""
    from umrs.shared import hpc_user_work_access

    return hpc_user_work_access._shared_pool()


def get_build_sweep_store() -> BuildSweepStore | InMemoryBuildSweepStore:
    """The build sweep store. A database that cannot be reached raises (the
    driver's own error) here or on the first call; the API turns that into a
    typed refusal."""
    if _store_factory is not None:
        return _store_factory()
    return BuildSweepStore(_shared_pool())


__all__ = [
    "BOUND_KEYS",
    "COLUMNS",
    "GIVEN",
    "MEMBER_KEYS",
    "BuildSweepStore",
    "InMemoryBuildSweepStore",
    "checked_record",
    "get_build_sweep_store",
    "list_sql",
    "set_build_sweep_store_factory",
]
