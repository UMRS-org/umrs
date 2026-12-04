"""Release and lease state of run-started endpoints (ADR-123 slice 2).

A workflow step's ``endpoint.keep: run`` asks that an endpoint its run
started stops once the run no longer needs it. This store holds that state,
OUTSIDE the registry row: the Postgres registry upserts a row's metadata
whole, so another process's ``mark_used`` or status write would erase
anything kept there (migration 0155).

* **Release row** (one per physical job, :func:`physical_job_id`): written
  only by :meth:`RunReleaseStore.mark_run_started`, for a row the run's
  ensure provably started (``keep: run``). ``state``: ``run`` (released when
  the run is done), ``kept`` (a person kept it; never released by a run),
  ``releasing`` (claimed by the janitor, being stopped).
* **Lease** (one per run dispatch and job): a run still wants the job. Only
  a lease of the release row's own project blocks :meth:`claim`; a lease is
  written only where a release row exists (``untracked`` otherwise), so
  leases never pile up on rows nothing will release.

Runners only write interest (leases); the janitor claims and stops. Every
mutation of one job locks its release row first (Postgres ``SELECT ... FOR
UPDATE``; the memory store one process lock), so a lease added after a claim
sees ``releasing`` and a claim never wins over a lease added before it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

#: Release states (migration 0155 CHECK).
RUN = "run"
KEPT = "kept"
RELEASING = "releasing"

#: :meth:`RunReleaseStore.add_lease` answers.
LEASE_OK = "ok"
LEASE_UNTRACKED = "untracked"
LEASE_RELEASING = "releasing"

#: The run's ``keep`` that asks for a release row.
KEEP_RUN = "run"

#: Row metadata naming the run that started the row: display only, the
#: release row is the authority (only its owner, managers, admins see it).
STARTED_BY_RUN_KEY = "started_by_run"

_MIGRATION = (
    Path(__file__).resolve().parents[1]
    / "migrations"
    / ("0155_endpoint_run_release.sql")
)


class RunReleasing(RuntimeError):
    """The job is being released (claimed by the janitor): too late to keep."""


def physical_job_id(row: Any) -> str:
    """The job a row's GPUs belong to: a co-served row's primary, else itself."""
    from .co_serve import CO_SERVED_BY_KEY

    primary = (getattr(row, "metadata", None) or {}).get(CO_SERVED_BY_KEY)
    return str(primary or row.job_id)


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class ReleaseRow:
    job_id: str
    started_by_run: str
    dispatch_token: str
    owner_id: str
    project_id: str
    state: str
    kept_by: str | None = None
    reason: str | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True)
class Lease:
    job_id: str
    execution_id: str
    dispatch_token: str
    project_id: str
    leased_at: datetime | None = None
    unknown_since: datetime | None = None


class RunReleaseStore(Protocol):
    def mark_run_started(
        self,
        job_id: str,
        execution_id: str,
        token: str,
        owner_id: str,
        project_id: str,
        keep: str,
        *,
        lease: bool = False,
    ) -> None: ...

    def add_lease(
        self, job_id: str, execution_id: str, token: str, project_id: str
    ) -> str: ...

    def drop_lease(self, job_id: str, execution_id: str, token: str) -> None: ...

    def drop_leases_of(self, execution_id: str, token: str) -> list[str]: ...

    def keep(self, job_id: str, user: str, reason: str) -> str | None: ...

    def claim(self, job_id: str) -> bool: ...

    def get(self, job_id: str) -> ReleaseRow | None: ...

    def leases(self, job_id: str) -> list[Lease]: ...

    def views(self, job_ids: Iterable[str]) -> dict[str, tuple[str, int]]: ...

    def run_rows(self) -> list[ReleaseRow]: ...

    def releasing_rows(self) -> list[ReleaseRow]: ...

    def set_unknown_since(
        self, job_id: str, execution_id: str, token: str, when: datetime | None
    ) -> None: ...

    def prune_lease(self, job_id: str, execution_id: str, token: str) -> None: ...

    def forget(self, job_id: str) -> None: ...


def _kept(row: ReleaseRow, user: str, reason: str) -> ReleaseRow:
    """``run`` -> ``kept`` (by *user*); ``kept`` stays as it was."""
    if row.state == RELEASING:
        raise RunReleasing(f"endpoint {row.job_id} is being released")
    if row.state == KEPT:
        return row
    return replace(row, state=KEPT, kept_by=user, reason=reason, updated_at=_now())


# ── memory ──────────────────────────────────────────────────────────────


class MemoryRunReleaseStore:
    """One process's store (the in-memory registry's companion)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._releases: dict[str, ReleaseRow] = {}
        self._leases: dict[tuple[str, str, str], Lease] = {}

    def mark_run_started(
        self,
        job_id: str,
        execution_id: str,
        token: str,
        owner_id: str,
        project_id: str,
        keep: str,
        *,
        lease: bool = False,
    ) -> None:
        """The release row (``keep: run`` only); with *lease*, the starting
        run's lease too, under the same lock, so no janitor pass can claim
        the row between the two (a row with no lease yet)."""
        if keep != KEEP_RUN:
            return
        row = ReleaseRow(
            job_id, execution_id, token, owner_id, project_id, RUN, updated_at=_now()
        )
        with self._lock:
            self._releases.setdefault(job_id, row)
            if lease:
                self._lease_locked(job_id, execution_id, token, project_id)

    def _lease_locked(
        self, job_id: str, execution_id: str, token: str, project_id: str
    ) -> str:
        row = self._releases.get(job_id)
        if row is None:
            return LEASE_UNTRACKED
        if row.state == RELEASING:
            return LEASE_RELEASING
        key = (job_id, execution_id, token)
        if key not in self._leases:
            self._leases[key] = Lease(
                job_id, execution_id, token, project_id, leased_at=_now()
            )
        return LEASE_OK

    def add_lease(
        self, job_id: str, execution_id: str, token: str, project_id: str
    ) -> str:
        with self._lock:
            return self._lease_locked(job_id, execution_id, token, project_id)

    def drop_lease(self, job_id: str, execution_id: str, token: str) -> None:
        with self._lock:
            self._leases.pop((job_id, execution_id, token), None)

    prune_lease = drop_lease

    def drop_leases_of(self, execution_id: str, token: str) -> list[str]:
        with self._lock:
            gone = [k for k in self._leases if k[1:] == (execution_id, token)]
            for key in gone:
                del self._leases[key]
        return sorted({key[0] for key in gone})

    def keep(self, job_id: str, user: str, reason: str) -> str | None:
        with self._lock:
            row = self._releases.get(job_id)
            if row is None:
                return None
            self._releases[job_id] = _kept(row, user, reason)
            return KEPT

    def _blocked(self, row: ReleaseRow) -> bool:
        return any(
            lease.job_id == row.job_id and lease.project_id == row.project_id
            for lease in self._leases.values()
        )

    def claim(self, job_id: str) -> bool:
        with self._lock:
            row = self._releases.get(job_id)
            if row is None or row.state != RUN or self._blocked(row):
                return False
            self._releases[job_id] = replace(row, state=RELEASING, updated_at=_now())
            return True

    def get(self, job_id: str) -> ReleaseRow | None:
        with self._lock:
            return self._releases.get(job_id)

    def leases(self, job_id: str) -> list[Lease]:
        with self._lock:
            return [lease for lease in self._leases.values() if lease.job_id == job_id]

    def views(self, job_ids: Iterable[str]) -> dict[str, tuple[str, int]]:
        wanted = set(job_ids)
        with self._lock:
            counts = {job: 0 for job in wanted if job in self._releases}
            for lease in self._leases.values():
                if lease.job_id in counts:
                    counts[lease.job_id] += 1
            return {job: (self._releases[job].state, n) for job, n in counts.items()}

    def _rows_in(self, state: str) -> list[ReleaseRow]:
        with self._lock:
            return [row for row in self._releases.values() if row.state == state]

    def run_rows(self) -> list[ReleaseRow]:
        return self._rows_in(RUN)

    def releasing_rows(self) -> list[ReleaseRow]:
        return self._rows_in(RELEASING)

    def set_unknown_since(
        self, job_id: str, execution_id: str, token: str, when: datetime | None
    ) -> None:
        key = (job_id, execution_id, token)
        with self._lock:
            lease = self._leases.get(key)
            if lease is not None:
                self._leases[key] = replace(lease, unknown_since=when)

    def forget(self, job_id: str) -> None:
        with self._lock:
            self._releases.pop(job_id, None)
            for key in [k for k in self._leases if k[0] == job_id]:
                del self._leases[key]


# ── Postgres ────────────────────────────────────────────────────────────

_RELEASE_COLUMNS = (
    "job_id, started_by_run, dispatch_token, owner_id, project_id, state, "
    "kept_by, reason, updated_at"
)
_LEASE_COLUMNS = (
    "job_id, execution_id, dispatch_token, project_id, leased_at, unknown_since"
)


class PgRunReleaseStore:
    """The store over migration 0155's tables, scoped to one venue.

    One connection per store, used under a process lock; every mutation is
    one transaction that first locks the job's release row (``FOR UPDATE``),
    which serializes lease, claim and keep across processes too. The tables
    are created (idempotently, from the migration file) on first use unless
    read-only, as the registry backend creates its own table.
    """

    def __init__(
        self,
        dsn: str | None = None,
        *,
        venue: str = "",
        read_only: bool = False,
        connect: Callable[[], Any] | None = None,
    ) -> None:
        self._dsn = dsn
        self._venue = venue
        self._read_only = read_only
        self._connect = connect or self._default_connect
        self._conn: Any = None
        self._schema_ready = read_only
        self._lock = threading.Lock()

    def _default_connect(self) -> Any:
        import psycopg2

        from umrs.shared.pg_settings import pg_connect_kwargs

        return psycopg2.connect(
            self._dsn, **pg_connect_kwargs("orchestrator-run-release")
        )

    def _connection(self) -> Any:
        if self._conn is None or self._conn.closed:
            self._conn = self._connect()
        if not self._schema_ready:
            self._create_schema(self._conn)
        return self._conn

    def _create_schema(self, conn: Any) -> None:
        """Run the migration once; a failed try (a concurrent ``CREATE``,
        a timeout) is rolled back, so the next call tries again on a clean
        connection instead of an aborted transaction."""
        try:
            with conn.cursor() as cur:
                cur.execute(_MIGRATION.read_text(encoding="utf-8"))
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        self._schema_ready = True

    @contextmanager
    def _tx(self, *, write: bool = True) -> Iterator[Any]:
        if write and self._read_only:
            raise RuntimeError("run release store is read-only")
        with self._lock:
            conn = self._connection()
            try:
                with conn.cursor() as cur:
                    yield cur
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def _lock_row(self, cur: Any, job_id: str) -> tuple[Any, ...] | None:
        cur.execute(
            f"SELECT {_RELEASE_COLUMNS} FROM endpoint_run_release "
            "WHERE venue = %s AND job_id = %s FOR UPDATE",
            (self._venue, job_id),
        )
        return cur.fetchone()

    def mark_run_started(
        self,
        job_id: str,
        execution_id: str,
        token: str,
        owner_id: str,
        project_id: str,
        keep: str,
        *,
        lease: bool = False,
    ) -> None:
        """The release row (``keep: run`` only); with *lease*, the starting
        run's lease in the same transaction (see the memory store)."""
        if keep != KEEP_RUN:
            return
        with self._tx() as cur:
            cur.execute(
                "INSERT INTO endpoint_run_release (venue, job_id, started_by_run, "
                "dispatch_token, owner_id, project_id, state) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (self._venue, job_id, execution_id, token, owner_id, project_id, RUN),
            )
            if lease:
                self._lease_in(cur, job_id, execution_id, token, project_id)

    def _lease_in(
        self, cur: Any, job_id: str, execution_id: str, token: str, project_id: str
    ) -> str:
        row = self._lock_row(cur, job_id)
        if row is None:
            return LEASE_UNTRACKED
        if row[5] == RELEASING:
            return LEASE_RELEASING
        cur.execute(
            "INSERT INTO endpoint_run_lease (venue, job_id, execution_id, "
            "dispatch_token, project_id) VALUES (%s, %s, %s, %s, %s) "
            "ON CONFLICT DO NOTHING",
            (self._venue, job_id, execution_id, token, project_id),
        )
        return LEASE_OK

    def add_lease(
        self, job_id: str, execution_id: str, token: str, project_id: str
    ) -> str:
        with self._tx() as cur:
            return self._lease_in(cur, job_id, execution_id, token, project_id)

    def drop_lease(self, job_id: str, execution_id: str, token: str) -> None:
        with self._tx() as cur:
            cur.execute(
                "DELETE FROM endpoint_run_lease WHERE venue = %s AND job_id = %s "
                "AND execution_id = %s AND dispatch_token = %s",
                (self._venue, job_id, execution_id, token),
            )

    prune_lease = drop_lease

    def drop_leases_of(self, execution_id: str, token: str) -> list[str]:
        with self._tx() as cur:
            cur.execute(
                "DELETE FROM endpoint_run_lease WHERE venue = %s AND execution_id = %s "
                "AND dispatch_token = %s RETURNING job_id",
                (self._venue, execution_id, token),
            )
            return sorted({str(r[0]) for r in cur.fetchall()})

    def keep(self, job_id: str, user: str, reason: str) -> str | None:
        with self._tx() as cur:
            row = self._lock_row(cur, job_id)
            if row is None:
                return None
            kept = _kept(ReleaseRow(*row), user, reason)
            cur.execute(
                "UPDATE endpoint_run_release SET state = %s, kept_by = %s, "
                "reason = %s, updated_at = now() WHERE venue = %s AND job_id = %s",
                (kept.state, kept.kept_by, kept.reason, self._venue, job_id),
            )
            return KEPT

    def claim(self, job_id: str) -> bool:
        with self._tx() as cur:
            row = self._lock_row(cur, job_id)
            if row is None or row[5] != RUN:
                return False
            cur.execute(
                "SELECT 1 FROM endpoint_run_lease WHERE venue = %s AND job_id = %s "
                "AND project_id = %s LIMIT 1",
                (self._venue, job_id, row[4]),
            )
            if cur.fetchone() is not None:
                return False
            cur.execute(
                "UPDATE endpoint_run_release SET state = %s, updated_at = now() "
                "WHERE venue = %s AND job_id = %s",
                (RELEASING, self._venue, job_id),
            )
            return True

    def get(self, job_id: str) -> ReleaseRow | None:
        with self._tx(write=False) as cur:
            cur.execute(
                f"SELECT {_RELEASE_COLUMNS} FROM endpoint_run_release "
                "WHERE venue = %s AND job_id = %s",
                (self._venue, job_id),
            )
            row = cur.fetchone()
        return ReleaseRow(*row) if row else None

    def leases(self, job_id: str) -> list[Lease]:
        with self._tx(write=False) as cur:
            cur.execute(
                f"SELECT {_LEASE_COLUMNS} FROM endpoint_run_lease "
                "WHERE venue = %s AND job_id = %s ORDER BY leased_at",
                (self._venue, job_id),
            )
            return [Lease(*r) for r in cur.fetchall()]

    def views(self, job_ids: Iterable[str]) -> dict[str, tuple[str, int]]:
        wanted = sorted(set(job_ids))
        if not wanted:
            return {}
        with self._tx(write=False) as cur:
            cur.execute(
                "SELECT r.job_id, r.state, count(l.job_id) FROM endpoint_run_release r "
                "LEFT JOIN endpoint_run_lease l ON l.venue = r.venue "
                "AND l.job_id = r.job_id WHERE r.venue = %s AND r.job_id = ANY(%s) "
                "GROUP BY r.job_id, r.state",
                (self._venue, wanted),
            )
            return {str(r[0]): (str(r[1]), int(r[2])) for r in cur.fetchall()}

    def _rows_in(self, state: str) -> list[ReleaseRow]:
        with self._tx(write=False) as cur:
            cur.execute(
                f"SELECT {_RELEASE_COLUMNS} FROM endpoint_run_release "
                "WHERE venue = %s AND state = %s ORDER BY updated_at",
                (self._venue, state),
            )
            return [ReleaseRow(*r) for r in cur.fetchall()]

    def run_rows(self) -> list[ReleaseRow]:
        return self._rows_in(RUN)

    def releasing_rows(self) -> list[ReleaseRow]:
        return self._rows_in(RELEASING)

    def set_unknown_since(
        self, job_id: str, execution_id: str, token: str, when: datetime | None
    ) -> None:
        with self._tx() as cur:
            cur.execute(
                "UPDATE endpoint_run_lease SET unknown_since = %s WHERE venue = %s "
                "AND job_id = %s AND execution_id = %s AND dispatch_token = %s",
                (when, self._venue, job_id, execution_id, token),
            )

    def forget(self, job_id: str) -> None:
        with self._tx() as cur:
            self._lock_row(cur, job_id)
            for table in ("endpoint_run_lease", "endpoint_run_release"):
                cur.execute(
                    f"DELETE FROM {table} WHERE venue = %s AND job_id = %s",
                    (self._venue, job_id),
                )


def store_for_backend(backend: Any) -> RunReleaseStore:
    """The store matching a registry backend: Postgres beside a Postgres
    registry (same DSN, venue and read-only mode), else in memory."""
    dsn = getattr(backend, "_dsn", None)
    if backend is None or not isinstance(dsn, str) or not dsn:
        return MemoryRunReleaseStore()
    return PgRunReleaseStore(
        dsn,
        venue=str(getattr(backend, "_venue", "") or ""),
        read_only=getattr(backend, "read_only", False) is True,
    )
