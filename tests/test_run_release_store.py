"""Run-release store (ADR-123 slice 2): release rows and leases of run-started
endpoints, in memory and in Postgres (migration 0155).

The Postgres cases use an isolated throwaway schema (or database) and skip
cleanly when no CI/development Postgres is configured (``DATABASE_URL`` or
``POSTGRES_*``, as the other Postgres tests here). The memory store runs
every case everywhere.
"""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest
from umrs.orchestrator.endpoint_registry import EndpointRegistry
from umrs.orchestrator.run_release_store import (
    KEPT,
    LEASE_OK,
    LEASE_RELEASING,
    LEASE_UNTRACKED,
    RELEASING,
    RUN,
    MemoryRunReleaseStore,
    PgRunReleaseStore,
    RunReleasing,
    physical_job_id,
    store_for_backend,
)

MIGRATION = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "umrs"
    / "migrations"
    / "0155_endpoint_run_release.sql"
)

Factory = Callable[[], Any]


def _dsn() -> str | None:
    dsn = os.environ.get("DATABASE_URL") or os.environ.get("UMRS_TEST_DB_URL")
    if dsn or not os.environ.get("POSTGRES_HOST"):
        return dsn or None
    return (
        "postgresql://"
        f"{os.environ.get('POSTGRES_USER', 'postgres')}:{os.environ.get('POSTGRES_PASSWORD', '')}"
        f"@{os.environ['POSTGRES_HOST']}:{os.environ.get('POSTGRES_PORT', '5432')}"
        f"/{os.environ.get('POSTGRES_DB', 'umrs')}"
    )


def _pg_connect(dsn: str) -> Any:
    psycopg2 = pytest.importorskip("psycopg2")
    try:
        return psycopg2.connect(dsn, connect_timeout=5)
    except psycopg2.Error as exc:
        pytest.skip(f"Postgres unavailable: {exc}")


@pytest.fixture
def pg_schema() -> Iterator[tuple[str, str]]:
    """``(dsn, schema)``: a fresh schema, dropped afterwards."""
    dsn = _dsn()
    if not dsn:
        pytest.skip("needs Postgres (CI shape: POSTGRES_* or DATABASE_URL)")
    conn = _pg_connect(dsn)
    conn.autocommit = True
    schema = f"rr_{uuid.uuid4().hex}"
    with conn.cursor() as cur:
        cur.execute(f'CREATE SCHEMA "{schema}"')
    yield dsn, schema
    with conn.cursor() as cur:
        cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    conn.close()


def _pg_factory(dsn: str, schema: str, venue: str = "v1") -> Factory:
    import psycopg2

    def connect() -> Any:
        return psycopg2.connect(dsn, options=f"-c search_path={schema}")

    return lambda: PgRunReleaseStore(dsn, venue=venue, connect=connect)


@pytest.fixture(params=["memory", "pg"])
def new_store(request) -> Factory:
    """Builds stores over ONE state: two calls are two processes' views
    (Postgres: two connections) of the same rows."""
    if request.param == "memory":
        shared = MemoryRunReleaseStore()
        return lambda: shared
    dsn, schema = request.getfixturevalue("pg_schema")
    return _pg_factory(dsn, schema)


def _started(store: Any, job: str = "j1", *, project: str = "p1", keep: str = "run") -> None:
    store.mark_run_started(job, "run-1", "tok-1", "alice", project, keep)


# ── the migration ──────────────────────────────────────────────────────────


def test_migration_is_registered_as_0155() -> None:
    from umrs import migrations

    assert dict(migrations.get_migration_files())["0155"] == MIGRATION
    sql = MIGRATION.read_text(encoding="utf-8").lower()
    assert "create table if not exists endpoint_run_release" in sql
    assert "create table if not exists endpoint_run_lease" in sql


# ── release rows ───────────────────────────────────────────────────────────


def test_mark_run_started_writes_a_run_row_once(new_store) -> None:
    store = new_store()
    _started(store)
    store.mark_run_started("j1", "run-2", "tok-2", "bob", "p2", "run")  # no takeover

    row = store.get("j1")
    assert (row.state, row.started_by_run, row.owner_id, row.project_id) == (
        RUN,
        "run-1",
        "alice",
        "p1",
    )


def test_keep_window_writes_no_release_row(new_store) -> None:
    store = new_store()
    _started(store, keep="window")

    assert store.get("j1") is None


def test_untracked_row_no_lease(new_store) -> None:
    """Leases exist only on rows something will release."""
    store = new_store()

    assert store.add_lease("j1", "run-1", "tok-1", "p1") == LEASE_UNTRACKED
    assert store.leases("j1") == []


def test_same_project_lease_blocks(new_store) -> None:
    store = new_store()
    _started(store)
    assert store.add_lease("j1", "run-1", "tok-1", "p1") == LEASE_OK

    assert store.claim("j1") is False
    assert store.get("j1").state == RUN

    store.drop_lease("j1", "run-1", "tok-1")
    assert store.claim("j1") is True
    assert store.get("j1").state == RELEASING


def test_mark_run_started_with_lease_holds_the_row_at_once(new_store) -> None:
    """Review 2026-12-05: the release row and the starter's lease were two
    store calls; a janitor claim between them stopped the run's own row."""
    store = new_store()
    store.mark_run_started("j1", "run-1", "tok-1", "alice", "p1", "run", lease=True)

    assert [(x.execution_id, x.dispatch_token, x.project_id) for x in store.leases("j1")] == [
        ("run-1", "tok-1", "p1")
    ]
    assert store.claim("j1") is False


def test_mark_run_started_with_lease_writes_nothing_for_keep_window(new_store) -> None:
    store = new_store()
    store.mark_run_started("j1", "run-1", "tok-1", "alice", "p1", "window", lease=True)

    assert store.get("j1") is None
    assert store.leases("j1") == []


def test_mark_run_started_with_lease_on_a_releasing_row_adds_none(new_store) -> None:
    store = new_store()
    _started(store)
    assert store.claim("j1") is True

    store.mark_run_started("j1", "run-2", "tok-2", "bob", "p1", "run", lease=True)

    assert store.get("j1").state == RELEASING
    assert store.leases("j1") == []


def test_other_project_lease_does_not_block(new_store) -> None:
    store = new_store()
    _started(store)
    store.add_lease("j1", "run-7", "tok-7", "p2")

    assert store.claim("j1") is True


def test_lease_refused_on_releasing(new_store) -> None:
    store = new_store()
    _started(store)
    assert store.claim("j1") is True

    assert store.add_lease("j1", "run-2", "tok-2", "p1") == LEASE_RELEASING
    assert store.leases("j1") == []


def test_claim_only_a_run_row(new_store) -> None:
    store = new_store()
    assert store.claim("nothing") is False
    _started(store)
    store.keep("j1", "alice", "kept")

    assert store.claim("j1") is False


def test_claim_single_winner_two_threads(new_store) -> None:
    _started(new_store())
    stores = [new_store(), new_store()]
    barrier = threading.Barrier(2)
    wins: list[bool] = []

    def claim(store: Any) -> None:
        barrier.wait()
        wins.append(store.claim("j1"))

    threads = [threading.Thread(target=claim, args=(s,)) for s in stores]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert sorted(wins) == [False, True]


# ── keep ───────────────────────────────────────────────────────────────────


def test_keep_turns_run_into_kept_and_is_idempotent(new_store) -> None:
    store = new_store()
    _started(store)

    assert store.keep("j1", "alice", "kept") == KEPT
    assert store.keep("j1", "admin", "again") == KEPT
    row = store.get("j1")
    assert (row.state, row.kept_by, row.reason) == (KEPT, "alice", "kept")


def test_keep_of_an_untracked_row_is_none(new_store) -> None:
    assert new_store().keep("j1", "alice", "kept") is None


def test_keep_of_a_releasing_row_raises(new_store) -> None:
    store = new_store()
    _started(store)
    store.claim("j1")

    with pytest.raises(RunReleasing):
        store.keep("j1", "alice", "kept")
    assert store.get("j1").state == RELEASING


# ── leases ─────────────────────────────────────────────────────────────────


def test_drop_leases_of_drops_only_its_own_dispatch(new_store) -> None:
    """A superseded dispatch's run end must not drop the new dispatch's lease."""
    store = new_store()
    _started(store, "j1")
    _started(store, "j2")
    store.add_lease("j1", "run-1", "old", "p1")
    store.add_lease("j2", "run-1", "old", "p1")
    store.add_lease("j1", "run-1", "new", "p1")

    assert store.drop_leases_of("run-1", "old") == ["j1", "j2"]
    assert [(lease.job_id, lease.dispatch_token) for lease in store.leases("j1")] == [("j1", "new")]
    assert store.leases("j2") == []


def test_lease_unknown_since_and_prune(new_store) -> None:
    store = new_store()
    _started(store)
    store.add_lease("j1", "run-1", "tok-1", "p1")
    when = datetime(2026, 12, 5, 1, 2, 3, tzinfo=timezone.utc)

    store.set_unknown_since("j1", "run-1", "tok-1", when)
    assert store.leases("j1")[0].unknown_since == when
    store.set_unknown_since("j1", "run-1", "tok-1", None)
    assert store.leases("j1")[0].unknown_since is None

    store.prune_lease("j1", "run-1", "tok-1")
    assert store.leases("j1") == []


def test_rows_by_state_views_and_forget(new_store) -> None:
    store = new_store()
    _started(store, "j1")
    _started(store, "j2")
    store.add_lease("j1", "run-1", "tok-1", "p1")
    store.add_lease("j1", "run-2", "tok-2", "p2")
    store.claim("j2")

    assert [row.job_id for row in store.run_rows()] == ["j1"]
    assert [row.job_id for row in store.releasing_rows()] == ["j2"]
    assert store.views(["j1", "j2", "j3"]) == {"j1": (RUN, 2), "j2": (RELEASING, 0)}

    store.forget("j1")
    assert (store.get("j1"), store.leases("j1")) == (None, [])
    assert store.views(["j1"]) == {}


# ── Postgres specifics ─────────────────────────────────────────────────────


def test_pg_two_connections_lease_vs_claim_serialized(pg_schema) -> None:
    """C1: a lease that waits on a claim's row lock sees ``releasing``,
    never a stale ``run`` (so a step never holds a row claimed after it)."""
    dsn, schema = pg_schema
    factory = _pg_factory(dsn, schema)
    _started(factory())
    holder = _pg_connect(dsn)
    answers: list[str] = []
    with holder.cursor() as cur:
        cur.execute(f'SET search_path TO "{schema}"')
        cur.execute(
            "SELECT state FROM endpoint_run_release WHERE venue = 'v1' AND job_id = 'j1' FOR UPDATE"
        )
        leaser = threading.Thread(
            target=lambda: answers.append(factory().add_lease("j1", "run-2", "t", "p1"))
        )
        leaser.start()
        leaser.join(1.0)
        assert leaser.is_alive(), "the lease did not wait for the row lock"
        cur.execute(
            "UPDATE endpoint_run_release SET state = 'releasing' "
            "WHERE venue = 'v1' AND job_id = 'j1'"
        )
    holder.commit()
    leaser.join(10)
    holder.close()

    assert answers == [LEASE_RELEASING]


def test_pg_stores_are_venue_scoped(pg_schema) -> None:
    dsn, schema = pg_schema
    here, there = _pg_factory(dsn, schema, "v1")(), _pg_factory(dsn, schema, "v2")()
    _started(here)

    assert there.get("j1") is None
    assert there.add_lease("j1", "run-1", "tok-1", "p1") == LEASE_UNTRACKED


def test_pg_read_only_store_refuses_writes(pg_schema) -> None:
    dsn, schema = pg_schema
    _started(_pg_factory(dsn, schema)())
    import psycopg2

    reader = PgRunReleaseStore(
        dsn,
        venue="v1",
        read_only=True,
        connect=lambda: psycopg2.connect(dsn, options=f"-c search_path={schema}"),
    )

    assert reader.get("j1").state == RUN
    with pytest.raises(RuntimeError):
        reader.keep("j1", "alice", "kept")


class _AbortingConnection:
    """A psycopg2-shaped connection: the first migration run fails, and a
    failed statement aborts the transaction until ``rollback`` (as Postgres
    answers ``InFailedSqlTransaction``)."""

    closed = False

    def __init__(self) -> None:
        self.aborted = False
        self.ddl_failures = 1
        self.rollbacks = 0

    def cursor(self) -> _AbortingConnection:
        return self

    def __enter__(self) -> _AbortingConnection:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def execute(self, sql: str, _params: Any = None) -> None:
        if self.aborted:
            raise RuntimeError("current transaction is aborted")
        if "create table" in sql.lower() and self.ddl_failures:
            self.ddl_failures -= 1
            self.aborted = True
            raise RuntimeError("concurrent CREATE TABLE")

    def fetchone(self) -> None:
        return None

    def commit(self) -> None:
        if self.aborted:
            raise RuntimeError("current transaction is aborted")

    def rollback(self) -> None:
        self.aborted = False
        self.rollbacks += 1


def test_pg_failed_schema_create_is_rolled_back_and_retried() -> None:
    """Review 2026-12-05: a failed first DDL left the connection aborted and
    every later call failed until the process restarted."""
    conn = _AbortingConnection()
    store = PgRunReleaseStore("unused", venue="v1", connect=lambda: conn)

    with pytest.raises(RuntimeError, match="concurrent"):
        store.add_lease("j1", "run-1", "tok-1", "p1")

    assert store.add_lease("j1", "run-1", "tok-1", "p1") == LEASE_UNTRACKED
    assert conn.rollbacks == 1


# ── the registry owns the store ────────────────────────────────────────────


def _register(registry: EndpointRegistry, job: str, **metadata: Any) -> None:
    registry.register(
        project_id="p1",
        model="m",
        job_id=job,
        host="n",
        port=1,
        metadata={"owner_id": "alice", **metadata},
    )


def test_whole_row_save_does_not_erase_release_state() -> None:
    """C1: before, nothing outside the row could hold release state; a
    metadata write (whole-row upsert on Postgres) leaves the store alone."""
    registry = EndpointRegistry()
    _register(registry, "j1")
    _started(registry.run_release)
    registry.run_release.add_lease("j1", "run-1", "tok-1", "p1")

    registry.update_metadata("j1", {"detail": "x"})
    registry.mark_used("j1")

    assert registry.run_release.views(["j1"]) == {"j1": (RUN, 1)}


def test_registry_remove_forgets_release_and_leases() -> None:
    registry = EndpointRegistry()
    _register(registry, "j1")
    _register(registry, "j1:vision", co_served_by="j1")
    _started(registry.run_release)
    registry.run_release.add_lease("j1", "run-1", "tok-1", "p1")

    registry.remove("j1")

    assert registry.run_release.get("j1") is None
    assert registry.run_release.leases("j1") == []


def test_physical_job_id_is_the_primary_of_a_co_row() -> None:
    registry = EndpointRegistry()
    _register(registry, "j1")
    _register(registry, "j1:vision", co_served_by="j1")

    assert physical_job_id(registry.get_by_job_id("j1:vision")) == "j1"
    assert physical_job_id(registry.get_by_job_id("j1")) == "j1"


def test_store_follows_the_backend() -> None:
    class _PgLike:
        _dsn = "postgresql://h/db"
        _venue = "v9"
        read_only = True

    assert isinstance(store_for_backend(None), MemoryRunReleaseStore)
    store = store_for_backend(_PgLike())
    assert isinstance(store, PgRunReleaseStore)
    assert (store._venue, store._read_only) == ("v9", True)


@pytest.fixture
def pg_database() -> Iterator[str]:
    """A throwaway database (the registry backend writes the public schema)."""
    dsn = _dsn()
    if not dsn:
        pytest.skip("needs Postgres (CI shape: POSTGRES_* or DATABASE_URL)")
    admin_dsn = urlunsplit(urlsplit(dsn)._replace(path="/postgres"))
    admin = _pg_connect(admin_dsn)
    admin.autocommit = True
    name = f"rr_{uuid.uuid4().hex[:12]}"
    with admin.cursor() as cur:
        cur.execute(f'CREATE DATABASE "{name}"')
    yield urlunsplit(urlsplit(dsn)._replace(path=f"/{name}"))
    with admin.cursor() as cur:
        cur.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    admin.close()


def test_pg_registry_save_keeps_release_state_and_remove_forgets(pg_database) -> None:
    """Two processes over one Postgres registry: the second's stale whole-row
    save (mark_used) leaves the release row and the lease alone."""
    from umrs.orchestrator.registry_backend import PostgresBackend

    first = EndpointRegistry(backend=PostgresBackend(pg_database, venue="v1"))
    _register(first, "j1")
    _started(first.run_release)
    first.run_release.add_lease("j1", "run-1", "tok-1", "p1")
    second = EndpointRegistry(backend=PostgresBackend(pg_database, venue="v1"))

    second.mark_used("j1")
    second.update_metadata("j1", {"detail": "stale copy"})

    assert first.run_release.views(["j1"]) == {"j1": (RUN, 1)}
    second.remove("j1")
    assert first.run_release.get("j1") is None
