"""``umrs.server.site_capability_store`` (ADR-141 D-3; migration 0186).

One contract, two implementations: the psycopg2 store over a migrated
Postgres (skipped without one) and the in-memory twin the route tests use.
Both are venue-scoped: stores of two fronts over one database never see each
other's record.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from umrs import migrations
from umrs.server import site_capability_store as scs
from umrs.server.site_capability_store import (
    InMemorySiteCapabilityStore,
    SiteCapabilityStore,
    get_site_capability_store,
    set_site_capability_store_factory,
)


def _record(digest: str = "sha256:" + "a" * 64, **over: Any) -> dict[str, Any]:
    record = {
        "format": 1,
        "site": "s",
        "measured_at": "2026-12-29T01:02:03Z",
        "collector": "slurm-login/1",
        "digest": digest,
        "login": {"partitions": [{"name": "gpu", "node_groups": [{"nodes": 4}]}]},
        "flags": {"single_node": True, "mpi": False},
    }
    return {**record, **over}


def _pg_pool_or_skip() -> Any:
    pytest.importorskip("psycopg2")
    from umrs.api._asyncpg_pool import _resolve_knowledge_dsn
    from umrs.cli.admin.cascade import _ConnPerCallPool

    dsn, _ = _resolve_knowledge_dsn()
    if not dsn:
        pytest.skip("no Postgres configured")
    pool = _ConnPerCallPool(dsn)
    try:
        conn = pool.getconn()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Postgres unavailable: {exc}")
    try:
        with conn.cursor() as cur:
            cur.execute((migrations.MIGRATIONS_DIR / "0186_site_capabilities.sql").read_text())
        conn.commit()
    finally:
        pool.putconn(conn)
    return pool


def _pg_cleanup(pool: Any, venues: list[str]) -> None:
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM site_capabilities WHERE venue = ANY(%s)", (venues,))
        conn.commit()
    finally:
        pool.putconn(conn)


@pytest.fixture(params=["memory", "postgres"])
def stores(request: pytest.FixtureRequest) -> Iterator[tuple[Any, Any]]:
    """Two fronts' stores over one database: (front A, front B)."""
    tag = uuid.uuid4().hex[:8]
    venue_a, venue_b = f"a-{tag}", f"b-{tag}"
    if request.param == "memory":
        shared: dict[str, dict[str, Any]] = {}
        yield (
            InMemorySiteCapabilityStore(venue_a, shared),
            InMemorySiteCapabilityStore(venue_b, shared),
        )
        return
    pool = _pg_pool_or_skip()
    try:
        yield SiteCapabilityStore(pool, venue_a), SiteCapabilityStore(pool, venue_b)
    finally:
        _pg_cleanup(pool, [venue_a, venue_b])


@pytest.fixture()
def no_factory() -> Iterator[None]:
    set_site_capability_store_factory(None)
    yield
    set_site_capability_store_factory(None)


def test_a_venue_without_a_checkup_has_no_record(stores) -> None:
    a, _ = stores
    assert a.get() is None


def test_put_then_get_returns_the_record(stores) -> None:
    a, _ = stores
    a.put(_record())
    assert a.get() == _record()


def test_a_second_put_replaces_the_record_and_merges_nothing(stores) -> None:
    a, _ = stores
    a.put(_record(login={"tools": [{"name": "gcc"}]}, extra="first only"))
    second = _record("sha256:" + "b" * 64, measured_at="2026-12-30T00:00:00Z")
    a.put(second)
    assert a.get() == second


def test_another_venue_sees_nothing_and_replaces_nothing(stores) -> None:
    a, b = stores
    a.put(_record())
    assert b.get() is None
    b.put(_record("sha256:" + "c" * 64))
    assert a.get() == _record()


@pytest.mark.parametrize("missing", ["digest", "measured_at"])
def test_a_record_without_its_digest_or_time_is_not_stored(stores, missing: str) -> None:
    a, _ = stores
    record = _record()
    del record[missing]
    with pytest.raises(ValueError, match=missing):
        a.put(record)
    assert a.get() is None


def test_the_in_memory_store_keeps_its_own_copy() -> None:
    store = InMemorySiteCapabilityStore("v")
    record = _record()
    store.put(record)
    record["login"]["partitions"].clear()
    store.get()["flags"]["mpi"] = True
    assert store.get() == _record()


def test_the_in_memory_store_refuses_what_json_cannot_hold() -> None:
    with pytest.raises(TypeError):
        InMemorySiteCapabilityStore("v").put(_record(login={"when": object()}))


def test_the_postgres_store_needs_a_venue() -> None:
    with pytest.raises(ValueError, match="venue"):
        SiteCapabilityStore(object(), "")


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn
        self.description: Any = None

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        if self._conn.fails:
            raise RuntimeError("the statement failed")
        self._conn.statements.append((sql, params))
        self.description = ("record",) if sql.startswith("SELECT") else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._conn.rows


class _Conn:
    """A psycopg2 connection that records statements and answers ``rows``."""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.commits = 0
        self.rollbacks = 0
        self.fails = False

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


class _Pool:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None) -> None:
        self.conn = _Conn(rows or [])
        self.leased = 0
        self.returned = 0

    def getconn(self) -> _Conn:
        self.leased += 1
        return self.conn

    def putconn(self, _conn: _Conn) -> None:
        self.leased -= 1
        self.returned += 1


def test_every_statement_of_the_postgres_store_names_its_venue() -> None:
    pool = _Pool()
    store = SiteCapabilityStore(pool, "front-a")
    store.put(_record())
    assert store.get() is None
    (put_sql, put_params), (get_sql, get_params) = pool.conn.statements
    assert put_sql.startswith("INSERT INTO site_capabilities")
    assert "ON CONFLICT (venue) DO UPDATE SET record = EXCLUDED.record" in put_sql
    assert (put_params[0], put_params[2], put_params[3]) == (
        "front-a",
        _record()["digest"],
        "2026-12-29T01:02:03Z",
    )
    assert "WHERE venue = %s" in get_sql
    counts = (pool.leased, pool.conn.commits, pool.conn.rollbacks)
    assert (get_params, counts) == (("front-a",), (0, 2, 0))


@pytest.mark.parametrize("call", ["get", "put"])
def test_a_failed_statement_is_rolled_back_and_the_connection_returned(call: str) -> None:
    pool = _Pool()
    pool.conn.fails = True
    store = SiteCapabilityStore(pool, "front-a")
    with pytest.raises(RuntimeError, match="the statement failed"):
        store.get() if call == "get" else store.put(_record())
    assert (pool.conn.rollbacks, pool.conn.commits) == (1, 0)
    assert (pool.returned, pool.leased) == (1, 0)


@pytest.mark.parametrize("as_text", [False, True])
def test_the_postgres_store_reads_the_record_as_an_object(as_text: bool) -> None:
    import json

    column = json.dumps(_record()) if as_text else _record()
    assert SiteCapabilityStore(_Pool([(column,)]), "front-a").get() == _record()


def test_the_factory_gives_the_installed_store_this_sites_venue(
    monkeypatch: pytest.MonkeyPatch, no_factory: None
) -> None:
    monkeypatch.setattr(scs, "_venue", lambda: "front-a")
    set_site_capability_store_factory(InMemorySiteCapabilityStore)
    store = get_site_capability_store()
    assert isinstance(store, InMemorySiteCapabilityStore) and store.venue == "front-a"


def test_the_factory_gives_no_store_to_a_site_without_a_name(
    monkeypatch: pytest.MonkeyPatch, no_factory: None
) -> None:
    monkeypatch.setattr(scs, "_venue", lambda: "")
    monkeypatch.setattr(scs, "_shared_pool", lambda: pytest.fail("no pool is needed"))
    assert get_site_capability_store() is None


_DB_ENV = (
    "UMRS_DATA_CATALOG_DB",
    "DATABASE_URL",
    "DB_HOST",
    "DB_PORT",
    "UMRS_JOBS_DB",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "DB_SUPERUSER",
    "DB_SUPERUSER_PASSWORD",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
)


@pytest.fixture()
def built(monkeypatch: pytest.MonkeyPatch, no_factory: None) -> list[Any]:
    """No database variable, this site named ``front-a``, and a pool builder
    that connects nowhere: the list holds each pool it builds."""
    from umrs.shared import hpc_user_work_access as access
    from umrs.shared import pg

    pools: list[Any] = []

    def build() -> Any:
        pools.append(_Pool())
        return pools[-1]

    for name in _DB_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pg, "build_durable_job_db_pool_from_env", build)
    monkeypatch.setattr(access, "_pool", None)
    monkeypatch.setattr(access, "_store_factory", None)
    monkeypatch.setattr(scs, "_venue", lambda: "front-a")
    return pools


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"DATABASE_URL": "postgresql://u:p@db.example:5432/other"},
        {"UMRS_DATA_CATALOG_DB": "postgresql://u:p@db.example:5432/catalog"},
        {"DB_HOST": "db.example", "POSTGRES_PASSWORD": "p"},
    ],
)
def test_the_store_is_in_the_database_of_the_site_account_store(
    monkeypatch: pytest.MonkeyPatch, built: list[Any], env: dict[str, str]
) -> None:
    from umrs.shared.hpc_user_work_access import site_account_store

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    store = get_site_capability_store()
    assert isinstance(store, SiteCapabilityStore) and store.venue == "front-a"
    # One pool for both stores, built once by the one builder both use.
    assert store._pool is site_account_store("front-a")._pool is built[0]
    assert get_site_capability_store()._pool is built[0] and len(built) == 1


def test_an_unreachable_database_raises(monkeypatch: pytest.MonkeyPatch, built: list[Any]) -> None:
    from umrs.shared import pg

    def refuse() -> Any:
        raise ConnectionError("connection refused")

    monkeypatch.setattr(pg, "build_durable_job_db_pool_from_env", refuse)
    with pytest.raises(ConnectionError, match="connection refused"):
        get_site_capability_store()
