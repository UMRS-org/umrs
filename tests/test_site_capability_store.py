"""``umrs.server.site_capability_store`` (ADR-141 D-3; migration 0186).

One contract, two implementations: the psycopg2 store over a migrated
Postgres (skipped without one) and the in-memory twin the route tests use.
Both are venue-scoped: stores of two fronts over one database never see each
other's record.

The round methods (``start_round``, ``progress``, ``amend``; migration 0187)
are held to the same contract on both, and the Postgres store's statements
and parameters are pinned against a recording pool.
"""

from __future__ import annotations

import contextlib
import json
import threading
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from umrs import migrations
from umrs.server import site_capability_store as scs
from umrs.server.site_capability_store import (
    MIN_ROUND_INTERVAL_SEC,
    ROUND_EXPIRY_SEC,
    InMemorySiteCapabilityStore,
    SiteCapabilityStore,
    get_site_capability_store,
    round_block,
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


NOW = 1_000_000.0


def _progress(round_id: str = "0123456789ab", **over: Any) -> dict[str, Any]:
    part = {"index": 0, "phase": "submitted", "workdir": "/work/root/wd", "job_id": "4242"}
    progress = {
        "round": round_id,
        "state": "running",
        "started_by": "admin",
        "started_at": NOW,
        "partitions": {"gpu": part},
    }
    return {**progress, **over}


def _finish(record: dict[str, Any], progress: dict[str, Any]) -> tuple[dict, dict]:
    return record, {**progress, "state": "done"}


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
            for name in ("0186_site_capabilities.sql", "0187_site_checkup_round.sql"):
                cur.execute((migrations.MIGRATIONS_DIR / name).read_text())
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
        rounds: dict[str, dict[str, Any]] = {}
        yield (
            InMemorySiteCapabilityStore(venue_a, shared, rounds),
            InMemorySiteCapabilityStore(venue_b, shared, rounds),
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
        self._sql = sql
        self.description = ("record",) if sql.startswith("SELECT") or "RETURNING" in sql else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        for marker, rows in self._conn.answers.items():
            if marker in self._sql:
                return rows
        return self._conn.rows


class _Conn:
    """A psycopg2 connection that records statements and answers ``rows``,
    or ``answers[marker]`` to a statement that contains the marker."""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows
        self.answers: dict[str, list[tuple[Any, ...]]] = {}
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


# ── a check-up round: start_round, progress, amend (migration 0187) ──────────


@pytest.mark.parametrize(
    ("progress", "age", "block"),
    [
        (None, 0, ""),
        ("not an object", 0, ""),
        (_progress(), 0, "running"),
        (_progress(), ROUND_EXPIRY_SEC - 1, "running"),
        (_progress(), ROUND_EXPIRY_SEC, ""),
        (_progress(state="done"), MIN_ROUND_INTERVAL_SEC - 1, "too_soon"),
        (_progress(state="done"), MIN_ROUND_INTERVAL_SEC, ""),
        (_progress(started_at="yesterday"), 0, ""),
        (_progress(started_at=True), 0, ""),
    ],
)
def test_round_block_names_why_a_round_may_not_start(progress: Any, age: float, block: str) -> None:
    assert round_block(progress, now=NOW + age) == block


def test_a_first_round_is_started_with_its_record_and_progress(stores) -> None:
    a, b = stores
    assert a.progress() is None
    assert a.start_round(_record(), _progress(), now=NOW) == "started"
    assert (a.get(), a.progress()) == (_record(), _progress())
    assert (b.get(), b.progress()) == (None, None)


def test_a_round_starts_over_a_record_that_was_put(stores) -> None:
    a, _ = stores
    a.put(_record())
    second = _record("sha256:" + "b" * 64)
    assert a.start_round(second, _progress(), now=NOW) == "started"
    assert (a.get(), a.progress()) == (second, _progress())


def test_a_running_round_refuses_a_second_start_and_nothing_is_written(stores) -> None:
    a, _ = stores
    a.start_round(_record(), _progress(), now=NOW)
    second = _progress("ffffffffffff", started_at=NOW + ROUND_EXPIRY_SEC - 1)
    late = a.start_round(_record("sha256:" + "b" * 64), second, now=NOW + ROUND_EXPIRY_SEC - 1)
    assert (late, a.get(), a.progress()) == ("running", _record(), _progress())


def test_a_round_that_ended_a_short_time_ago_refuses_a_start_as_too_soon(stores) -> None:
    a, _ = stores
    a.start_round(_record(), _progress(), now=NOW)
    assert a.amend("0123456789ab", _finish) is True
    soon = NOW + MIN_ROUND_INTERVAL_SEC - 1
    second = _progress("ffffffffffff", started_at=soon)
    assert a.start_round(_record("sha256:" + "b" * 64), second, now=soon) == "too_soon"
    assert (a.get(), a.progress()) == (_record(), _progress(state="done"))


def test_a_round_starts_once_the_interval_has_passed(stores) -> None:
    a, _ = stores
    a.start_round(_record(), _progress(), now=NOW)
    a.amend("0123456789ab", _finish)
    later = NOW + MIN_ROUND_INTERVAL_SEC
    second = _progress("ffffffffffff", started_at=later)
    assert a.start_round(_record("sha256:" + "b" * 64), second, now=later) == "started"
    assert (a.get()["digest"], a.progress()) == ("sha256:" + "b" * 64, second)


def test_a_running_round_past_its_expiry_is_taken_over(stores) -> None:
    a, _ = stores
    a.start_round(_record(), _progress(), now=NOW)
    later = NOW + ROUND_EXPIRY_SEC
    second = _progress("ffffffffffff", started_at=later)
    assert a.start_round(_record("sha256:" + "b" * 64), second, now=later) == "started"
    # The displaced round's driver learns it from its next amend.
    assert a.amend("0123456789ab", _finish) is False
    assert a.progress() == second


def test_the_progress_is_never_in_what_get_serves(stores) -> None:
    a, _ = stores
    a.start_round(_record(), _progress(), now=NOW)
    served = json.dumps(a.get())
    private = ("0123456789ab", "4242", "/work/root", "job_id", "workdir", "started_by")
    assert [word for word in private if word in served] == []


def test_a_put_leaves_the_progress(stores) -> None:
    a, _ = stores
    a.start_round(_record(), _progress(), now=NOW)
    a.put(_record("sha256:" + "b" * 64))
    assert (a.get()["digest"], a.progress()) == ("sha256:" + "b" * 64, _progress())


@pytest.mark.parametrize("stored", [None, "ffffffffffff"])
def test_amend_refuses_another_round_and_calls_nothing(stores, stored: str | None) -> None:
    a, _ = stores
    if stored:
        a.start_round(_record(), _progress(stored), now=NOW)
    before = (a.get(), a.progress())
    assert a.amend("0123456789ab", lambda *_: pytest.fail("the change is not asked for")) is False
    assert (a.get(), a.progress()) == before


def test_amend_changes_the_record_and_the_progress_together(stores) -> None:
    a, b = stores
    a.start_round(_record(), _progress(), now=NOW)
    b.start_round(_record(), _progress(), now=NOW)
    amended = _record("sha256:" + "d" * 64, compute={"gpu": {"state": "measured"}})

    def change(record: dict, progress: dict) -> tuple[dict, dict]:
        assert (record, progress) == (_record(), _progress())
        return amended, {**progress, "state": "done"}

    assert a.amend("0123456789ab", change) is True
    assert (a.get(), a.progress()) == (amended, _progress(state="done"))
    assert (b.get(), b.progress()) == (_record(), _progress())


@pytest.mark.parametrize(
    ("record", "progress", "error"),
    [
        ({"measured_at": "2026-12-29T01:02:03Z"}, _progress(), "digest"),
        (_record(), {"state": "running"}, "round"),
    ],
)
def test_a_round_without_its_digest_or_its_round_is_not_stored(
    stores, record: dict, progress: dict, error: str
) -> None:
    a, _ = stores
    with pytest.raises(ValueError, match=error):
        a.start_round(record, progress, now=NOW)
    a.start_round(_record(), _progress(), now=NOW)
    with pytest.raises(ValueError, match=error):
        a.amend("0123456789ab", lambda *_: (record, progress))
    assert (a.get(), a.progress()) == (_record(), _progress())


def test_the_in_memory_store_hands_amend_its_own_copies() -> None:
    store = InMemorySiteCapabilityStore("v")
    store.start_round(_record(), _progress(), now=NOW)

    def change(record: dict, progress: dict) -> tuple[dict, dict]:
        record["flags"]["mpi"] = True
        progress["partitions"].clear()
        raise RuntimeError("the change failed")

    with pytest.raises(RuntimeError, match="the change failed"):
        store.amend("0123456789ab", change)
    assert (store.get(), store.progress()) == (_record(), _progress())


def test_concurrent_amends_of_the_in_memory_store_lose_no_update() -> None:
    store = InMemorySiteCapabilityStore("v")
    store.start_round(_record(), _progress(count=0), now=NOW)
    # Two changes that are inside amend together meet at the barrier and
    # would both read count 0. Under the lock the first waits alone, the
    # barrier breaks, and the second reads what the first wrote.
    together = threading.Barrier(2)

    def count(record: dict, progress: dict) -> tuple[dict, dict]:
        with contextlib.suppress(threading.BrokenBarrierError):
            together.wait(timeout=0.3)
        return record, {**progress, "count": progress["count"] + 1}

    threads = [threading.Thread(target=store.amend, args=("0123456789ab", count)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert store.progress()["count"] == 2


def test_start_round_is_one_statement_that_names_the_venue_and_both_bounds() -> None:
    pool = _Pool()
    pool.conn.answers["RETURNING venue"] = [("front-a",)]
    store = SiteCapabilityStore(pool, "front-a")
    assert store.start_round(_record(), _progress(), now=NOW) == "started"
    ((sql, params),) = pool.conn.statements
    assert sql == scs._START_SQL
    assert params == (
        "front-a",
        json.dumps(_record()),
        _record()["digest"],
        "2026-12-29T01:02:03Z",
        json.dumps(_progress()),
        NOW - ROUND_EXPIRY_SEC,
        NOW - MIN_ROUND_INTERVAL_SEC,
    )
    assert (pool.conn.commits, pool.leased) == (1, 0)


def test_the_start_statement_writes_only_over_an_old_enough_round() -> None:
    sql = scs._START_SQL
    assert sql.startswith("INSERT INTO site_capabilities (venue, record, digest, measured_at,")
    assert "ON CONFLICT (venue) DO UPDATE SET record = EXCLUDED.record" in sql
    assert "checkup = EXCLUDED.checkup" in sql
    assert "jsonb_typeof(site_capabilities.checkup->'started_at') = 'number'" in sql
    assert (
        "<= CASE WHEN site_capabilities.checkup->>'state' = 'running'"
        " THEN %s::float8 ELSE %s::float8 END RETURNING venue"
    ) in sql


@pytest.mark.parametrize(
    ("stored", "answer"),
    [
        (_progress(), "running"),
        (json.dumps(_progress(state="done")), "too_soon"),
        (_progress(state="done", started_at=0), "running"),
    ],
)
def test_a_start_that_wrote_nothing_reads_the_progress_to_name_the_refusal(
    stored: Any, answer: str
) -> None:
    pool = _Pool()
    pool.conn.answers["SELECT checkup"] = [(stored,)]
    store = SiteCapabilityStore(pool, "front-a")
    assert store.start_round(_record(), _progress("ffffffffffff"), now=NOW + 1) == answer
    (start_sql, _), (read_sql, read_params) = pool.conn.statements
    assert (start_sql, read_sql) == (scs._START_SQL, scs._PROGRESS_SQL)
    assert (read_sql, read_params) == (
        "SELECT checkup FROM site_capabilities WHERE venue = %s",
        ("front-a",),
    )


@pytest.mark.parametrize("as_text", [False, True])
def test_the_postgres_store_reads_the_progress_as_an_object(as_text: bool) -> None:
    column = json.dumps(_progress()) if as_text else _progress()
    assert SiteCapabilityStore(_Pool([(column,)]), "front-a").progress() == _progress()
    assert SiteCapabilityStore(_Pool([(None,)]), "front-a").progress() is None
    assert SiteCapabilityStore(_Pool(), "front-a").progress() is None


@pytest.mark.parametrize("as_text", [False, True])
def test_amend_locks_the_row_and_leaves_the_measured_at_column(as_text: bool) -> None:
    row = (_record(), _progress())
    pool = _Pool([tuple(json.dumps(v) for v in row) if as_text else row])
    store = SiteCapabilityStore(pool, "front-a")
    amended = _record("sha256:" + "d" * 64, measured_at="2026-12-30T00:00:00Z")
    assert store.amend("0123456789ab", lambda _r, progress: (amended, progress)) is True
    (lock_sql, lock_params), (sql, params) = pool.conn.statements
    assert (lock_sql, lock_params) == (
        "SELECT record, checkup FROM site_capabilities WHERE venue = %s FOR UPDATE",
        ("front-a",),
    )
    assert sql == (
        "UPDATE site_capabilities SET record = %s::jsonb, digest = %s, checkup = %s::jsonb,"
        " updated_at = now() WHERE venue = %s"
    )
    assert params == (json.dumps(amended), amended["digest"], json.dumps(_progress()), "front-a")
    # One transaction on one connection: the lock is held until the commit.
    assert (pool.conn.commits, pool.conn.rollbacks, pool.returned) == (1, 0, 1)


@pytest.mark.parametrize(
    "rows", [[], [(_record(), None)], [(_record(), _progress("ffffffffffff"))]]
)
def test_amend_of_another_round_only_reads_the_row(rows: list[tuple[Any, ...]]) -> None:
    pool = _Pool(rows)
    store = SiteCapabilityStore(pool, "front-a")
    assert (
        store.amend("0123456789ab", lambda *_: pytest.fail("the change is not asked for")) is False
    )
    assert [sql for sql, _ in pool.conn.statements] == [scs._LOCK_SQL]
    assert (pool.conn.commits, pool.leased) == (1, 0)


def test_a_change_that_fails_rolls_the_amend_back() -> None:
    pool = _Pool([(_record(), _progress())])
    store = SiteCapabilityStore(pool, "front-a")

    def change(_record: dict, _progress: dict) -> tuple[dict, dict]:
        raise RuntimeError("the change failed")

    with pytest.raises(RuntimeError, match="the change failed"):
        store.amend("0123456789ab", change)
    assert [sql for sql, _ in pool.conn.statements] == [scs._LOCK_SQL]
    assert (pool.conn.rollbacks, pool.conn.commits, pool.leased) == (1, 0, 0)


def test_put_and_get_do_not_name_the_private_column() -> None:
    assert scs.ROUND_COLUMN not in scs._PUT_SQL + scs._GET_SQL
