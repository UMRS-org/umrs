"""D-47: the legacy empty-venue lane is optional for named sites.

The small SQL doubles run without a database; the end-to-end claim tests use
the same environment-driven Postgres as the other venue suites when it is
available.  The default remains the shared-lane behaviour.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.jobs.lanes import ExtensionDrainRequired
from umrs.jobs.models import JobType
from umrs.jobs.reconciler import Reconciler
from umrs.jobs.store import JobStore


class _Cursor:
    def __init__(self, rows=(), rowcount=0, rows_for_sql=None):
        self.rows = rows
        self.rowcount = rowcount
        self.rows_for_sql = rows_for_sql
        self.sql = ""
        self.params = None

    def execute(self, sql, params=None):
        self.sql = sql
        self.params = params
        if self.rows_for_sql is not None:
            self.rows = self.rows_for_sql(sql)

    def fetchall(self):
        return self.rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class _Connection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.commits = 0
        self.rollbacks = 0

    def cursor(self, *_args, **_kwargs):
        return self._cursor

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class _Pool:
    def __init__(self, conn):
        self.conn = conn
        self.returned = []

    def getconn(self):
        return self.conn

    def putconn(self, conn):
        self.returned.append(conn)


def _claim_store(venue: str) -> JobStore:
    cursor = _Cursor(
        rows_for_sql=lambda sql: [("legacy-job",)] if "venue = ''" in sql else []
    )
    store = JobStore.__new__(JobStore)
    store.site_name = venue
    store.unclaimable_job_types = frozenset()
    store._get_conn = lambda: _Connection(cursor)
    return store


def _reconciler(venue: str) -> Reconciler:
    cursor = _Cursor(
        rows_for_sql=lambda sql: (
            [("attempt-1", "legacy-job", 1, "old-instance")]
            if "j.venue = ''" in sql
            else []
        )
    )
    pool = _Pool(_Connection(cursor))
    reconciler = Reconciler.__new__(Reconciler)
    reconciler.job_store = SimpleNamespace(db_pool=pool, site_name=venue)
    reconciler.umrs_instance_id = "new-instance"
    return reconciler


def test_named_stores_do_not_claim_empty_venue_when_disabled(monkeypatch):
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "0")
    stores = [_claim_store("site-a"), _claim_store("site-b")]

    assert [store.claim_next_jobs() for store in stores] == [[], []]


def test_named_stores_keep_claiming_empty_venue_by_default(monkeypatch):
    monkeypatch.delenv("UMRS_CLAIM_EMPTY_VENUE", raising=False)
    stores = [_claim_store("site-a"), _claim_store("site-b")]

    assert [store.claim_next_jobs() for store in stores] == [
        ["legacy-job"],
        ["legacy-job"],
    ]


def test_named_stores_keep_claiming_empty_venue_when_explicitly_enabled(monkeypatch):
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "1")
    stores = [_claim_store("site-a"), _claim_store("site-b")]

    assert [store.claim_next_jobs() for store in stores] == [
        ["legacy-job"],
        ["legacy-job"],
    ]


def test_reconciler_uses_the_same_empty_venue_flag(monkeypatch):
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "0")
    reconcilers = [_reconciler("site-a"), _reconciler("site-b")]
    assert [r._find_stale_attempts() for r in reconcilers] == [[], []]

    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "1")
    reconcilers = [_reconciler("site-a"), _reconciler("site-b")]
    expected = [("attempt-1", "legacy-job", 1, "old-instance")]
    assert [r._find_stale_attempts() for r in reconcilers] == [expected, expected]


def test_live_session_drain_respects_empty_venue_flag(monkeypatch):
    cursor = _Cursor(
        rows_for_sql=lambda sql: (
            [("legacy-session",)]
            if "SELECT s.session_id" in sql and "j.venue = ''" in sql
            else []
        )
    )
    store = JobStore.__new__(JobStore)
    store.site_name = "site-a"
    store.umrs_instance_id = "new-instance"
    store.db_pool = _Pool(_Connection(cursor))
    reconciler = Reconciler(store)

    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "0")
    assert store.live_venue_session_ids() == []
    # Unlinked and dangling sessions remain boot blockers even when the
    # linked legacy job lane is disabled.
    assert "s.job_id = '' OR j.job_id IS NULL" in cursor.sql
    reconciler._require_extension_drains()

    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "1")
    with pytest.raises(ExtensionDrainRequired, match="extension_drain_required"):
        reconciler._require_extension_drains()

    cursor.rows_for_sql = lambda sql: (
        [("dangling-session",)] if "SELECT s.session_id" in sql else []
    )
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "0")
    with pytest.raises(ExtensionDrainRequired, match="extension_drain_required"):
        reconciler._require_extension_drains()


def test_unnamed_store_still_uses_the_shared_lane_when_disabled(monkeypatch):
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "0")
    assert _claim_store("").claim_next_jobs() == ["legacy-job"]


def test_admin_helper_counts_and_assigns(monkeypatch, capsys):
    from umrs.cli.admin import cascade, empty_venue

    count_cursor = _Cursor(rows=[("failed", 1), ("queued", 2)])
    count_pool = _Pool(_Connection(count_cursor))
    monkeypatch.setattr(cascade, "cli_db_pool", lambda: count_pool)
    assert empty_venue.cmd_count(SimpleNamespace(json=True), None) == 0
    assert json.loads(capsys.readouterr().out) == {"failed": 1, "queued": 2}
    assert "WHERE venue = ''" in count_cursor.sql
    assert "GROUP BY status" in count_cursor.sql

    assign_cursor = _Cursor(rowcount=2)
    assign_conn = _Connection(assign_cursor)
    assign_pool = _Pool(assign_conn)
    monkeypatch.setattr(cascade, "cli_db_pool", lambda: assign_pool)
    args = SimpleNamespace(venue="site-a", json=True)
    assert empty_venue.cmd_assign(args, None) == 0
    assert json.loads(capsys.readouterr().out) == {
        "assigned": 2,
        "venue": "site-a",
    }
    assert assign_cursor.params == ("site-a",)
    assert assign_conn.commits == 1


def test_admin_helper_rejects_an_empty_target():
    from umrs.cli.admin.empty_venue import assign_empty_venue_jobs

    with pytest.raises(ValueError, match="venue"):
        assign_empty_venue_jobs(_Connection(_Cursor()), "  ")


def test_empty_venue_admin_group_is_registered():
    from umrs.cli.admin.main import build_parser

    args = build_parser().parse_args(
        ["empty-venue", "assign", "site-a", "--json"]
    )
    assert (args.group, args.action, args.venue, args.json) == (
        "empty-venue",
        "assign",
        "site-a",
        True,
    )


def _env_pool_or_skip():
    pytest.importorskip("psycopg2")
    from umrs.shared.pg import build_sync_pool_from_env

    try:
        pool = build_sync_pool_from_env(min_conn=1, max_conn=2)
    except Exception as exc:
        pytest.skip(f"Postgres unavailable: {exc}")
    conn = pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("TRUNCATE jobs CASCADE")
            cur.execute("DELETE FROM job_attempts")
            cur.execute("DELETE FROM jobs")
    finally:
        pool.putconn(conn)
    return pool


@pytest.fixture
def pool(request):
    p = _env_pool_or_skip()
    request.addfinalizer(p.closeall)
    return p


def _store(pool: Any, site_name: str) -> JobStore:
    store = JobStore(pool, "test-instance")
    store.site_name = site_name
    return store


def _empty_job(store: JobStore, suffix: str) -> str:
    job = store.create_job(
        project_id="proj-x",
        user_id="alice",
        job_type=JobType.RESEARCH_LOOP,
        spec={"loop_id": f"legacy-{suffix}"},
        idempotency_key=None,
    )
    store.enqueue_job(job)
    return job


def test_two_named_stores_skip_a_real_empty_job_when_disabled(pool, monkeypatch):
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "0")
    legacy = _store(pool, "")
    job = _empty_job(legacy, "disabled")
    rccs = _store(pool, "site-a")
    bdrt = _store(pool, "site-b")

    assert rccs.claim_next_jobs(limit=10) == []
    assert bdrt.claim_next_jobs(limit=10) == []
    assert legacy.get_job(job).status.value == "queued"


def test_two_named_stores_can_share_real_empty_jobs_when_enabled(pool, monkeypatch):
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "1")
    legacy = _store(pool, "")
    job = _empty_job(legacy, "enabled")
    rccs = _store(pool, "site-a")
    bdrt = _store(pool, "site-b")

    # Claiming returns candidates; create_attempt performs the later state
    # transition, so both stores can observe the same legacy candidate.
    assert rccs.claim_next_jobs(limit=10) == [job]
    assert bdrt.claim_next_jobs(limit=10) == [job]
