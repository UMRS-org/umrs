"""Active-project admission quota (maintainer decision 2026-12-02).

Every account may own a limited number of ACTIVE projects across the shared
platform: 30 by default (2026-12-04, was 5). The cases below pin the limit to
five through the environment so they stay small; the default has its own cases.
Retired projects and memberships do not count. Existing-id registration stays
idempotent, including at the cap, and admin minting charges the target owner.
"""

from __future__ import annotations

import os
import threading
import uuid

import pytest
from fastapi import HTTPException
from tests.test_api_projects import _client, _Conn, _headers
from umrs.api.projects import ProjectStore

LOCK_CLASS = 0x50524A43
STARTS = 8
LIMIT_KEY = "UMRS_ACTIVE_PROJECTS_PER_USER_MAX"


@pytest.fixture(autouse=True)
def _limit_of_five(monkeypatch) -> None:
    monkeypatch.setenv(LIMIT_KEY, "5")


def _assert_quota(exc: HTTPException, *, current: int = 5, limit: int = 5) -> None:
    assert exc.status_code == 429
    assert exc.headers["x-platform-error-code"] == "quota.active_projects_exceeded"
    text = str(exc.detail)
    assert f"current={current}" in text
    assert f"limit={limit}" in text


class TestActiveProjectQuota:
    def test_sixth_active_project_is_refused_but_another_owner_can_create(self) -> None:
        store = ProjectStore(_Conn())
        for index in range(5):
            store.create(f"p-{index}", owner_id="alice")

        with pytest.raises(HTTPException) as err:
            store.create("p-sixth", owner_id="alice")

        _assert_quota(err.value)
        assert "p-sixth" not in store._conn.rows
        assert store.create("p-sixth", owner_id="bob")["owner_id"] == "bob"

    def test_existing_id_is_idempotent_at_the_cap(self) -> None:
        store = ProjectStore(_Conn())
        for index in range(5):
            store.create(f"p-{index}", name=f"original-{index}", owner_id="alice")

        row = store.create("p-0", name="replacement", owner_id="bob")

        assert row["name"] == "original-0"
        assert row["owner_id"] == "alice"
        assert store.create("p-0", owner_id="alice")["status"] == "active"

    def test_retired_projects_free_a_slot_without_resurrection(self) -> None:
        store = ProjectStore(_Conn())
        for index in range(5):
            store.create(f"p-{index}", owner_id="alice")
        store.retire("p-0")
        store.retire("p-1")

        assert store.create("p-new", owner_id="alice")["status"] == "active"
        assert store.create("p-next", owner_id="alice")["status"] == "active"
        assert store.create("p-0", owner_id="alice")["status"] == "retired"
        with pytest.raises(HTTPException) as err:
            store.create("p-over", owner_id="alice")
        _assert_quota(err.value)

    def test_the_default_limit_is_thirty(self, monkeypatch) -> None:
        monkeypatch.delenv(LIMIT_KEY)
        store = ProjectStore(_Conn())
        for index in range(30):
            store.create(f"p-{index}", owner_id="alice")
        with pytest.raises(HTTPException) as err:
            store.create("p-over", owner_id="alice")
        _assert_quota(err.value, current=30, limit=30)

    def test_zero_is_uncapped_and_an_invalid_value_falls_back_to_the_default(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("UMRS_ACTIVE_PROJECTS_PER_USER_MAX", "0")
        store = ProjectStore(_Conn())
        for index in range(31):
            store.create(f"p-{index}", owner_id="alice")

        monkeypatch.setenv("UMRS_ACTIVE_PROJECTS_PER_USER_MAX", "not-a-number")
        with pytest.raises(HTTPException) as err:
            store.create("p-over", owner_id="alice")
        _assert_quota(err.value, current=31, limit=30)

    def test_negative_limit_falls_back_to_the_default_not_uncapped(self, monkeypatch) -> None:
        monkeypatch.setenv("UMRS_ACTIVE_PROJECTS_PER_USER_MAX", "-1")
        store = ProjectStore(_Conn())
        for index in range(30):
            store.create(f"p-{index}", owner_id="alice")
        with pytest.raises(HTTPException) as err:
            store.create("p-over", owner_id="alice")
        _assert_quota(err.value, current=30, limit=30)

    def test_admin_mint_charges_the_target_owner_not_the_admin(self) -> None:
        store = ProjectStore(_Conn())
        for index in range(5):
            store.create(f"p-{index}", owner_id="alice")
        client = _client(store)

        refused = client.post(
            "/umrs/projects",
            json={"project_id": "alice-sixth", "for_user": "alice"},
            headers=_headers("bob", admin=True),
        )
        assert refused.status_code == 429
        assert refused.headers["x-platform-error-code"] == "quota.active_projects_exceeded"

        allowed = client.post(
            "/umrs/projects",
            json={"project_id": "bob-first", "for_user": "bob"},
            headers=_headers("bob", admin=True),
        )
        assert allowed.status_code == 201
        assert allowed.json()["project"]["owner_id"] == "bob"

    def test_username_and_oidc_subject_share_one_quota_bucket(self, monkeypatch) -> None:
        # A second front cannot resolve the subject locally. The shared users
        # registry still gives both aliases one bucket and one advisory lock.
        monkeypatch.setattr("umrs.api.projects._standing_record", lambda _user: None)
        conn = _Conn()
        conn.account_aliases["alice"] = [("alice", "241723")]
        conn.account_aliases["241723"] = [("alice", "241723")]
        store = ProjectStore(conn)
        for index in range(5):
            owner = "alice" if index % 2 == 0 else "241723"
            store.create(f"p-{index}", owner_id=owner)

        with pytest.raises(HTTPException) as err:
            store.create("p-sixth", owner_id="241723")
        _assert_quota(err.value)

    def test_conflicting_aliases_fail_closed_for_every_entry_identity(self) -> None:
        records = [("alice", "241723"), ("bob", "241723")]
        for identity in ("alice", "bob", "241723"):
            conn = _Conn()
            conn.account_aliases[identity] = records
            with pytest.raises(HTTPException) as err:
                ProjectStore(conn).create("p-new", owner_id=identity)
            assert err.value.status_code == 503
            assert err.value.headers["x-platform-error-code"] == "projects.unavailable"

    def test_an_unknown_owner_fails_closed_instead_of_using_a_raw_quota_bucket(self) -> None:
        conn = _Conn()
        conn.account_aliases["alice"] = None
        with pytest.raises(HTTPException) as err:
            ProjectStore(conn).create("p-new", owner_id="alice")
        assert err.value.status_code == 503
        assert err.value.headers["x-platform-error-code"] == "projects.unavailable"


def _db_url() -> str | None:
    explicit = os.environ.get("UMRS_TEST_DB_URL")
    if explicit:
        return explicit
    host = os.environ.get("POSTGRES_HOST")
    if not host:
        return None
    return (
        f"postgresql://{os.environ.get('POSTGRES_USER', 'test')}:"
        f"{os.environ.get('POSTGRES_PASSWORD', 'test')}@{host}:"
        f"{os.environ.get('POSTGRES_PORT', '5432')}/{os.environ.get('POSTGRES_DB', 'umrs_test')}"
    )


needs_pg = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")


@pytest.fixture
def pg_pool():
    from psycopg2.pool import ThreadedConnectionPool

    pool = ThreadedConnectionPool(1, 2 * STARTS + 2, _db_url())
    yield pool
    pool.closeall()


def _assert_two_rows_and_no_locks(pool, owner: str, subject: str) -> None:
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM projects WHERE owner_id = ANY(%s) AND status = 'active'",
                ([owner, subject],),
            )
            assert cur.fetchone()[0] == 2
            cur.execute(
                "SELECT COUNT(*) FROM pg_locks WHERE locktype = 'advisory' AND classid = %s",
                (LOCK_CLASS,),
            )
            assert cur.fetchone()[0] == 0
        conn.rollback()
    finally:
        pool.putconn(conn)


def _assert_parallel_outcomes(threads, outcomes, pool, owner: str, subject: str) -> None:
    assert all(not thread.is_alive() for thread in threads)
    assert outcomes.count("ok") == 2
    assert outcomes.count(429) == STARTS - 2
    _assert_two_rows_and_no_locks(pool, owner, subject)


def _delete_owner_projects(pool, owner: str, subject: str) -> None:
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM projects WHERE owner_id = ANY(%s)", ([owner, subject],))
        conn.commit()
    finally:
        pool.putconn(conn)


def _seed_account(conn, username: str, subject: str, venue: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO users (username, oidc_subject, venue) VALUES (%s, %s, %s)",
            (username, subject, venue),
        )
    conn.commit()


def _seed_account_on_one_front(pool, owner: str, subject: str) -> None:
    conn = pool.getconn()
    try:
        _seed_account(conn, owner, subject, "front-a-only")
    finally:
        pool.putconn(conn)


def _delete_accounts(pool, owners: list[str]) -> None:
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE username = ANY(%s)", (owners,))
        conn.commit()
    finally:
        pool.putconn(conn)


def _assert_transitive_alias_conflicts(pool) -> None:
    suffix = uuid.uuid4().hex[:12]
    owners = [f"alias-a-{suffix}", f"alias-b-{suffix}"]
    subject = f"shared-subject-{suffix}"
    conn = pool.getconn()
    try:
        _seed_account(conn, owners[0], subject, "front-a")
        _seed_account(conn, owners[1], subject, "front-b")
        for identity in [*owners, subject]:
            with pytest.raises(HTTPException) as err:
                ProjectStore(conn).create(f"{identity}-new", owner_id=identity)
            assert err.value.status_code == 503
            assert err.value.headers["x-platform-error-code"] == "projects.unavailable"
    finally:
        pool.putconn(conn)
        _delete_accounts(pool, owners)


@needs_pg
def test_parallel_creation_never_exceeds_the_cap_or_leaves_locks(pg_pool, monkeypatch):
    pool = pg_pool
    owner = f"quota-{uuid.uuid4().hex[:12]}"
    subject = f"subject-{uuid.uuid4().hex[:12]}"
    ids = [f"{owner}-{index}" for index in range(STARTS)]
    monkeypatch.setenv("UMRS_ACTIVE_PROJECTS_PER_USER_MAX", "2")
    _assert_transitive_alias_conflicts(pool)
    _seed_account_on_one_front(pool, owner, subject)
    barrier = threading.Barrier(STARTS)
    outcomes: list[str | int] = []

    def one(project_id: str, identity: str) -> None:
        conn = pool.getconn()
        try:
            barrier.wait(10)
            ProjectStore(conn).create(project_id, owner_id=identity)
            outcomes.append("ok")
        except HTTPException as exc:
            outcomes.append(exc.status_code)
        finally:
            pool.putconn(conn)

    try:
        threads = [
            threading.Thread(target=one, args=(pid, owner if i % 2 == 0 else subject))
            for i, pid in enumerate(ids)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        _assert_parallel_outcomes(threads, outcomes, pool, owner, subject)
    finally:
        _delete_owner_projects(pool, owner, subject)
        _delete_accounts(pool, [owner])


def _seed_subjectless_accounts(conn, owner: str, others: list[str]) -> None:
    # What `umrs-server admin user add` writes with no identity provider:
    # one row per front, the subject blank (the column is NOT NULL, so '').
    _seed_account(conn, owner, "", "front-a")
    _seed_account(conn, owner, "", "front-b")
    _seed_account(conn, others[0], "", "front-a")
    _seed_account(conn, others[1], " ", "front-b")


@needs_pg
def test_accounts_without_a_subject_are_not_aliases_of_each_other(pg_pool) -> None:
    # 2026-12-03, live on every front: a blank oidc_subject matched every
    # other blank one, so each token-authenticated account resolved to all of
    # them and project creation answered "conflicting identities" (503).
    from umrs.api.projects import _owner_ids_for_creation

    suffix = uuid.uuid4().hex[:12]
    owner = f"blank-a-{suffix}"
    others = [f"blank-b-{suffix}", f"blank-c-{suffix}"]
    conn = pg_pool.getconn()
    try:
        _seed_subjectless_accounts(conn, owner, others)
        assert _owner_ids_for_creation(conn, owner) == [owner]
        assert _owner_ids_for_creation(conn, others[1]) == [others[1]]
        conn.rollback()
        ProjectStore(conn).create(f"{owner}-p", owner_id=owner)
    finally:
        pg_pool.putconn(conn)
        _delete_owner_projects(pg_pool, owner, owner)
        _delete_accounts(pg_pool, [owner, *others])
