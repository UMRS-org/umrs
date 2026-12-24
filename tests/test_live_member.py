"""``user_buckets.is_live_member``: the stager's membership question."""

from __future__ import annotations

import os

import pytest
from umrs.shared.storage import user_buckets as ub


class _Pool:
    def __init__(self):
        self.returned = 0

    def getconn(self):
        return self

    def rollback(self):
        pass

    def putconn(self, _conn):
        self.returned += 1


@pytest.fixture
def pool(monkeypatch):
    pool = _Pool()
    monkeypatch.setattr(ub, "_default_pool", lambda: pool)
    monkeypatch.setattr(ub, "_member_projects", lambda _conn, _user: {"proj-a", "default"})
    return pool


def test_only_a_live_project_answers_yes(pool):
    assert ub.is_live_member("alice", "proj-a")
    assert not ub.is_live_member("alice", "proj-b")
    assert pool.returned == 2


@pytest.mark.parametrize(("user", "project"), [("", "proj-a"), ("alice", ""), ("alice", "default")])
def test_no_user_no_project_and_the_commons_answer_no(pool, user, project):
    assert not ub.is_live_member(user, project)
    assert pool.returned == 0


def test_an_unreadable_membership_raises(pool, monkeypatch):
    def unreadable(_conn, _user):
        raise RuntimeError("users row unreadable")

    monkeypatch.setattr(ub, "_member_projects", unreadable)
    with pytest.raises(RuntimeError):
        ub.is_live_member("alice", "proj-a")
    assert pool.returned == 1


def test_without_a_registry_nobody_is_a_member(monkeypatch):
    monkeypatch.setattr(ub, "_default_pool", lambda: None)
    assert not ub.is_live_member("alice", "proj-a")


@pytest.mark.skipif(not os.environ.get("UMRS_TEST_DB_URL"), reason="needs UMRS_TEST_DB_URL")
def test_owner_and_retired_project_against_postgres(monkeypatch):
    from types import SimpleNamespace

    import psycopg2.pool
    from umrs.admin import account_cascade

    pool = psycopg2.pool.SimpleConnectionPool(1, 2, os.environ["UMRS_TEST_DB_URL"])
    record = SimpleNamespace(username="pytest-own", projects=["pytest-old"], disabled=False)
    monkeypatch.setattr(ub, "_default_pool", lambda: pool)
    monkeypatch.setattr(account_cascade, "read_record", lambda _user: record)
    ids = ["pytest-live", "pytest-old"]
    conn = pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("DELETE FROM projects WHERE project_id = ANY(%s)", (ids,))
            cur.execute(
                "INSERT INTO projects (project_id, name, owner_id, status) VALUES "
                "('pytest-live', 'pytest-live', 'pytest-own', 'active'),"
                " ('pytest-old', 'pytest-old', 'pytest-other', 'retired')"
            )
        assert ub.is_live_member("pytest-own", "pytest-live")
        assert not ub.is_live_member("pytest-own", "pytest-old")
        record.disabled = True
        assert not ub.is_live_member("pytest-own", "pytest-live")
    finally:
        with conn, conn.cursor() as cur:
            cur.execute("DELETE FROM projects WHERE project_id = ANY(%s)", (ids,))
        pool.putconn(conn)
        pool.closeall()
