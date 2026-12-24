"""Characterize venue resolution and exercise an explicitly scoped JobStore."""

from __future__ import annotations

import json
from unittest.mock import ANY

import pytest
from umrs.jobs.batch_slots import CLAIM_SLOT_CTE, CLAIM_SLOT_SQL
from umrs.jobs.models import JobType
from umrs.jobs.store import JobStore


class _Cursor:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def execute(self, sql, params=None):
        self.calls.append((sql, params))

    def fetchall(self):
        return []

    def fetchone(self):
        return (self.calls[-1][1][0],)


class _Connection:
    def __init__(self, calls):
        self.calls = calls

    def cursor(self, *_args, **_kwargs):
        return _Cursor(self.calls)

    def commit(self):
        pass

    def rollback(self):
        pass


class _Pool:
    def __init__(self):
        self.calls = []
        self.conn = _Connection(self.calls)

    def getconn(self):
        return self.conn

    def putconn(self, _conn):
        pass


@pytest.fixture(autouse=True)
def _no_schema(monkeypatch):
    monkeypatch.setattr(JobStore, "_ensure_schema", lambda _self: None)


def _sql(call) -> str:
    return " ".join(call[0].split())


def test_default_site_preserves_claim_and_insert_sql(monkeypatch):
    """Without the new argument, venue resolution and SQL stay unchanged."""
    monkeypatch.setattr("umrs.jobs.store.configured_site_name", lambda: "site-a")
    pool = _Pool()
    store = JobStore(pool, "test-instance")

    assert store.claim_next_jobs(limit=7) == []
    claim = pool.calls[-1]
    assert _sql(claim) == (
        f"{' '.join(CLAIM_SLOT_CTE.split())} "
        "SELECT job_id FROM jobs WHERE status = %s AND next_run_at <= %s "
        "AND (venue = '' OR venue = %s) "
        "AND NOT (job_type = ANY(%s::text[])) "
        f"AND {' '.join(CLAIM_SLOT_SQL.split())} "
        "ORDER BY priority DESC, next_run_at ASC LIMIT %s FOR UPDATE SKIP LOCKED"
    )
    assert claim[1][0] == "queued"
    assert claim[1][2:] == ("site-a", [], 4, 4, 7)

    job_id = store.create_job(
        project_id="project-1",
        user_id="user-1",
        job_type=JobType.RESEARCH_LOOP,
        spec={"loop_id": "loop-1"},
        idempotency_key="key-1",
    )
    insert = pool.calls[-1]
    assert _sql(insert) == (
        "INSERT INTO jobs ( job_id, project_id, user_id, job_type, spec, "
        "idempotency_key, status, priority, desired_max_attempts, restart_policy, "
        "ttl_seconds, venue, created_at, updated_at ) "
        "VALUES ( %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s ) "
        "ON CONFLICT (project_id, idempotency_key) DO NOTHING RETURNING job_id"
    )
    assert insert[1] == (
        job_id,
        "project-1",
        "user-1",
        "research_loop_job",
        json.dumps({"loop_id": "loop-1"}),
        "key-1",
        "planned",
        0,
        3,
        "on_crash",
        None,
        "site-a",
        ANY,
        ANY,
    )


def test_explicit_site_scopes_claims_and_writes(monkeypatch):
    """An explicit venue wins over the process's configured venue."""
    monkeypatch.setattr("umrs.jobs.store.configured_site_name", lambda: "site-a")
    pool = _Pool()
    store = JobStore(pool, "test-instance", site_name="site-b")

    assert store.claim_next_jobs(limit=7) == []
    claim = pool.calls[-1]
    assert _sql(claim) == (
        f"{' '.join(CLAIM_SLOT_CTE.split())} "
        "SELECT job_id FROM jobs WHERE status = %s AND next_run_at <= %s "
        "AND (venue = '' OR venue = %s) "
        "AND NOT (job_type = ANY(%s::text[])) "
        f"AND {' '.join(CLAIM_SLOT_SQL.split())} "
        "ORDER BY priority DESC, next_run_at ASC LIMIT %s FOR UPDATE SKIP LOCKED"
    )
    assert claim[1][2:] == ("site-b", [], 4, 4, 7)

    store.create_job(
        project_id="project-1",
        user_id="user-1",
        job_type=JobType.RESEARCH_LOOP,
        spec={"loop_id": "loop-1"},
        idempotency_key="key-1",
    )
    insert = pool.calls[-1]
    assert "venue, created_at, updated_at" in _sql(insert)
    assert insert[1][11] == "site-b"


def test_explicit_site_scopes_empty_lane_and_attempt_listing(monkeypatch):
    monkeypatch.setattr("umrs.jobs.store.configured_site_name", lambda: "site-a")
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "0")
    pool = _Pool()
    store = JobStore(pool, site_name="site-b")

    assert store.claim_next_jobs() == []
    assert "AND (venue = %s)" in _sql(pool.calls[-1])
    assert pool.calls[-1][1][2:] == ("site-b", [], 4, 4, 10)

    assert store.get_active_attempts() == []
    attempts = pool.calls[-1]
    assert "AND (j.venue = %s)" in _sql(attempts)
    assert attempts[1] == ("submitted", "running", "site-b")


def test_explicit_empty_site_does_not_resolve_configuration(monkeypatch):
    monkeypatch.setattr(
        "umrs.jobs.store.configured_site_name",
        lambda: pytest.fail("configured_site_name must not be called"),
    )
    pool = _Pool()
    store = JobStore(pool, site_name="")

    assert store.claim_next_jobs() == []
    assert "AND (venue = '' OR venue = %s)" in _sql(pool.calls[-1])
    assert pool.calls[-1][1][2:] == ("", [], 4, 4, 10)
