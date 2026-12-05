"""The R4 venue session row preserves resolved policy through a job restart."""

from __future__ import annotations

import os
from typing import Any

import pytest
from test_session_policy_store import _NoCommit, _OneConnPool


@pytest.fixture()
def pg_conn(request: pytest.FixtureRequest) -> Any:
    psycopg2 = pytest.importorskip("psycopg2")
    url = request.config.getoption("--db-url", default=None) or os.environ.get("UMRS_TEST_DB_URL")
    if not url:
        pytest.skip("no UMRS_TEST_DB_URL")
    conn = psycopg2.connect(url)
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


@pytest.mark.integration
def test_the_session_row_keeps_its_policy_through_a_job_restart(pg_conn):
    from umrs_r4.venues.venue_sessions import VenueSessionStore

    with pg_conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM information_schema.columns WHERE table_name = "
            "'companion_venue_sessions' AND column_name = 'policy'"
        )
        assert cur.fetchone() is not None, "run the current migrations before the extension suite"
    store = VenueSessionStore(_OneConnPool(_NoCommit(pg_conn)))
    reserve = {
        "session_id": "rs1-policy-test",
        "user_id": "alice",
        "subnet": "172.30.250.0/24",
        "source_names": ("openai-main",),
        "source_ids": ("11111111-1111-4111-8111-111111111111",),
        "default_source_id": "11111111-1111-4111-8111-111111111111",
        "default_source_name": "openai-main",
        "web_policy": "none",
    }
    policy = {"web": {"mode": "none", "domains": []}, "origin": {"web.mode": "choice"}}
    assert store.upsert_provisioning(**reserve, policy=policy).policy == policy
    assert store.upsert_provisioning(**reserve, job_id="job-2").policy == policy
    assert store.get("rs1-policy-test").to_dict()["policy"] == policy
