"""R4 trust revocation participates atomically in research-session archive."""

from __future__ import annotations

import sqlite3
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_research_sessions import _client_with_session_store
from umrs.research_sessions.store import SessionStore

from umrs_r4.trust.access import set_trust_store
from umrs_r4.trust.store import TrustAllowlistStore


@pytest.fixture(autouse=True)
def _mvp_mode(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    yield
    set_trust_store(None)


def _fixture():
    shared = sqlite3.connect(":memory:", check_same_thread=False)
    trust = TrustAllowlistStore(conn=shared)
    set_trust_store(trust)
    sessions = SessionStore(conn=shared)
    client = _client_with_session_store(sessions)
    sid = client.post(
        "/umrs/research/sessions", json={"project_id": "p9", "research_goal": "x"}
    ).json()["session"]["session_id"]
    return shared, trust, sessions, client, sid


def test_patch_archive_cascades_trust_revoke():
    shared, trust, _sessions, client, sid = _fixture()
    trust.grant("alice", "shell_exec", scope=f"session:{sid}")
    trust.grant("alice", "keep", scope="system")
    response = client.patch(f"/umrs/research/sessions/{sid}", json={"status": "archived"})
    assert response.status_code == 200
    assert response.json()["session"]["status"] == "archived"
    assert trust.check("alice", "shell_exec", scope=f"session:{sid}") is None
    assert trust.check("alice", "keep", scope="system") is not None
    audit = shared.execute(
        "SELECT session_id, tool_name, reason FROM companion_trust_revoke_log"
    ).fetchall()
    assert len(audit) == 1
    assert audit[0]["reason"] == "session_archived"
    assert audit[0]["session_id"] == sid


def test_patch_archive_with_other_fields_cascades_too():
    shared, trust, _sessions, client, sid = _fixture()
    trust.grant("alice", "shell_exec", scope=f"session:{sid}")
    response = client.patch(
        f"/umrs/research/sessions/{sid}",
        json={"status": "archived", "title": "Final title"},
    )
    assert response.status_code == 200
    body = response.json()["session"]
    assert body["status"] == "archived" and body["title"] == "Final title"
    assert trust.check("alice", "shell_exec", scope=f"session:{sid}") is None
    tomb = shared.execute(
        "SELECT session_id FROM companion_session_archives WHERE session_id = ?",
        (sid,),
    ).fetchone()
    assert tomb is not None


def test_archive_rollback_when_cascade_fails():
    shared, trust, _sessions, client, sid = _fixture()
    trust.grant("alice", "shell_exec", scope=f"session:{sid}")
    original = TrustAllowlistStore.archive_session_conn

    def fail_after_cascade(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise sqlite3.OperationalError("injected cascade failure")

    with patch.object(TrustAllowlistStore, "archive_session_conn", new=fail_after_cascade):
        response = client.patch(f"/umrs/research/sessions/{sid}", json={"status": "archived"})
    assert response.status_code == 500
    got = shared.execute(
        "SELECT status FROM research_sessions WHERE session_id = ?", (sid,)
    ).fetchone()
    assert got is not None and got[0] != "archived"
    assert (
        shared.execute(
            "SELECT COUNT(*) FROM companion_session_archives WHERE session_id = ?",
            (sid,),
        ).fetchone()[0]
        == 0
    )
    assert trust.check("alice", "shell_exec", scope=f"session:{sid}") is not None


def test_grant_after_archive_is_410():
    from umrs_r4.api.trust_routes import router as companion_router

    _shared, _trust, _sessions, client, sid = _fixture()
    response = client.patch(f"/umrs/research/sessions/{sid}", json={"status": "archived"})
    assert response.status_code == 200
    app = FastAPI()
    app.include_router(companion_router)
    companion_client = TestClient(app)
    grant = companion_client.put(
        "/umrs/companion/trust",
        json={"tool_name": "shell_exec", "scope": f"session:{sid}", "ttl_sec": 600},
    )
    assert grant.status_code == 410
