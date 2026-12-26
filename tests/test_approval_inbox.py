"""Durable approval inbox (ADR-036 amendment (a), WP-05 round 1; G-P8-1).

- store semantics: idempotent request, terminal decisions, owner filter
- durability: a decision recorded by one process instance is read by another
- facade: ``tool_approvals`` delegates to the configured store, reports durability
- routes: owner-scoped pending list, 404 for non-owners, ``always`` → mode flip
  + session-scope trust row, durability surfaced
- migration 0081 shape
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.companion_trust.approval_inbox import ApprovalInboxStore
from umrs.knowledge import tool_approvals

ACTION = {"kind": "workflow_trigger", "workflow_name": "wf-x", "params": {"a": 1}}


@pytest.fixture(autouse=True)
def _reset_facade():
    tool_approvals.configure(None)
    yield
    tool_approvals.configure(None)


class TestStore:
    def test_request_is_idempotent_and_carries_owner_job_attempt(self):
        store = ApprovalInboxStore()
        first = store.request(
            "loop-1",
            2,
            ACTION,
            approval_id="appr-1",
            user_id="alice",
            job_id="job-1",
            attempt_id="att-1",
        )
        second = store.request("loop-1", 2, {"other": True}, approval_id="appr-1")
        assert first["id"] == second["id"] == "appr-1"
        assert second["action"] == ACTION  # first write wins
        assert (second["user_id"], second["job_id"], second["attempt_id"]) == (
            "alice",
            "job-1",
            "att-1",
        )
        assert second["status"] == "pending"
        assert len(store.pending()) == 1

    def test_decide_is_terminal(self):
        store = ApprovalInboxStore()
        store.request("loop-1", 1, ACTION, approval_id="appr-1")
        decided = store.decide("appr-1", "once", "alice")
        assert decided["status"] == "approved"
        assert decided["decision"] == "once"
        assert decided["decided_by"] == "alice"
        assert decided["decided_at"]
        with pytest.raises(ValueError, match="already decided"):
            store.decide("appr-1", "no", "alice")
        with pytest.raises(KeyError):
            store.decide("appr-missing", "once", "alice")
        with pytest.raises(ValueError, match="decision"):
            store.decide("appr-1", "bogus", "alice")
        assert store.pending() == []
        # rejection path
        store.request("loop-1", 2, ACTION, approval_id="appr-2")
        assert store.decide("appr-2", "no", "alice")["status"] == "rejected"

    def test_decision_records_deciding_session(self, tmp_path: Path):
        path = tmp_path / "approvals.db"
        store = ApprovalInboxStore(path=path)
        store.request("loop-1", 1, ACTION, approval_id="appr-1", user_id="alice")
        decided = store.decide("appr-1", "once", "alice", deciding_session_id="session-1")
        assert decided["deciding_session_id"] == "session-1"

        store.request("loop-1", 2, ACTION, approval_id="appr-2", user_id="alice")
        without_session = store.decide("appr-2", "no", "alice")
        assert without_session["deciding_session_id"] == ""

        restarted = ApprovalInboxStore(path=path)
        assert restarted.get("appr-1")["deciding_session_id"] == "session-1"
        assert restarted.get("appr-2")["deciding_session_id"] == ""
        with sqlite3.connect(path) as conn:
            row = conn.execute(
                "SELECT deciding_session_id FROM companion_approval_inbox "
                "WHERE approval_id = 'appr-1'"
            ).fetchone()
        assert row == ("session-1",)

    def test_existing_sqlite_rows_gain_an_empty_deciding_session(self, tmp_path: Path):
        from umrs.companion_trust.schema import CREATE_APPROVAL_INBOX_TABLE, sqliteify

        path = tmp_path / "approvals.db"
        legacy_schema = sqliteify(CREATE_APPROVAL_INBOX_TABLE).replace(
            ",\n    deciding_session_id TEXT NOT NULL DEFAULT ''", ""
        )
        with sqlite3.connect(path) as conn:
            conn.executescript(legacy_schema)
            conn.execute(
                "INSERT INTO companion_approval_inbox (approval_id, loop_id) "
                "VALUES ('legacy', 'loop-1')"
            )

        record = ApprovalInboxStore(path=path).get("legacy")
        assert record is not None
        assert record["deciding_session_id"] == ""

    def test_pending_is_owner_scoped_with_ownerless_visible(self):
        store = ApprovalInboxStore()
        store.request("loop-a", 1, ACTION, approval_id="a-alice", user_id="alice")
        store.request("loop-b", 1, ACTION, approval_id="b-bob", user_id="bob")
        store.request("loop-c", 1, ACTION, approval_id="c-nobody")
        assert {r["id"] for r in store.pending(user_id="alice")} == {"a-alice", "c-nobody"}
        assert {r["id"] for r in store.pending(user_id="bob")} == {"b-bob", "c-nobody"}
        assert {r["id"] for r in store.pending()} == {"a-alice", "b-bob", "c-nobody"}
        assert [r["id"] for r in store.pending(loop_id="loop-b")] == ["b-bob"]

    def test_decision_survives_process_restart(self, tmp_path: Path):
        path = str(tmp_path / "inbox.sqlite")
        first_process = ApprovalInboxStore(path=path)
        first_process.request("loop-1", 3, ACTION, approval_id="appr-1", user_id="alice")
        # "another client" decides while the first process is gone
        other_client = ApprovalInboxStore(path=path)
        other_client.decide("appr-1", "once", "alice")
        # "restarted" process reads the decision — no re-ask needed
        restarted = ApprovalInboxStore(path=path)
        record = restarted.request("loop-1", 3, ACTION, approval_id="appr-1")
        assert record["status"] == "approved"
        assert restarted.pending() == []

    def test_durability_labels(self, tmp_path: Path):
        assert ApprovalInboxStore().durability == "process"
        assert ApprovalInboxStore(path=str(tmp_path / "x.sqlite")).durability == "sqlite"


class TestFacade:
    def test_unconfigured_facade_is_process_local_and_says_so(self):
        assert tool_approvals.durability() == "process"
        tool_approvals.request_approval("loop-1", 1, ACTION, approval_id="appr-1")
        assert tool_approvals.get("appr-1")["status"] == "pending"

    def test_configure_switches_store(self, tmp_path: Path):
        store = ApprovalInboxStore(path=str(tmp_path / "inbox.sqlite"))
        tool_approvals.configure(store)
        assert tool_approvals.durability() == "sqlite"
        tool_approvals.request_approval(
            "loop-1", 1, ACTION, approval_id="appr-1", user_id="alice", job_id="job-9"
        )
        assert store.get("appr-1")["job_id"] == "job-9"
        tool_approvals.configure(None)
        assert tool_approvals.get("appr-1") is None  # fresh process-local store


def _migration(name: str) -> str:
    root = Path(__file__).resolve().parents[1] / "src" / "umrs" / "migrations"
    return (root / name).read_text(encoding="utf-8")


def test_migration_0081_shape():
    sql = _migration("0081_companion_approval_inbox.sql")
    assert "CREATE TABLE IF NOT EXISTS companion_approval_inbox" in sql
    assert "CHECK (status IN ('pending', 'approved', 'rejected'))" in sql
    assert "idx_companion_approval_inbox_pending" in sql
    for column in ("loop_id", "iteration", "user_id", "job_id", "attempt_id", "action"):
        assert column in sql


def test_migration_0181_adds_deciding_session():
    sql = _migration("0181_approval_deciding_session.sql")
    assert "ALTER TABLE companion_approval_inbox" in sql
    assert "ADD COLUMN IF NOT EXISTS deciding_session_id TEXT NOT NULL DEFAULT ''" in sql


def test_schema_module_mirrors_migration_and_bumps_version():
    from pathlib import Path

    from umrs.companion_trust import schema
    from umrs.companion_trust.schema import (
        COMPANION_TRUST_SCHEMA_VERSION,
        CREATE_APPROVAL_INBOX_TABLE,
        UPGRADE_APPROVAL_INBOX_DECIDING_SESSION,
    )

    # v5 (D-52): approval decisions record the answering companion session.
    assert COMPANION_TRUST_SCHEMA_VERSION == 5
    assert "companion_approval_inbox" in CREATE_APPROVAL_INBOX_TABLE
    assert "deciding_session_id TEXT NOT NULL DEFAULT ''" in CREATE_APPROVAL_INBOX_TABLE
    assert "deciding_session_id TEXT NOT NULL DEFAULT ''" in (
        UPGRADE_APPROVAL_INBOX_DECIDING_SESSION
    )
    # umrs can be a namespace package (umrs.__file__ is None in CI), so the
    # path is anchored on a real module: companion_trust/schema.py.
    umrs_dir = Path(schema.__file__).parents[1]
    migration = umrs_dir / "migrations" / "0098_chat_turn_approvals.sql"
    assert "CREATE TABLE IF NOT EXISTS chat_turn_approvals" in migration.read_text()


# ── routes ──────────────────────────────────────────────────────────────────


def _app(actor: str) -> TestClient:
    from umrs.api.companion import _strict_headers, router

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_strict_headers] = lambda: actor
    return TestClient(app)


class TestRoutes:
    def test_pending_is_owner_scoped(self):
        tool_approvals.request_approval("loop-a", 1, ACTION, approval_id="a-alice", user_id="alice")
        tool_approvals.request_approval("loop-b", 1, ACTION, approval_id="b-bob", user_id="bob")
        tool_approvals.request_approval("loop-c", 1, ACTION, approval_id="c-nobody")
        body = _app("alice").get("/umrs/companion/approvals/pending").json()
        assert {r["id"] for r in body["pending"]} == {"a-alice", "c-nobody"}
        assert body["durability"] == "process"
        narrowed = _app("alice").get("/umrs/companion/approvals/pending?loop_id=loop-a").json()
        assert [r["id"] for r in narrowed["pending"]] == ["a-alice"]

    def test_decision_by_non_owner_is_404(self):
        # H-1 (2026-10-18): this pinned 401 "approval ownership mismatch",
        # which told a non-owner that the approval exists; another user's
        # approval now reads as not found, like an unknown id.
        tool_approvals.request_approval("loop-a", 1, ACTION, approval_id="a-alice", user_id="alice")
        resp = _app("bob").post(
            "/umrs/companion/approvals/a-alice/decision", json={"decision": "once"}
        )
        assert resp.status_code == 404
        assert tool_approvals.get("a-alice")["status"] == "pending"

    def test_decision_unknown_404_and_repeat_409(self):
        client = _app("alice")
        assert (
            client.post(
                "/umrs/companion/approvals/nope/decision", json={"decision": "once"}
            ).status_code
            == 404
        )
        tool_approvals.request_approval("loop-a", 1, ACTION, approval_id="a-1", user_id="alice")
        first = client.post("/umrs/companion/approvals/a-1/decision", json={"decision": "no"})
        assert first.status_code == 200
        assert first.json()["status"] == "rejected"
        assert first.json()["durability"] == "process"
        again = client.post("/umrs/companion/approvals/a-1/decision", json={"decision": "once"})
        assert again.status_code == 409

    def test_decision_route_records_deciding_session_header(self, tmp_path: Path):
        path = tmp_path / "approvals.db"
        tool_approvals.configure(ApprovalInboxStore(path=path))
        tool_approvals.request_approval("loop-1", 1, ACTION, approval_id="a-1", user_id="alice")
        resp = _app("alice").post(
            "/umrs/companion/approvals/a-1/decision",
            json={"decision": "once"},
            headers={"x-r4-session-id": "session-1"},
        )
        assert resp.status_code == 200
        assert resp.json()["deciding_session_id"] == "session-1"
        assert tool_approvals.get("a-1")["deciding_session_id"] == "session-1"

        tool_approvals.request_approval("loop-1", 2, ACTION, approval_id="a-2", user_id="alice")
        resp = _app("alice").post("/umrs/companion/approvals/a-2/decision", json={"decision": "no"})
        assert resp.status_code == 200
        assert resp.json()["deciding_session_id"] == ""
        assert tool_approvals.get("a-2")["deciding_session_id"] == ""

        restarted = ApprovalInboxStore(path=path)
        assert restarted.get("a-1")["deciding_session_id"] == "session-1"
        assert restarted.get("a-2")["deciding_session_id"] == ""

    @pytest.mark.parametrize(
        "mark", [{"x-umrs-actor": "agent"}, {"x-r4-actor": "agent"}, {"x-r4-scope": "t"}]
    )
    def test_an_agent_cannot_answer(self, mark):
        tool_approvals.request_approval("loop-a", 1, ACTION, approval_id="a-1", user_id="alice")
        url = "/umrs/companion/approvals/a-1/decision"
        refused = _app("alice").post(url, json={"decision": "once"}, headers=mark)
        assert refused.status_code == 403
        assert refused.headers["x-platform-error-code"] == "companion.forbidden"
        assert "person" in refused.json()["detail"]
        assert tool_approvals.get("a-1")["status"] == "pending"
        person = _app("alice").post(url, json={"decision": "once"}, headers={"x-r4-actor": "user"})
        assert person.status_code == 200
        assert tool_approvals.get("a-1")["decided_by"] == "alice"

    def test_always_flips_loop_to_auto_without_an_extension(self, monkeypatch):
        from umrs.api import loop as loop_api
        from umrs.knowledge.loop import LoopPhase, LoopStatus, ResearchLoop
        from umrs.knowledge.loop_store import LoopStore

        monkeypatch.setattr(loop_api, "_loop_store", LoopStore.memory())
        loop_api.clear_loop_store()
        loop_api._loop_store.save(
            ResearchLoop(
                loop_id="loop-always",
                project_id="proj-a",
                research_goal="g",
                status=LoopStatus.RUNNING,
                phase=LoopPhase.EXPERIMENT_EXECUTION,
                metadata={"mode": "ask", "owner_user_id": "alice"},
            )
        )
        tool_approvals.request_approval(
            "loop-always", 1, ACTION, approval_id="a-1", user_id="alice"
        )
        resp = _app("alice").post(
            "/umrs/companion/approvals/a-1/decision", json={"decision": "always"}
        )
        assert resp.status_code == 200
        assert loop_api._loop_store.get("loop-always").metadata["mode"] == "auto"
        loop_api.clear_loop_store()
