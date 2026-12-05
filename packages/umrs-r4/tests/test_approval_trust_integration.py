"""An always decision flips the loop and mints R4 session trust."""

from __future__ import annotations

import pytest
from test_approval_inbox import ACTION, _app, tool_approvals

from umrs_r4.trust.store import TrustAllowlistStore


@pytest.fixture(autouse=True)
def _clean_inbox():
    tool_approvals.configure(None)
    yield
    tool_approvals.configure(None)


def test_always_flips_loop_to_auto_and_mints_session_trust():
    from umrs.api import loop as loop_api
    from umrs.knowledge.loop import LoopPhase, LoopStatus, ResearchLoop

    from umrs_r4.trust.access import set_trust_store

    store = TrustAllowlistStore()
    set_trust_store(store)
    try:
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
        row = store.check("alice", "wf-x", scope="session:loop-always")
        assert row is not None
        assert row.created_by == "alice"
        loop_api.clear_loop_store()
    finally:
        set_trust_store(None)
