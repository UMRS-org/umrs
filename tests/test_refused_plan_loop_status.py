"""A policy-refused plan loop is a failure to readers, not a result."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import loop as loop_api
from umrs.hosts.placement import PlacementRefused, PlacementRequest, place
from umrs.hosts.registry import HostRecord
from umrs.jobs.research_loop_backend import _result_for
from umrs.knowledge import loop_hosting
from umrs.knowledge.loop import LoopPhase, LoopStatus, ResearchLoop


@pytest.fixture
def client():
    loop_api._configure_hosting()  # other suites leave it cleared or replaced
    loop_api.clear_loop_store()
    app = FastAPI()
    app.include_router(loop_api.router)
    yield TestClient(app)
    loop_api.clear_loop_store()


def _sensitive_project_refusal() -> str:
    """Build the reason exactly as placement and the plan writer produce it."""
    with pytest.raises(PlacementRefused) as caught:
        place(
            [HostRecord(host_id="squid-only", isolation={"egress": "squid-only"})],
            PlacementRequest(sensitive=True),
            {},
        )
    reason = f"plan_refused: {type(caught.value).__name__}: {caught.value}"
    assert "isolation" in reason
    return reason


def _finished_loop(loop_id: str, reason: str) -> ResearchLoop:
    """The terminal record written by umrs_r4.knowledge.plan_iteration._finish."""
    now = datetime.now(timezone.utc).isoformat()
    return ResearchLoop(
        loop_id=loop_id,
        project_id="sensitive-project",
        research_goal="run a team plan",
        status=LoopStatus.STOPPED,
        phase=LoopPhase.COMPLETED,
        created_at=now,
        started_at=now,
        completed_at=now,
        updated_at=now,
        metadata={"state_reason": reason},
    )


def test_an_egress_refused_plan_loop_reads_failed_with_its_reason(client):
    reason = _sensitive_project_refusal()
    loop_api._loop_store.save(_finished_loop("refused-plan", reason))

    response = client.get("/umrs/loops/refused-plan")

    assert response.status_code == 200
    record = response.json()
    assert (record["status"], record["phase"]) == ("error", "failed")
    assert record["metadata"]["state_reason"] == reason

    listed = client.get("/umrs/loops").json()["loops"]
    assert [(row["status"], row["phase"]) for row in listed] == [("error", "failed")]


def test_an_egress_refused_plan_loop_fails_its_hosting_check(client):
    reason = _sensitive_project_refusal()
    loop = _finished_loop("refused-hosted-plan", reason)
    loop_api._loop_store.save(loop)

    snapshot = loop_hosting.snapshot(loop.loop_id)
    assert snapshot is not None
    assert (snapshot["status"], snapshot["phase"]) == ("error", "failed")
    assert snapshot["error"] == reason
    assert snapshot["state_reason"] == reason

    result = _result_for(snapshot)
    assert result.status == "failed"
    assert result.exit_reason == reason

    http_snapshot = client.get(f"/umrs/loops/{loop.loop_id}/snapshot").json()
    assert (http_snapshot["status"], http_snapshot["phase"]) == ("error", "failed")
    assert http_snapshot["error"] == reason


def test_a_normally_finished_plan_loop_still_reads_completed(client):
    loop_api._loop_store.save(_finished_loop("finished-plan", "max_iterations"))

    record = client.get("/umrs/loops/finished-plan").json()

    assert (record["status"], record["phase"]) == ("stopped", "completed")
    assert record["metadata"]["state_reason"] == "max_iterations"
