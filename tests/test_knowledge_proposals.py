"""D-44 pins: proposal acceptance rate as the loop-proposal quality signal."""

from __future__ import annotations

import json

import pytest
from fake_pg_pool import FakePool
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.knowledge_proposals import router as proposals_router
from umrs.knowledge.graph_registry import ProposalStore

_IDENTITY = {"caller_user_id": "alice", "caller_project_id": "proj-a"}


def _graph_row(**overrides):
    row = {
        "graph_id": "g-abc",
        "name": "experiment-history",
        "description": "History",
        "owner_id": "alice",
        "project_id": "proj-a",
        "kind": "research",
        "status": "active",
        "ontology_id": None,
        "ontology_version": None,
        "provenance": {},
        "access": [],
        "created_at": None,
        "updated_at": None,
    }
    row.update(overrides)
    return row


def _proposal_row(**overrides):
    row = {
        "proposal_id": "gp-1",
        "target_graph_id": "g-abc",
        "reason": "gap",
        "missing_information": [],
        "source_artifacts": [],
        "proposed_operations": [],
        "created_by": "agent",
        "session_id": "s-1",
        "status": "pending",
        "decided_by": "",
        "decided_at": None,
        "execution": None,
        "created_at": None,
        "updated_at": None,
    }
    row.update(overrides)
    return row


def _client(script):
    app = FastAPI()
    app.include_router(proposals_router)
    pool = FakePool(script)
    app.state.umrs_db_pool = pool
    return TestClient(app), pool


def _review_operations():
    return [
        {
            "operation": "add_edge",
            "parameters": {"to": "n2", "from": "n1", "label": "supports"},
        }
    ]


def _oversized_proposals():
    return [
        _proposal_row(
            proposal_id=f"gp-{index}",
            reason="x" * 4000,
            proposed_operations=[{"operation": "add_node", "text": "y" * 4000}],
        )
        for index in range(2, 8)
    ]


def _assert_bounded_review_page(body, operations):
    assert body["proposals"][0] == {
        "proposal_id": "gp-1",
        "author": "agent:alice",
        "diff": json.dumps(operations, sort_keys=True, separators=(",", ":")),
        "reason": "Add the supporting relation",
        "status": "pending",
    }
    assert {
        key: body[key]
        for key in (
            "total",
            "total_capped",
            "shown",
            "omitted",
            "more",
            "truncated",
            "page_limit",
            "cap_bytes",
        )
    } == {
        "total": 6,
        "total_capped": True,
        "shown": len(body["proposals"]),
        "omitted": 6 - len(body["proposals"]),
        "more": True,
        "truncated": True,
        "page_limit": 5,
        "cap_bytes": 1500,
    }
    assert len(body["proposals"]) <= 5


def test_agent_proposal_list_is_bounded_and_reviewable():
    operations = _review_operations()
    first = _proposal_row(
        proposed_operations=operations,
        reason="Add the supporting relation",
        created_by="agent:alice",
    )
    client, pool = _client([_graph_row(), [first, *_oversized_proposals()]])

    response = client.get(
        "/umrs/knowledge/graphs/g-abc/proposals",
        params={**_IDENTITY, "agent": "true", "limit": 100},
    )

    assert response.status_code == 200, response.text
    _assert_bounded_review_page(response.json(), operations)
    assert len(response.content) <= 1500
    assert pool.record[-1][1][-1] == 6


def test_agent_proposal_list_hides_an_unreadable_graph():
    client, pool = _client([_graph_row(project_id="proj-b")])

    response = client.get(
        "/umrs/knowledge/graphs/g-abc/proposals",
        params={**_IDENTITY, "agent": "true"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Graph g-abc not found"}
    assert response.headers["x-platform-error-code"] == "proposals.not_found"
    assert "proposals" not in response.json()
    assert not any("knowledge_graph_proposals" in sql for sql, _ in pool.record)


class TestAcceptanceStats:
    def test_accepted_counts_approved_and_executed(self):
        # aggregate row, as the RealDictCursor returns it (a tuple fake hid the
        # live 500, TC-03): accepted=2 (approved+executed), declined=1, pending=1
        pool = FakePool(script=[{"accepted": 2, "declined": 1, "pending": 1}])
        stats = ProposalStore(pool).acceptance_stats()
        assert stats["accepted"] == 2
        assert stats["declined"] == 1
        assert stats["pending"] == 1
        assert stats["decided"] == 3
        assert stats["acceptance_rate"] == pytest.approx(2 / 3)

    def test_no_decisions_reports_null_rate_never_fake_hundred(self):
        pool = FakePool(script=[{"accepted": 0, "declined": 0, "pending": 4}])
        stats = ProposalStore(pool).acceptance_stats()
        assert stats["decided"] == 0
        assert stats["acceptance_rate"] is None

    def test_empty_past_reports_null_rate(self):
        pool = FakePool(script=[None])
        stats = ProposalStore(pool).acceptance_stats()
        assert stats["acceptance_rate"] is None
        assert stats["decided"] == 0

    def test_graph_filter_travels_in_both_params(self):
        pool = FakePool(script=[{"accepted": 1, "declined": 0, "pending": 0}])
        ProposalStore(pool).acceptance_stats(target_graph_id="kg-A")
        _, params = pool.record[0]
        assert params == ("kg-A", "kg-A")
        assert pool.record[0][0].count("target_graph_id") >= 1
