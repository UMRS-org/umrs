"""Unit tests for the knowledge graph registry + proposal stores (0069)."""

from __future__ import annotations

import pytest

# splice removed (ADR-053): pytest auto-inserts tests/ for sibling helpers; umrs editable
from fake_pg_pool import FakePool
from umrs.knowledge.graph_registry import (
    GraphRegistryStore,
    ProposalStore,
    default_graph_id,
)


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
        "created_at": None,
        "updated_at": None,
    }
    row.update(overrides)
    return row


def _assert_requested_graph_rows(content, nodes, edges):
    """Only the requested rows, not look-ahead rows, reach the response."""
    assert [node["id"] for node in content["nodes"]] == [
        node["node_id"] for node in nodes[:2]
    ]
    assert [(edge["from"], edge["to"]) for edge in content["edges"]] == [
        (edge["source_id"], edge["target_id"]) for edge in edges[:2]
    ]


def _proposal_row(**overrides):
    row = {
        "proposal_id": "gp-1",
        "target_graph_id": "g-abc",
        "reason": "missing experiment data",
        "missing_information": ["No info about experiment X"],
        "source_artifacts": ["exp.json"],
        "proposed_operations": ["ingest"],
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


def test_list_graphs_orders_ties_by_graph_id():
    created_at = "2026-01-01T00:00:00Z"
    rows = [
        _graph_row(graph_id="g-a", created_at=created_at),
        _graph_row(graph_id="g-b", created_at=created_at),
    ]
    pool = FakePool(script=[rows])

    graphs = GraphRegistryStore(pool).list_graphs(limit=2)

    sql, params = pool.record[0]
    assert "ORDER BY created_at, graph_id LIMIT %s" in sql
    assert params == (2,)
    assert [graph.graph_id for graph in graphs] == ["g-a", "g-b"]


class TestDefaultGraphId:
    def test_deterministic_and_project_scoped(self):
        assert default_graph_id("proj-a") == default_graph_id("proj-a")
        assert default_graph_id("proj-a") != default_graph_id("proj-b")
        assert default_graph_id("proj-a").startswith("g-")


class TestRegistryStore:
    def test_ensure_default_graph_inserts_idempotent_row(self):
        pool = FakePool(
            script=[
                None,
                _graph_row(graph_id=default_graph_id("proj-a"), name="proj-a", kind="project"),
            ]
        )
        store = GraphRegistryStore(pool)
        graph = store.ensure_default_graph("proj-a")
        sql, params = pool.record[0]
        assert "ON CONFLICT (graph_id) DO NOTHING" in sql
        assert params[0] == default_graph_id("proj-a")
        assert params[4] == "proj-a"
        assert graph.graph_id == default_graph_id("proj-a")

    def test_create_graph_uses_uuid_and_kind(self):
        pool = FakePool(script=[None, _graph_row()])
        graph = GraphRegistryStore(pool).create_graph(
            "experiment-history",
            description="History",
            owner_id="alice",
            project_id="proj-a",
            kind="research",
        )
        sql, params = pool.record[0]
        assert "INSERT INTO knowledge_graphs" in sql
        assert params[1] == "experiment-history"
        assert params[5] == "research"
        assert graph.name == "experiment-history"

    def test_resolve_graph_name_fallback(self):
        pool = FakePool(script=[None, _graph_row()])
        store = GraphRegistryStore(pool)
        graph = store.resolve_graph("Experiment-History")
        assert graph is not None
        by_name_sql, params = pool.record[1]
        assert "lower(name) = lower(%s)" in by_name_sql
        assert params == ("Experiment-History",)

    def test_list_graphs_filters_project_and_status(self):
        pool = FakePool(script=[[_graph_row()]])
        graphs = GraphRegistryStore(pool).list_graphs(project_id="proj-a", status="active")
        sql, params = pool.record[0]
        assert "project_id = %s" in sql and "status = %s" in sql
        assert params == ("proj-a", "active", 200)
        assert len(graphs) == 1

    def test_graph_content_includes_review_fields(self):
        pool = FakePool(
            script=[
                _graph_row(),
                [
                    {
                        "node_id": "n-proposed",
                        "label": "Candidate",
                        "node_type": "concept",
                        "project_id": "proj-a",
                        "graph_id": "g-abc",
                        "created_at": None,
                        "status": "proposed",
                        "confidence": 0.25,
                    },
                    {
                        "node_id": "n-established",
                        "label": "Fact",
                        "node_type": "concept",
                        "project_id": "proj-a",
                        "graph_id": "g-abc",
                        "created_at": None,
                        "status": "established",
                        "confidence": 0.95,
                    },
                    {
                        "node_id": "n-unreviewed",
                        "label": "Legacy",
                        "node_type": "concept",
                        "project_id": "proj-a",
                        "graph_id": "g-abc",
                        "created_at": None,
                        "status": None,
                        "confidence": None,
                    },
                ],
                [
                    {
                        "source_id": "n-proposed",
                        "target_id": "n-established",
                        "relation_type": "supports",
                        "graph_id": "g-abc",
                        "created_at": None,
                        "status": "proposed",
                        "confidence": 0.4,
                    },
                    {
                        "source_id": "n-established",
                        "target_id": "n-proposed",
                        "relation_type": "related",
                        "graph_id": "g-abc",
                        "created_at": None,
                        "status": "established",
                        "confidence": 0.9,
                    },
                    {
                        "source_id": "n-unreviewed",
                        "target_id": "n-established",
                        "relation_type": "related",
                        "graph_id": "g-abc",
                        "created_at": None,
                        "status": None,
                        "confidence": None,
                    },
                ],
            ]
        )

        content = GraphRegistryStore(pool).graph_content("g-abc")

        for sql, _params in pool.record[1:]:
            assert "status" in sql
            assert "confidence" in sql
        assert content == {
            "graph_id": "g-abc",
            "name": "experiment-history",
            "kind": "research",
            "project_id": "proj-a",
            "owner_id": "alice",
            "nodes": [
                {
                    "id": "n-proposed",
                    "node_id": "n-proposed",
                    "name": "Candidate",
                    "label": "Candidate",
                    "type": "concept",
                    "project_id": "proj-a",
                    "graph_id": "g-abc",
                    "created_at": None,
                    "status": "proposed",
                    "confidence": 0.25,
                },
                {
                    "id": "n-established",
                    "node_id": "n-established",
                    "name": "Fact",
                    "label": "Fact",
                    "type": "concept",
                    "project_id": "proj-a",
                    "graph_id": "g-abc",
                    "created_at": None,
                    "status": "established",
                    "confidence": 0.95,
                },
                {
                    "id": "n-unreviewed",
                    "node_id": "n-unreviewed",
                    "name": "Legacy",
                    "label": "Legacy",
                    "type": "concept",
                    "project_id": "proj-a",
                    "graph_id": "g-abc",
                    "created_at": None,
                    "status": None,
                    "confidence": None,
                },
            ],
            "edges": [
                {
                    "from": "n-proposed",
                    "to": "n-established",
                    "label": "supports",
                    "type": "supports",
                    "graph_id": "g-abc",
                    "created_at": None,
                    "status": "proposed",
                    "confidence": 0.4,
                },
                {
                    "from": "n-established",
                    "to": "n-proposed",
                    "label": "related",
                    "type": "related",
                    "graph_id": "g-abc",
                    "created_at": None,
                    "status": "established",
                    "confidence": 0.9,
                },
                {
                    "from": "n-unreviewed",
                    "to": "n-established",
                    "label": "related",
                    "type": "related",
                    "graph_id": "g-abc",
                    "created_at": None,
                    "status": None,
                    "confidence": None,
                },
            ],
            "truncated": False,
        }

    def test_graph_content_uses_read_only_bounded_transaction(self):
        node = {
            "node_id": "n-1",
            "label": "Node",
            "node_type": "concept",
            "project_id": "proj-a",
            "graph_id": "g-abc",
            "created_at": None,
            "status": "established",
            "confidence": 0.9,
        }
        edge = {
            "source_id": "n-1",
            "target_id": "n-2",
            "relation_type": "supports",
            "graph_id": "g-abc",
            "created_at": None,
            "status": "proposed",
            "confidence": 0.4,
        }
        lookahead_node = {**node, "node_id": "n-2"}
        lookahead_edge = {**edge, "source_id": "n-2", "target_id": "n-3"}
        pool = FakePool(
            script=[_graph_row(), [node, lookahead_node], [edge, lookahead_edge]]
        )
        released = []
        pool.putconn = released.append

        content = GraphRegistryStore(pool).graph_content(
            "g-abc", node_limit=1, edge_limit=1
        )

        assert len(pool.record) == 3
        metadata_sql, metadata_params = pool.record[0]
        assert metadata_sql.startswith(
            "SET TRANSACTION READ ONLY; SET LOCAL statement_timeout = 1500; SELECT"
        )
        node_sql, node_params = pool.record[1]
        edge_sql, edge_params = pool.record[2]
        assert (
            metadata_params,
            "FROM knowledge_nodes" in node_sql,
            "FROM knowledge_edges" in edge_sql,
        ) == (("g-abc",), True, True)
        assert (
            "LIMIT %s" in node_sql,
            node_params[-1],
            "LIMIT %s" in edge_sql,
            edge_params[-1],
        ) == (True, 2, True, 2)
        assert content == {
            "graph_id": "g-abc",
            "name": "experiment-history",
            "kind": "research",
            "project_id": "proj-a",
            "owner_id": "alice",
            "nodes": [
                {
                    "id": "n-1",
                    "node_id": "n-1",
                    "name": "Node",
                    "label": "Node",
                    "type": "concept",
                    "project_id": "proj-a",
                    "graph_id": "g-abc",
                    "created_at": None,
                    "status": "established",
                    "confidence": 0.9,
                }
            ],
            "edges": [
                {
                    "from": "n-1",
                    "to": "n-2",
                    "label": "supports",
                    "type": "supports",
                    "graph_id": "g-abc",
                    "created_at": None,
                    "status": "proposed",
                    "confidence": 0.4,
                }
            ],
            "truncated": True,
        }
        assert released == [pool.conn]

        error_pool = FakePool(script=[_graph_row(), [{}]])
        error_released = []
        error_pool.putconn = error_released.append
        with pytest.raises(KeyError):
            GraphRegistryStore(error_pool).graph_content("g-abc")
        assert error_released == [error_pool.conn]

    @pytest.mark.parametrize(
        ("node_count", "edge_count", "expected_truncated"),
        [(2, 2, False), (3, 1, True), (1, 3, True)],
        ids=["exact-limit", "extra-node", "extra-edge"],
    )
    def test_graph_content_exact_limit_truncation(
        self, node_count, edge_count, expected_truncated
    ):
        nodes = [
            {
                "node_id": f"n-{index}",
                "label": f"Node {index}",
                "node_type": "concept",
                "project_id": "proj-a",
                "graph_id": "g-abc",
                "created_at": None,
            }
            for index in range(1, node_count + 1)
        ]
        edges = [
            {
                "source_id": f"n-{index}",
                "target_id": f"n-{index + 1}",
                "relation_type": "supports",
                "graph_id": "g-abc",
                "created_at": None,
            }
            for index in range(1, edge_count + 1)
        ]
        pool = FakePool(script=[_graph_row(), nodes, edges])

        content = GraphRegistryStore(pool).graph_content(
            "g-abc", node_limit=2, edge_limit=2
        )

        _assert_requested_graph_rows(content, nodes, edges)
        assert content["truncated"] is expected_truncated
        assert pool.record[1][1][-1] == 3
        assert pool.record[2][1][-1] == 3

    def test_search_graphs_matches_name_description_id(self):
        pool = FakePool(script=[[_graph_row()]])
        graphs = GraphRegistryStore(pool).search_graphs("experiment")
        sql, params = pool.record[0]
        assert "name ILIKE %s OR description ILIKE %s OR graph_id ILIKE %s" in sql
        assert params == ("%experiment%", "%experiment%", "%experiment%", 50)
        assert len(graphs) == 1

    def test_set_status_rejects_unknown_status(self):
        with pytest.raises(ValueError, match="invalid graph status"):
            GraphRegistryStore(FakePool()).set_status("g-abc", "deleted")

    def test_update_graph_patches_only_given_fields(self):
        pool = FakePool(script=[None, _graph_row(description="new")])
        graph = GraphRegistryStore(pool).update_graph("g-abc", description="new")
        sql, params = pool.record[0]
        assert "description = %s" in sql
        assert "kind = %s" not in sql
        assert params == ("new", "g-abc")
        assert graph is not None and graph.description == "new"


class TestProposalStore:
    def test_create_proposal_pending(self):
        pool = FakePool(script=[None, _proposal_row()])
        proposal = ProposalStore(pool).create_proposal(
            "g-abc",
            reason="missing data",
            missing_information=["gap"],
            source_artifacts=["a.json"],
            created_by="agent",
            session_id="s-1",
        )
        sql, params = pool.record[0]
        assert "INSERT INTO knowledge_graph_proposals" in sql
        assert params[1] == "g-abc"
        assert proposal.status == "pending"

    def test_decide_moves_pending_to_approved(self):
        pool = FakePool(script=[None, _proposal_row(status="approved", decided_by="bob")])
        proposal = ProposalStore(pool).decide("gp-1", approved=True, decided_by="bob")
        sql, params = pool.record[0]
        assert "WHERE proposal_id = %s AND status = 'pending'" in sql
        assert params == ("approved", "bob", "gp-1")
        assert proposal is not None and proposal.status == "approved"

    def test_mark_executed_only_from_approved(self):
        pool = FakePool(script=[None, _proposal_row(status="executed")])
        proposal = ProposalStore(pool).mark_executed(
            "gp-1", {"operation": "knowledge_ingest", "job_id": "j-1"}
        )
        sql, params = pool.record[0]
        assert "status = 'executed'" in sql
        assert "AND status = 'approved'" in sql
        assert proposal is not None and proposal.status == "executed"

    def test_list_proposals_filters_target_and_status(self):
        pool = FakePool(script=[[_proposal_row()]])
        proposals = ProposalStore(pool).list_proposals(target_graph_id="g-abc", status="pending")
        sql, params = pool.record[0]
        assert "target_graph_id = %s" in sql and "status = %s" in sql
        assert params == ("g-abc", "pending", 100)
        assert len(proposals) == 1
