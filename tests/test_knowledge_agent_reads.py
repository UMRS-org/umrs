"""HTTP coverage for bounded agent-oriented knowledge graph reads."""

from __future__ import annotations

import sqlite3
from typing import Any

from fake_pg_pool import FakePool
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_knowledge_graph_neighbors_store import (
    _PROJECT,
    _edge,
    _FakeAsyncConn,
    _FakeAsyncPool,
    _node,
)
from umrs.api.knowledge_agent_reads import router as agent_reads_router
from umrs.knowledge.graph_registry import default_graph_id
from umrs.knowledge.store import _GRAPH_NEIGHBORS_MAX_LIMIT

_GRAPH = default_graph_id(_PROJECT)


def _graph_row(**overrides: Any) -> dict[str, Any]:
    row = {
        "graph_id": _GRAPH,
        "name": "neighbor-graph",
        "description": "Bounded neighbor reads",
        "owner_id": "alice",
        "project_id": _PROJECT,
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


def _knowledge_pool(
    nodes: list[dict[str, Any]] | None = None,
    edges: list[dict[str, Any]] | None = None,
) -> _FakeAsyncPool:
    if nodes is None:
        nodes = [
            _node("n-center"),
            _node("n-a"),
            _node("n-b", graph_id=""),
            _node("n-c"),
            _node("n-d"),
        ]
    if edges is None:
        edges = [
            _edge("e-01", "n-center", "n-a"),
            _edge("e-02", "n-b", "n-center", graph_id=""),
            _edge("e-03", "n-center", "n-c", relation_type="depends"),
            _edge("e-04", "n-center", "n-center"),
            _edge("e-05", "n-d", "n-center"),
            _edge("e-x1", "n-a", "n-c"),
        ]
    pool = _FakeAsyncPool(nodes, edges)
    # TestClient executes the async route on its portal thread.
    pool._db = sqlite3.connect(":memory:", check_same_thread=False)
    pool._db.row_factory = sqlite3.Row
    pool._db.executescript(
        """
        CREATE TABLE knowledge_nodes (
            node_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, label TEXT NOT NULL,
            node_type TEXT NOT NULL, content TEXT NOT NULL, content_hash TEXT NOT NULL,
            source_ir TEXT, created_at TEXT, updated_at TEXT, graph_id TEXT NOT NULL,
            status TEXT NOT NULL, confidence REAL NOT NULL
        );
        CREATE TABLE knowledge_edges (
            edge_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, source_id TEXT NOT NULL,
            target_id TEXT NOT NULL, relation_type TEXT NOT NULL, content TEXT NOT NULL,
            created_at TEXT, graph_id TEXT NOT NULL, status TEXT NOT NULL,
            confidence REAL NOT NULL
        );
        """
    )
    pool._insert_rows("knowledge_nodes", nodes)
    pool._insert_rows("knowledge_edges", edges)
    pool.conn = _FakeAsyncConn(pool._db)
    return pool


def _client(
    script: list[Any], monkeypatch: Any, knowledge_pool: _FakeAsyncPool | None = None
) -> TestClient:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    app = FastAPI()
    app.include_router(agent_reads_router)
    app.state.umrs_db_pool = FakePool(script)
    knowledge_pool = knowledge_pool or _knowledge_pool()

    async def fake_knowledge_pool(_request: Any) -> Any:
        return knowledge_pool

    monkeypatch.setattr(
        "umrs.api.knowledge_agent_reads._knowledge_pool", fake_knowledge_pool
    )
    return TestClient(app)


def _get(client: TestClient, graph: str = _GRAPH, **params: Any) -> Any:
    return client.get(
        f"/umrs/knowledge/graphs/{graph}/neighbors",
        params={"node_id": "n-center", **params},
        headers={"X-Project-ID": _PROJECT},
    )


def _edge_ids(response: Any) -> list[str]:
    assert response.status_code == 200, response.text
    return [row["edge"]["edge_id"] for row in response.json()["neighbors"]]


def _assert_pagination(client: TestClient) -> tuple[Any, Any]:
    first = _get(client, limit=2)
    second = _get(client, limit=2, offset=2)
    third = _get(client, limit=2, offset=4)
    assert (_edge_ids(first), _edge_ids(second), _edge_ids(third)) == (
        ["e-01", "e-02"],
        ["e-03", "e-04"],
        ["e-05"],
    )
    assert _edge_ids(_get(client, limit=2, offset=2)) == ["e-03", "e-04"]
    assert _edge_ids(_get(client, limit=2, offset=6)) == []
    return first, second


def _assert_one_hop_rows(first: Any, second: Any) -> None:
    # The legacy empty-graph pair is visible, and a self-loop is one row.
    legacy = first.json()["neighbors"][1]
    assert legacy["neighbor"]["node_id"] == "n-b"
    assert legacy["neighbor"]["graph_id"] == ""
    assert legacy["neighbor"]["content"] == {"node": "n-b"}
    loop = second.json()["neighbors"][1]
    assert loop["edge"]["source_id"] == loop["edge"]["target_id"] == "n-center"
    assert loop["neighbor"]["node_id"] == "n-center"


def _assert_filters_and_bounds(client: TestClient) -> None:
    assert _edge_ids(_get(client, rel="depends", limit=10)) == ["e-03"]
    assert _edge_ids(_get(client, direction="outgoing", limit=10)) == [
        "e-01",
        "e-03",
        "e-04",
    ]
    assert _edge_ids(_get(client, direction="incoming", limit=10)) == [
        "e-02",
        "e-04",
        "e-05",
    ]
    assert _get(client, limit=_GRAPH_NEIGHBORS_MAX_LIMIT + 1).status_code == 422
    assert _get(client, direction="sideways").status_code == 422


def _assert_name_resolution(client: TestClient) -> None:
    # Name resolution uses the same registry path as graph content.
    by_name = _get(client, graph="neighbor-graph", rel="depends")
    assert _edge_ids(by_name) == ["e-03"]
    assert by_name.json()["graph_id"] == _GRAPH


def _assert_access_denial(monkeypatch: Any) -> None:
    # Unknown and foreign-project graphs are indistinguishable and fail closed.
    missing_client = _client([None, None], monkeypatch)
    missing = _get(missing_client, graph="missing")
    assert missing.status_code == 404
    assert missing.headers["x-platform-error-code"] == "knowledgegraphs.not_found"
    denied_client = _client(
        [_graph_row(project_id="p-other", kind="research"), None], monkeypatch
    )
    denied = _get(denied_client)
    assert denied.status_code == 404
    assert denied.headers["x-platform-error-code"] == "knowledgegraphs.not_found"


def _assert_strict_unknown_graph(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    client = _client([None, None], monkeypatch)
    response = client.get(
        "/umrs/knowledge/graphs/missing/neighbors", params={"node_id": "n-center"}
    )
    assert response.status_code == 404
    assert response.headers["x-platform-error-code"] == "knowledgegraphs.not_found"


def test_neighbors_identifies_caller_before_graph_lookup(monkeypatch: Any) -> None:
    header_sets = (
        {},
        {"X-Project-ID": _PROJECT},
        {
            "X-User-ID": "alice",
            "X-Verified-Project-ID": _PROJECT,
            "X-Verified-Is-Admin": "false",
            "X-Verified-HMAC": "0" * 64,
        },
    )
    for headers in header_sets:
        client = _client([_graph_row(), None], monkeypatch)
        monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
        bodies = []
        for graph_id in (_GRAPH, "missing"):
            response = client.get(
                f"/umrs/knowledge/graphs/{graph_id}/neighbors",
                params={"node_id": "n-center"},
                headers=headers,
            )
            assert response.status_code == 401
            assert response.headers["x-platform-error-code"] == "scopeidentity.unauthorized"
            assert client.app.state.umrs_db_pool.record == []
            bodies.append(response.json())
        assert bodies[0] == bodies[1]


def test_neighbors_hides_unknown_and_unreadable_graphs_identically(
    monkeypatch: Any,
) -> None:
    missing = _client([None], monkeypatch)
    foreign = _client([_graph_row(project_id="p-other", kind="research")], monkeypatch)
    responses = [_get(client, graph=_GRAPH) for client in (missing, foreign)]
    for response in responses:
        assert response.status_code == 404
        assert response.headers["x-platform-error-code"] == "knowledgegraphs.not_found"
    assert responses[0].json() == responses[1].json()


def _assert_maximum_limit_pages(monkeypatch: Any) -> None:
    nodes = [_node("n-center")]
    edges = []
    for index in range(2 * _GRAPH_NEIGHBORS_MAX_LIMIT):
        neighbor_id = f"n-{index:03d}"
        nodes.append(_node(neighbor_id))
        edges.append(_edge(f"e-{index:03d}", "n-center", neighbor_id))
    pool = _knowledge_pool(nodes, edges)
    client = _client([_graph_row()] * 2, monkeypatch, knowledge_pool=pool)

    first = _get(client, limit=_GRAPH_NEIGHBORS_MAX_LIMIT)
    second = _get(
        client, limit=_GRAPH_NEIGHBORS_MAX_LIMIT, offset=_GRAPH_NEIGHBORS_MAX_LIMIT
    )
    assert first.status_code == second.status_code == 200
    rows = first.json()["neighbors"] + second.json()["neighbors"]
    assert [row["edge"]["edge_id"] for row in rows] == [
        f"e-{index:03d}" for index in range(2 * _GRAPH_NEIGHBORS_MAX_LIMIT)
    ]
    assert [row["neighbor"]["node_id"] for row in rows] == [
        f"n-{index:03d}" for index in range(2 * _GRAPH_NEIGHBORS_MAX_LIMIT)
    ]


def test_graph_neighbors_route_filters_and_bounds_one_hop(monkeypatch: Any) -> None:
    client = _client([_graph_row()] * 20, monkeypatch)
    first, second = _assert_pagination(client)
    _assert_one_hop_rows(first, second)
    _assert_filters_and_bounds(client)
    _assert_name_resolution(client)
    _assert_maximum_limit_pages(monkeypatch)
    _assert_access_denial(monkeypatch)
    _assert_strict_unknown_graph(monkeypatch)


def test_neighbors_filters_node_type_before_pagination(monkeypatch: Any) -> None:
    pool = _knowledge_pool(
        nodes=[
            _node("n-center"),
            _node("n-a"),
            _node("n-b", graph_id="", node_type="entity"),
            _node("n-c"),
            _node("n-d", node_type="entity"),
        ]
    )
    client = _client([_graph_row()] * 3, monkeypatch, knowledge_pool=pool)

    first = _get(client, node_type="concept", limit=1)
    second = _get(client, node_type="concept", limit=1, offset=1)
    assert _edge_ids(first) == ["e-01"]
    assert _edge_ids(second) == ["e-03"]
    assert first.json()["neighbors"][0]["neighbor"]["node_type"] == "concept"
    assert second.json()["neighbors"][0]["neighbor"]["node_type"] == "concept"

    # The unfiltered route keeps its existing page and legacy-node behavior.
    assert _edge_ids(_get(client, limit=2)) == ["e-01", "e-02"]
