"""HTTP coverage for bounded agent-oriented knowledge graph reads."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import asynccontextmanager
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
from umrs.knowledge.agent_find import FIND_CAP_BYTES
from umrs.knowledge.agent_lineage import _fit_root
from umrs.knowledge.agent_text import json_size
from umrs.knowledge.graph_registry import default_graph_id
from umrs.knowledge.store import _GRAPH_NEIGHBORS_MAX_LIMIT
from umrs.knowledge.term_registry import bundled_snapshot
from umrs.knowledge.term_types import TypingContext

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


class _BoundedAsyncConn(_FakeAsyncConn):
    async def execute(self, sql: str, *params: Any) -> str:
        self.queries.append((sql, params))
        return "SELECT 1"

    @asynccontextmanager
    async def transaction(self, *, readonly: bool = False) -> Any:
        del readonly
        yield self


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
            status TEXT NOT NULL, confidence REAL NOT NULL, scope_path TEXT,
            discard_event TEXT
        );
        CREATE TABLE knowledge_edges (
            edge_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, source_id TEXT NOT NULL,
            target_id TEXT NOT NULL, relation_type TEXT NOT NULL, content TEXT NOT NULL,
            created_at TEXT, graph_id TEXT NOT NULL, status TEXT NOT NULL,
            confidence REAL NOT NULL, scope_path TEXT,
            discard_event TEXT
        );
        """
    )
    pool._insert_rows("knowledge_nodes", nodes)
    pool._insert_rows("knowledge_edges", edges)
    pool.conn = _BoundedAsyncConn(pool._db)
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


def _assert_neighbor_page(
    response: Any, edge_ids: list[str], metadata: dict[str, Any]
) -> None:
    assert _edge_ids(response) == edge_ids
    assert {key: response.json()[key] for key in metadata} == metadata


_SQL_PARAMETER = re.compile(
    r"((?:[A-Za-z_][\w.]*|COALESCE\([^)]*\)))\s*=\s*ANY\(\$(\d+)::text\[\]\)"
    r"|\$(\d+)(?:::[\w\[\]]+)?"
)


def _lineage_sql(sql: str, params: tuple[Any, ...]) -> tuple[str, list[Any]]:
    """Translate the two PostgreSQL array predicates used by lineage reads."""
    ordered: list[Any] = []

    def parameter(match: re.Match[str]) -> str:
        if match.group(2) is not None:
            values = params[int(match.group(2)) - 1]
            ordered.extend(values)
            return f"{match.group(1)} IN ({', '.join('?' for _ in values)})"
        value = params[int(match.group(3)) - 1]
        # An array outside ANY() is only asked whether it is NULL.
        ordered.append(len(value) if isinstance(value, list) else value)
        return "?"

    return _SQL_PARAMETER.sub(parameter, sql), ordered


class _LineageAsyncConn(_FakeAsyncConn):
    async def fetch(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        self.queries.append((sql, params))
        translated, ordered = _lineage_sql(sql, params)
        rows = [dict(row) for row in self._db.execute(translated, ordered)]
        for row in rows:
            for key in ("content", "edge_content"):
                if isinstance(row.get(key), str):
                    row[key] = json.loads(row[key])
        return rows

    async def execute(self, sql: str, *params: Any) -> str:
        self.queries.append((sql, params))
        return "SELECT 1"

    @asynccontextmanager
    async def transaction(self, *, readonly: bool = False) -> Any:
        del readonly
        yield self


class _LineagePool(_FakeAsyncPool):
    """The neighbors SQLite fixture with the typed columns lineage needs."""

    def __init__(self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
        super().__init__(
            [
                {
                    key: value
                    for key, value in row.items()
                    if key not in {"node_class", "invalidated_at"}
                }
                for row in nodes
            ],
            [
                {
                    key: value
                    for key, value in row.items()
                    if key not in {"relation_class", "invalidated_at"}
                }
                for row in edges
            ],
        )
        self._db.execute("ALTER TABLE knowledge_nodes ADD COLUMN node_class TEXT")
        self._db.execute("ALTER TABLE knowledge_nodes ADD COLUMN invalidated_at TEXT")
        self._db.execute("ALTER TABLE knowledge_edges ADD COLUMN relation_class TEXT")
        self._db.execute("ALTER TABLE knowledge_edges ADD COLUMN invalidated_at TEXT")
        self._db.executemany(
            "UPDATE knowledge_nodes SET node_class = ?, invalidated_at = ? WHERE node_id = ?",
            [
                (row.get("node_class", "prov:Entity"), row.get("invalidated_at"), row["node_id"])
                for row in nodes
            ],
        )
        self._db.executemany(
            "UPDATE knowledge_edges SET relation_class = ?, invalidated_at = ? WHERE edge_id = ?",
            [
                (row.get("relation_class"), row.get("invalidated_at"), row["edge_id"])
                for row in edges
            ],
        )
        # TestClient runs the route on its portal thread.
        self._db.commit()
        threadsafe_db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.backup(threadsafe_db)
        self._db.close()
        self._db = threadsafe_db
        self._db.row_factory = sqlite3.Row
        self.conn = _LineageAsyncConn(self._db)


def _lineage_client(
    monkeypatch: Any,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    graphs: int = 4,
) -> TestClient:
    return _client(
        [_graph_row()] * graphs,
        monkeypatch,
        knowledge_pool=_LineagePool(nodes, edges),
    )


def _lineage_get(
    client: TestClient, node_id: str = "n-center", graph: str = _GRAPH, **params: Any
) -> Any:
    return client.get(
        f"/umrs/knowledge/graphs/{graph}/nodes/{node_id}/lineage",
        params=params,
        headers={"X-Project-ID": _PROJECT},
    )


def _prov_edge(
    edge_id: str,
    source_id: str,
    target_id: str,
    relation: str = "prov:wasDerivedFrom",
    **overrides: Any,
) -> dict[str, Any]:
    invalidated_at = overrides.pop("invalidated_at", None)
    row = _edge(
        edge_id,
        source_id,
        target_id,
        relation_type=relation,
        **overrides,
    )
    row["invalidated_at"] = invalidated_at
    return row


def _chain_nodes() -> list[dict[str, Any]]:
    return [
        _node(node_id)
        for node_id in (
            "n-center",
            "n-a1",
            "n-a2",
            "n-a3",
            "n-a4",
            "n-a5",
            "n-d1",
            "n-d2",
        )
    ]


def _chain_edges() -> list[dict[str, Any]]:
    return [
        _prov_edge("e-a1", "n-center", "n-a1"),
        _prov_edge("e-a2", "n-a1", "n-a2", "prov:used"),
        _prov_edge("e-a3", "n-a2", "n-a3", "prov:wasGeneratedBy"),
        _prov_edge("e-a4", "n-a3", "n-a4", "prov:wasAttributedTo"),
        _prov_edge("e-a5", "n-a4", "n-a5"),
        _prov_edge("e-d1", "n-d1", "n-center"),
        _prov_edge("e-d2", "n-d2", "n-d1", "prov:used"),
    ]


def _tree_row(
    node_id: str,
    depth: int,
    direction: str,
    relation: str | None,
    edge_id: str | None,
) -> dict[str, Any]:
    return {
        "node": {
            "id": node_id,
            "label": node_id,
            "class": "prov:Entity",
            "node_type": "concept",
            "tier": "established",
        },
        "depth": depth,
        "direction": direction,
        "rel": relation,
        "edge_id": edge_id,
        "indent": "  " * depth,
    }


def _expected_lineage_tree() -> list[dict[str, Any]]:
    return [
        _tree_row("n-center", 0, "root", None, None),
        _tree_row("n-a1", 1, "ancestor", "prov:wasDerivedFrom", "e-a1"),
        _tree_row("n-a2", 2, "ancestor", "prov:used", "e-a2"),
        _tree_row("n-d1", 1, "descendant", "prov:wasDerivedFrom", "e-d1"),
        _tree_row("n-d2", 2, "descendant", "prov:used", "e-d2"),
    ]


def _assert_lineage_metadata(page: dict[str, Any]) -> None:
    assert {key: page[key] for key in ("graph_id", "node_id", "max_depth", "depth")} == {
        "graph_id": _GRAPH,
        "node_id": "n-center",
        "max_depth": 2,
        "depth": 2,
    }
    assert {key: page[key] for key in ("depth_limit_reached", "truncated", "cap_bytes")} == {
        "depth_limit_reached": True,
        "truncated": False,
        "cap_bytes": 2048,
    }
    assert {key: page[key] for key in ("shown", "omitted")} == {"shown": 4, "omitted": 0}


def _assert_lineage_directions(client: TestClient) -> None:
    ancestors = _lineage_get(client, direction="ancestors").json()["tree"]
    descendants = _lineage_get(client, direction="descendants").json()["tree"]
    assert {row["direction"] for row in ancestors} == {"root", "ancestor"}
    assert {row["direction"] for row in descendants} == {"root", "descendant"}


def _assert_lineage_anonymous_refused(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    app = FastAPI()
    app.include_router(agent_reads_router)
    app.state.umrs_db_pool = FakePool([_graph_row()])
    client = TestClient(app)
    assert _lineage_get(client, headers={}).status_code == 401
    assert app.state.umrs_db_pool.record == []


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


def test_graph_neighbors_route_collapses_neighbors_before_pagination(
    monkeypatch: Any,
) -> None:
    pool = _knowledge_pool(
        edges=[
            _edge("e-00", "n-center", "n-a", relation_type="depends"),
            _edge("e-01", "n-center", "n-a"),
            _edge("e-02", "n-b", "n-center", graph_id=""),
            _edge("e-03", "n-center", "n-c", relation_type="depends"),
            _edge("e-04", "n-center", "n-center"),
            _edge("e-05", "n-d", "n-center"),
            _edge("e-06", "n-center", "n-center", relation_type="depends"),
        ]
    )
    client = _client([_graph_row()] * 8, monkeypatch, knowledge_pool=pool)

    default = _get(client, limit=10)
    explicit_edge = _get(client, collapse="edge", limit=10)
    assert default.status_code == explicit_edge.status_code == 200
    assert default.json() == explicit_edge.json()
    assert _edge_ids(default) == ["e-00", "e-01", "e-02", "e-03", "e-04", "e-05", "e-06"]

    first = _get(client, collapse="neighbor", limit=2)
    second = _get(client, collapse="neighbor", limit=2, offset=2)
    third = _get(client, collapse="neighbor", limit=2, offset=4)
    assert (_edge_ids(first), _edge_ids(second), _edge_ids(third)) == (
        ["e-00", "e-02"],
        ["e-03", "e-04"],
        ["e-05"],
    )
    assert first.json()["neighbors"][0]["edge"]["relation_type"] == "depends"

    malformed = _get(client, collapse="not-a-collapse-mode")
    assert malformed.status_code == 400
    assert malformed.headers["x-platform-error-code"] == "knowledgegraphs.bad_request"


def test_graph_neighbors_route_reports_total_and_next_cursor(
    monkeypatch: Any,
) -> None:
    pool = _knowledge_pool(
        edges=[
            _edge("e-01", "n-center", "n-a"),
            _edge("e-02", "n-b", "n-center", graph_id=""),
            _edge("e-03", "n-center", "n-c", relation_type="depends"),
            _edge("e-04", "n-center", "n-center"),
            _edge("e-05", "n-d", "n-center"),
            _edge("e-06", "n-center", "n-d"),
        ]
    )
    client = _client([_graph_row()] * 3, monkeypatch, knowledge_pool=pool)
    params = {
        "rel": "supports",
        "direction": "outgoing",
        "node_type": "concept",
        "collapse": "neighbor",
        "limit": 2,
    }

    first = _get(client, **params)

    _assert_neighbor_page(
        first,
        ["e-01", "e-04"],
        {"total": 3, "shown": 2, "more": True, "next_cursor": "2"},
    )

    second = _get(client, **params, offset=2)

    _assert_neighbor_page(
        second,
        ["e-06"],
        {"total": 3, "shown": 1, "more": False, "next_cursor": None},
    )

    empty = _get(client, **dict(params, node_type="missing"))

    _assert_neighbor_page(
        empty,
        [],
        {"total": 0, "shown": 0, "more": False, "next_cursor": None},
    )
    assert pool.conn.queries[0] == (
        "SELECT set_config('statement_timeout', $1, true)",
        ("1500",),
    )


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


def test_lineage_route_returns_bounded_prov_tree(monkeypatch: Any) -> None:
    client = _lineage_client(monkeypatch, _chain_nodes(), _chain_edges())

    response = _lineage_get(client, max_depth=2)

    assert response.status_code == 200, response.text
    page = response.json()
    _assert_lineage_metadata(page)
    assert page["tree"] == _expected_lineage_tree()


def test_lineage_depth_four_cycles_and_graph_misses(monkeypatch: Any) -> None:
    nodes = _chain_nodes() + [_node("n-foreign", graph_id="g-foreign")]
    edges = _chain_edges() + [
        _prov_edge("e-cycle", "n-a2", "n-center"),
        _prov_edge("e-invalid", "n-center", "n-a5", invalidated_at="2026-01-02"),
        _prov_edge("e-other", "n-center", "n-foreign"),
        _prov_edge("e-not-prov", "n-center", "n-a5", relation="r4:relatedTo"),
    ]
    client = _lineage_client(monkeypatch, nodes, edges)

    page = _lineage_get(client, max_depth=4).json()
    ids = [item["node"]["id"] for item in page["tree"]]
    assert ids == ["n-center", "n-a1", "n-a2", "n-a3", "n-a4", "n-d1", "n-d2"]
    assert len(ids) == len(set(ids))
    assert page["depth"] == 4
    assert page["depth_limit_reached"] is True
    assert _lineage_get(client, max_depth=5).status_code == 422
    _assert_lineage_directions(client)

    miss_client = _lineage_client(monkeypatch, nodes, edges)
    unknown = _lineage_get(miss_client, "n-unknown")
    foreign = _lineage_get(miss_client, "n-foreign")
    assert unknown.status_code == foreign.status_code == 404
    assert unknown.json() == foreign.json()
    _assert_lineage_anonymous_refused(monkeypatch)


def test_lineage_marks_frontier_cap_as_truncated(monkeypatch: Any) -> None:
    monkeypatch.setattr("umrs.knowledge.agent_lineage.FRONTIER_MAX", 2)
    nodes = [
        _node("n-center"),
        _node("n-child-0"),
        _node("n-child-1"),
        _node("n-child-2"),
    ]
    edges = [
        _prov_edge("e-child-0", "n-child-0", "n-center"),
        _prov_edge("e-child-1", "n-child-1", "n-center"),
        _prov_edge("e-child-2", "n-child-2", "n-center"),
    ]
    client = _lineage_client(monkeypatch, nodes, edges)

    response = _lineage_get(client, direction="descendants", max_depth=1)

    assert response.status_code == 200, response.text
    page = response.json()
    assert [entry["node"]["id"] for entry in page["tree"]] == [
        "n-center",
        "n-child-0",
        "n-child-1",
    ]
    assert [entry["depth"] for entry in page["tree"]] == [0, 1, 1]
    assert page["truncated"] is True
    assert page["omitted"] == 1


def test_lineage_response_is_utf8_capped_and_deterministic(monkeypatch: Any) -> None:
    nodes = [_node("n-center")]
    edges = []
    for index in range(30):
        node_id = f"n-{index:02d}"
        nodes.append(_node(node_id))
        nodes[-1]["label"] = "漢" * 140
        edges.append(_prov_edge(f"e-{index:02d}", "n-center", node_id))
    client = _lineage_client(monkeypatch, nodes, edges)

    first = _lineage_get(client, max_depth=1)
    second = _lineage_get(client, max_depth=1)
    assert first.status_code == second.status_code == 200
    assert first.content == second.content
    assert len(first.content) <= 2048
    page = first.json()
    assert page["truncated"] is True
    assert page["omitted"] > 0
    assert page["tree"][0]["node"]["id"] == "n-center"


def test_lineage_root_alone_respects_the_byte_cap(monkeypatch: Any) -> None:
    root = _node("n-center")
    root["label"] = "漢" * 140
    client = _lineage_client(monkeypatch, [root], [])

    response = _lineage_get(client, max_depth=0)

    assert response.status_code == 200
    assert len(response.content) <= 2048
    assert response.json()["tree"][0]["node"]["id"] == "n-center"


def test_lineage_uses_the_canonical_prov_relation(monkeypatch: Any) -> None:
    nodes = [_node("n-center"), _node("n-child"), _node("n-legacy")]
    canonical = _prov_edge("e-canonical", "n-center", "n-child")
    canonical["relation_class"] = "custom:NotProv"
    legacy = _prov_edge("e-legacy", "n-center", "n-legacy", relation="custom:NotProv")
    legacy["relation_class"] = "prov:wasDerivedFrom"
    client = _lineage_client(monkeypatch, nodes, [canonical, legacy])

    page = _lineage_get(client, max_depth=1).json()

    assert [row["node"]["id"] for row in page["tree"]] == ["n-center", "n-legacy"]


def test_lineage_root_class_and_term_id_respect_the_byte_cap(monkeypatch: Any) -> None:
    root = _node("n-center")
    root["node_class"] = "x" * 3000
    client = _lineage_client(monkeypatch, [root], [])

    response = _lineage_get(client, max_depth=0)

    assert response.status_code == 200
    assert len(response.content) <= 2048
    raw_page = {
        "tree": [
            {
                "node": {
                    "id": "n-center",
                    "label": "n-center",
                    "node_class": "x" * 3000,
                    "term_id": "x" * 3000,
                }
            }
        ]
    }
    _fit_root(raw_page)
    assert json_size(raw_page) <= 2048
    root_node = raw_page["tree"][0]["node"]
    assert len(root_node["node_class"]) < 3000
    assert len(root_node["term_id"]) < 3000


def _run_row(node_id: str, run_key: str, *, invalidated_at: str | None = None) -> dict[str, Any]:
    row = _node(node_id, node_type="entity")
    row.update(
        node_class="r4:Run",
        attrs={"r4:runKey": run_key, "r4:workflow": "wf-shared"},
        invalidated_at=invalidated_at,
    )
    return row


def _assert_run_page(response: Any, expected: list[str]) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    page = response.json()
    assert [row["id"] for row in page["rows"]] == expected
    assert all(row["id"] != "run-other" for row in page["rows"])
    assert all(row["id"] != "run-old" for row in page["rows"])
    assert len(response.content) <= FIND_CAP_BYTES
    return page


def _run_find_page(
    rows: list[dict[str, Any]], plan: Any, *, offset: int, limit: int
) -> tuple[list[dict[str, Any]], int, int]:
    key = json.loads(plan.params[-1])["r4:runKey"]
    matches = [row for row in rows if row["attrs"]["r4:runKey"] == key]
    live = sorted(
        (row for row in matches if row["invalidated_at"] is None),
        key=lambda row: row["node_id"],
    )
    return live[offset : offset + limit + 1], len(live), len(matches) - len(live)


def test_exact_run_key_reuses_the_current_run(monkeypatch: Any) -> None:
    rows = [
        _run_row("run-b", "key-a"),
        _run_row("run-a", "key-a"),
        _run_row("run-other", "key-b"),
        _run_row("run-old", "key-a", invalidated_at="2026-01-02"),
    ]
    pool = _LineagePool([], [])
    client = _client([_graph_row()] * 10, monkeypatch, knowledge_pool=pool)
    context = TypingContext.from_snapshot(bundled_snapshot())

    async def fake_typing_context(_conn: Any, _scope: Any) -> TypingContext:
        return context

    async def fake_run_find(_conn: Any, plan: Any, *, offset: int, limit: int) -> Any:
        assert plan.class_id == "r4:Run"
        assert plan.order_sql == "n.node_id"
        assert "n.attrs @>" in plan.where_sql
        assert plan.cols == ()
        assert plan.include_invalidated is False
        return _run_find_page(rows, plan, offset=offset, limit=limit)

    monkeypatch.setattr(
        "umrs.api.knowledge_agent_reads.typing_context", fake_typing_context
    )
    monkeypatch.setattr("umrs.api.knowledge_agent_reads.run_find", fake_run_find)
    url = f"/umrs/knowledge/graphs/{_GRAPH}/runs"
    headers = {"X-Project-ID": _PROJECT}

    first = client.get(url, params={"run_key": "key-a", "limit": 1}, headers=headers)

    page = _assert_run_page(first, ["run-a"])
    assert page["rows"][0]["attrs"]["r4:runKey"] == "key-a"
    assert page["total"] == 2
    assert page["more"] is True

    second = client.get(
        url,
        params={"run_key": "key-a", "limit": 1, "cursor": page["next_cursor"]},
        headers=headers,
    )
    _assert_run_page(second, ["run-b"])

    before = len(pool.conn.queries)
    responses = [
        client.get(url, params=params, headers=headers)
        for params in ({}, {"run_key": ""}, {"run_key": " "}, {"run_key": "x" * 501})
    ]
    assert [response.status_code for response in responses] == [422, 422, 400, 422]
    assert len(pool.conn.queries) == before
