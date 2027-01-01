"""HTTP coverage for the bounded agent graph-slice read."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import knowledge_agent_reads
from umrs.knowledge.agent_find import GraphScope
from umrs.knowledge.agent_slice import SliceResult

_GRAPH = "g-unit"
_SCOPE = GraphScope("p-unit", _GRAPH, False)


def _client(monkeypatch: Any, pool: Any) -> TestClient:
    app = FastAPI()
    app.include_router(knowledge_agent_reads.router)
    scope_calls: list[tuple[Any, str]] = []

    def readable_scope(request: Any, graph_id: str) -> GraphScope:
        scope_calls.append((request, graph_id))
        return _SCOPE

    monkeypatch.setattr(
        knowledge_agent_reads,
        "_readable_scope",
        readable_scope,
    )

    async def knowledge_pool(_request: Any) -> Any:
        return pool

    monkeypatch.setattr(knowledge_agent_reads, "_knowledge_pool", knowledge_pool)
    app.state.scope_calls = scope_calls
    return TestClient(app)


def test_slice_route_returns_bounded_page(monkeypatch: Any) -> None:
    pool = object()
    client = _client(monkeypatch, pool)
    page = SliceResult(
        nodes=[{"id": "n-root", "label": "Root", "depth": 0}],
        edges=[],
        next_cursor="next-page",
        offset=0,
        total_nodes=2,
        total_edges=1,
        omitted=1,
        omitted_roots=0,
        truncated=True,
        depth_limit_reached=True,
    )
    calls: list[tuple[Any, GraphScope, list[str], dict[str, Any]]] = []

    async def fake_bounded_slice(
        actual_pool: Any,
        scope: GraphScope,
        roots: list[str],
        **selection: Any,
    ) -> SliceResult:
        calls.append((actual_pool, scope, roots, selection))
        return page

    monkeypatch.setattr(knowledge_agent_reads, "bounded_slice", fake_bounded_slice)
    response = client.get(
        f"/umrs/knowledge/graphs/{_GRAPH}/slice",
        params=[
            ("roots", "n-root"),
            ("roots", "n-other"),
            ("rels", "r4:relatedTo"),
            ("max_depth", "2"),
            ("direction", "outgoing"),
            ("cursor", "cursor-1"),
            ("limit", "7"),
        ],
    )

    assert response.status_code == 200, response.text
    assert response.json() == page.as_dict()
    assert [graph_id for _request, graph_id in client.app.state.scope_calls] == [_GRAPH]
    assert calls == [
        (
            pool,
            _SCOPE,
            ["n-root", "n-other"],
            {
                "max_depth": 2,
                "direction": "outgoing",
                "rels": ["r4:relatedTo"],
                "cursor": "cursor-1",
                "limit": 7,
            },
        )
    ]


class _NoRowsConn:
    def __init__(self) -> None:
        self.fetches = 0
        self.statements: list[tuple[str, tuple[Any, ...]]] = []

    @asynccontextmanager
    async def transaction(self, *, readonly: bool = False):
        assert readonly
        yield self

    async def execute(self, _sql: str, *_params: Any) -> str:
        self.statements.append((_sql, _params))
        return "SELECT 1"

    async def fetch(self, _sql: str, *_params: Any) -> list[Any]:
        self.fetches += 1
        raise AssertionError("malformed cursors must not read graph rows")


class _NoRowsPool:
    def __init__(self) -> None:
        self.conn = _NoRowsConn()

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


def test_slice_route_rejects_invalid_cursor(monkeypatch: Any) -> None:
    pool = _NoRowsPool()
    client = _client(monkeypatch, pool)

    response = client.get(
        f"/umrs/knowledge/graphs/{_GRAPH}/slice",
        params={"roots": "n-root", "cursor": "not-a-cursor"},
    )

    assert response.status_code == 400, response.text
    assert response.headers["x-platform-error-code"] == "knowledgegraphs.bad_request"
    assert pool.conn.fetches == 0
