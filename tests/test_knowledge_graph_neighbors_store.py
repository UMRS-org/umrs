"""Bounded one-hop graph reads for the ADR-085 ``kg_neighbors`` verb."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from umrs.knowledge.graph_registry import default_graph_id
from umrs.knowledge.store import KnowledgeStore

_PROJECT = "p-neighbors"
_GRAPH = default_graph_id(_PROJECT)
_OTHER_GRAPH = "g-other"
_Page = Callable[..., Awaitable[list[tuple[Any, Any]]]]


class _FakeAsyncConn:
    """Execute the store's PostgreSQL-shaped read against an in-memory database."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        self.queries.append((sql, params))
        sql = re.sub(
            r"= ANY\((\$\d+)::text\[\]\)", r"IN (SELECT value FROM json_each(\1))", sql
        )
        params = tuple(json.dumps(p) if isinstance(p, list) else p for p in params)
        placeholders = re.findall(r"\$(\d+)", sql)
        sqlite_sql = re.sub(r"\$\d+", "?", sql).replace("::text", "")
        ordered_params = [params[int(number) - 1] for number in placeholders]
        rows = [dict(row) for row in self._db.execute(sqlite_sql, ordered_params)]
        for row in rows:
            for key in ("content", "edge_content"):
                if isinstance(row.get(key), str):
                    row[key] = json.loads(row[key])
        return rows

    async def fetchval(self, sql: str, *params: Any) -> Any:
        rows = await self.fetch(sql, *params)
        return next(iter(rows[0].values())) if rows else None


class _Acquire:
    def __init__(self, conn: _FakeAsyncConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeAsyncConn:
        return self._conn

    async def __aexit__(self, *_exc: Any) -> bool:
        return False


class _FakeAsyncPool:
    """Small asyncpg-pool double; its connection really applies the SQL."""

    def __init__(self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
        self._db = sqlite3.connect(":memory:")
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            CREATE TABLE knowledge_nodes (
                node_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                label TEXT NOT NULL,
                node_type TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                source_ir TEXT,
                created_at TEXT,
                updated_at TEXT,
                graph_id TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                scope_path TEXT,
                discard_event TEXT
            );
            CREATE TABLE knowledge_edges (
                edge_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT,
                graph_id TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                scope_path TEXT,
                discard_event TEXT
            );
            """
        )
        self._insert_rows("knowledge_nodes", nodes)
        self._insert_rows("knowledge_edges", edges)
        self.conn = _FakeAsyncConn(self._db)

    def _insert_rows(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        columns = list(rows[0])
        sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})"
        values = [
            tuple(json.dumps(row[column]) if column == "content" else row[column] for column in columns)
            for row in rows
        ]
        self._db.executemany(sql, values)

    def acquire(self) -> _Acquire:
        return _Acquire(self.conn)


def _node(
    node_id: str,
    *,
    project_id: str = _PROJECT,
    graph_id: str = _GRAPH,
    node_type: str = "concept",
) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "project_id": project_id,
        "label": node_id,
        "node_type": node_type,
        "content": {"node": node_id},
        "content_hash": f"hash-{node_id}",
        "source_ir": None,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "graph_id": graph_id,
        "status": "established",
        "confidence": 1.0,
    }


def _edge(
    edge_id: str,
    source_id: str,
    target_id: str,
    *,
    relation_type: str = "supports",
    project_id: str = _PROJECT,
    graph_id: str = _GRAPH,
) -> dict[str, Any]:
    return {
        "edge_id": edge_id,
        "project_id": project_id,
        "source_id": source_id,
        "target_id": target_id,
        "relation_type": relation_type,
        "content": {"edge": edge_id},
        # Deliberately tie every timestamp: edge_id must break ordering ties.
        "created_at": "2026-01-01T00:00:00Z",
        "graph_id": graph_id,
        "status": "established",
        "confidence": 1.0,
    }


def _fixture_pool(
    nodes: list[dict[str, Any]] | None = None,
    extra_edges: list[dict[str, Any]] | None = None,
) -> _FakeAsyncPool:
    if nodes is None:
        nodes = [
            _node("n-center"),
            _node("n-a"),
            _node("n-b", graph_id=""),  # Legacy node in the default graph.
            _node("n-c"),
            _node("n-d"),
            _node("n-other", graph_id=_OTHER_GRAPH),
            _node("n-wrong-graph", graph_id=_OTHER_GRAPH),
            _node("n-foreign", project_id="p-other"),
        ]
    edges = [
        _edge("e-01", "n-center", "n-a"),
        _edge("e-02", "n-b", "n-center", graph_id=""),  # Legacy edge.
        _edge("e-x1", "n-center", "n-a", project_id="p-other"),
        _edge("e-03", "n-center", "n-c", relation_type="depends"),
        _edge("e-x2", "n-center", "n-wrong-graph"),
        _edge("e-04", "n-center", "n-center"),  # One self-loop, not two rows.
        _edge("e-x3", "n-center", "n-foreign"),
        _edge("e-05", "n-d", "n-center"),
        _edge("e-x4", "n-a", "n-b"),
        _edge("e-20", "n-center", "n-other", graph_id=_OTHER_GRAPH),
    ]
    edges.extend(extra_edges or [])
    return _FakeAsyncPool(nodes, edges)


def _edge_ids(rows: list[tuple[Any, Any]]) -> list[str]:
    return [edge.edge_id for edge, _node in rows]


async def _check_pages_and_legacy_rows(page: _Page) -> None:
    first = await page()
    second = await page(offset=2)
    third = await page(offset=4)
    assert (_edge_ids(first), _edge_ids(second), _edge_ids(third)) == (
        ["e-01", "e-02"],
        ["e-03", "e-04"],
        ["e-05"],
    )
    assert _edge_ids(await page(offset=2)) == ["e-03", "e-04"]
    assert await page(offset=6) == []

    # The legacy edge/node pair is visible, and a self-loop occurs only once.
    assert second[0][1].node_id == "n-c"
    assert second[1][0].source_id == second[1][0].target_id == "n-center"
    assert second[1][1].node_id == "n-center"
    assert first[1][1].node_id == "n-b"
    assert first[1][1].graph_id == ""


async def _check_direction_filters(page: _Page) -> None:
    assert _edge_ids(await page(direction="outgoing", limit=10)) == [
        "e-01",
        "e-03",
        "e-04",
    ]
    assert _edge_ids(await page(direction="incoming", limit=10)) == [
        "e-02",
        "e-04",
        "e-05",
    ]
    assert _edge_ids(await page(direction="incoming", offset=2)) == ["e-05"]


async def _check_relation_and_graph_filters(page: _Page) -> None:
    assert _edge_ids(await page(relation="supports", offset=2)) == [
        "e-04",
        "e-05",
    ]
    assert _edge_ids(await page(relation="depends")) == ["e-03"]

    other_graph = await page(graph_id=_OTHER_GRAPH, limit=10)
    assert _edge_ids(other_graph) == ["e-20"]
    assert other_graph[0][1].graph_id == _OTHER_GRAPH


async def _check_page_bounds(page: _Page, pool: _FakeAsyncPool) -> None:
    # The store, not only its HTTP caller, caps a requested page size.
    await page(limit=100_000)
    assert pool.conn.queries[-1][1][-2:] == (100, 0)
    with pytest.raises(ValueError, match="direction"):
        await page(direction="sideways")


async def _exercise_graph_neighbors() -> None:
    pool = _fixture_pool()
    store = KnowledgeStore(pool)

    async def page(**overrides: Any) -> list[tuple[Any, Any]]:
        params = {
            "project_id": _PROJECT,
            "graph_id": _GRAPH,
            "node_id": "n-center",
            "limit": 2,
            "offset": 0,
        }
        params.update(overrides)
        return await store.list_graph_neighbors(**params)

    await _check_pages_and_legacy_rows(page)
    await _check_direction_filters(page)
    await _check_relation_and_graph_filters(page)
    await _check_page_bounds(page, pool)


def test_graph_neighbors_query_filters_before_pagination() -> None:
    asyncio.run(_exercise_graph_neighbors())


async def _check_graph_neighbors_count_filters(
    count: Callable[..., Awaitable[int]],
) -> None:
    # The default graph includes the legacy edge with an empty graph_id.
    assert await count() == 5
    assert await count(direction="outgoing") == 3
    assert await count(direction="incoming") == 3
    assert await count(relation="supports") == 4
    assert await count(relation="depends") == 1
    assert await count(graph_id=_OTHER_GRAPH) == 1
    assert await count(node_id="n-missing") == 0
    assert await count(relation="not-present") == 0


async def _exercise_graph_neighbors_count() -> None:
    pool = _fixture_pool()
    store = KnowledgeStore(pool)

    async def count(**overrides: Any) -> int:
        params = {
            "project_id": _PROJECT,
            "graph_id": _GRAPH,
            "node_id": "n-center",
        }
        params.update(overrides)
        return await store.count_graph_neighbors(**params)

    await _check_graph_neighbors_count_filters(count)

    page = await store.list_graph_neighbors(
        project_id=_PROJECT,
        graph_id=_GRAPH,
        node_id="n-center",
        limit=1,
        offset=1,
    )
    assert len(page) == 1
    assert await count() == 5
    count_sql, count_params = pool.conn.queries[-1]
    assert "LIMIT" not in count_sql.upper()
    assert "OFFSET" not in count_sql.upper()
    assert len(count_params) == 6


def test_graph_neighbors_count_uses_the_same_filters() -> None:
    asyncio.run(_exercise_graph_neighbors_count())


async def _exercise_graph_neighbors_node_type_filter() -> None:
    pool = _fixture_pool(
        [
            _node("n-center"),
            _node("n-a"),
            _node("n-b", graph_id="", node_type="entity"),
            _node("n-c"),
            _node("n-d", node_type="entity"),
            _node("n-other", graph_id=_OTHER_GRAPH),
            _node("n-wrong-graph", graph_id=_OTHER_GRAPH),
            _node("n-foreign", project_id="p-other"),
        ]
    )
    store = KnowledgeStore(pool)
    common = {
        "project_id": _PROJECT,
        "graph_id": _GRAPH,
        "node_id": "n-center",
        "node_type": "concept",
    }

    first = await store.list_graph_neighbors(**common, limit=1)
    second = await store.list_graph_neighbors(**common, limit=1, offset=1)
    assert (
        _edge_ids(first),
        _edge_ids(second),
        [node.node_type for _edge, node in first + second],
    ) == (["e-01"], ["e-03"], ["concept", "concept"])

    list_sql, list_params = pool.conn.queries[-1]
    assert (
        "n.node_type = $7" in list_sql,
        "LIMIT $8 OFFSET $9" in list_sql,
        list_params,
    ) == (True, True, (_PROJECT, _GRAPH, True, "n-center", "both", None, "concept", 1, 1))

    assert await store.count_graph_neighbors(**common) == 3
    count_sql, count_params = pool.conn.queries[-1]
    assert (
        "n.node_type = $7" in count_sql,
        "LIMIT" not in count_sql.upper(),
        "OFFSET" not in count_sql.upper(),
        count_params,
    ) == (True, True, True, (_PROJECT, _GRAPH, True, "n-center", "both", None, "concept"))

    assert await store.count_graph_neighbors(
        project_id=_PROJECT,
        graph_id=_GRAPH,
        node_id="n-center",
    ) == 5


def test_graph_neighbors_node_type_filters_before_pagination() -> None:
    asyncio.run(_exercise_graph_neighbors_node_type_filter())


async def _exercise_graph_neighbors_collapses_before_pagination() -> None:
    pool = _fixture_pool(
        extra_edges=[
            _edge("e-06", "n-a", "n-center", relation_type="depends"),
            _edge("e-07", "n-center", "n-center", relation_type="depends"),
        ]
    )
    store = KnowledgeStore(pool)
    common = {
        "project_id": _PROJECT,
        "graph_id": _GRAPH,
        "node_id": "n-center",
    }

    edge_rows = await store.list_graph_neighbors(**common, limit=100)
    assert len(edge_rows) == 7

    first = await store.list_graph_neighbors(
        **common, collapse="neighbor", limit=2
    )
    second = await store.list_graph_neighbors(
        **common, collapse="neighbor", limit=2, offset=2
    )
    third = await store.list_graph_neighbors(
        **common, collapse="neighbor", limit=2, offset=4
    )
    collapsed = first + second + third
    assert [(edge.edge_id, node.node_id) for edge, node in collapsed] == [
        ("e-01", "n-a"),
        ("e-02", "n-b"),
        ("e-03", "n-c"),
        ("e-04", "n-center"),
        ("e-05", "n-d"),
    ]
    assert [edge.relation_type for edge, _node in collapsed] == [
        "supports",
        "supports",
        "depends",
        "supports",
        "supports",
    ]
    assert (first[0][0].source_id, first[0][0].target_id) == ("n-center", "n-a")
    assert await store.count_graph_neighbors(**common, collapse="neighbor") == 5
    assert await store.count_graph_neighbors(**common) == 7


def test_graph_neighbors_collapses_before_pagination() -> None:
    asyncio.run(_exercise_graph_neighbors_collapses_before_pagination())
