"""Bounded graph-slice traversal, without HTTP or a database dependency."""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager
from typing import Any

import pytest
from umrs.knowledge import agent_slice
from umrs.knowledge.agent_find import GraphScope
from umrs.knowledge.agent_slice import SliceError, bounded_slice, read_slice
from umrs.knowledge.agent_text import CursorError, json_size

_SCOPE = GraphScope("p-unit", "g-unit", False)


def _node(node_id: str, **overrides: Any) -> dict[str, Any]:
    row = {
        "node_id": node_id,
        "project_id": "p-unit",
        "graph_id": "g-unit",
        "label": node_id,
        "node_type": "concept",
        "node_class": "r4:Dataset",
        "status": "established",
        "scope_path": None,
        "discard_event": None,
        "invalidated_at": None,
    }
    row.update(overrides)
    return row


def _edge(edge_id: str, source: str, target: str, **overrides: Any) -> dict[str, Any]:
    row = {
        "edge_id": edge_id,
        "project_id": "p-unit",
        "graph_id": "g-unit",
        "source_id": source,
        "target_id": target,
        "relation_class": "r4:relatedTo",
        "relation_type": "relatedTo",
        "status": "established",
        "scope_path": None,
        "discard_event": None,
        "invalidated_at": None,
    }
    row.update(overrides)
    return row


class _MemoryConn:
    """The root and two hop statements over rows, enforcing their predicates."""

    def __init__(self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
        self.nodes = {row["node_id"]: row for row in nodes}
        self.edges = {row["edge_id"]: row for row in edges}
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def _visible(self, row: dict[str, Any], scope: GraphScope) -> bool:
        if not self._live_in_graph(row, scope):
            return False
        if scope.reads.everything:
            return self._established_or_undiscarded(row)
        return self._scope_row_visible(row, scope.reads.params[1])

    @staticmethod
    def _live_in_graph(row: dict[str, Any], scope: GraphScope) -> bool:
        return (
            row["project_id"] == scope.project_id
            and row["invalidated_at"] is None
            and (
                row["graph_id"] == scope.graph_id
                or (scope.legacy and row["graph_id"] == "")
            )
        )

    @staticmethod
    def _established_or_undiscarded(row: dict[str, Any]) -> bool:
        return row["status"] == "established" or row["discard_event"] is None

    @staticmethod
    def _scope_row_visible(row: dict[str, Any], paths: list[str]) -> bool:
        return row["status"] == "established" or (
            row["discard_event"] is None
            and (row["scope_path"] is None or row["scope_path"] in paths)
        )

    async def fetch(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, params))
        scope = GraphScope(*params[:3], reads=_scope_reads(params[3], params[4]))
        if "n.node_id = ANY($6::text[])" in sql:
            return self._root_rows(set(params[5]), scope)
        rows = self._hop_rows(sql, params, scope)
        limit = int(re.search(r"LIMIT (\d+)", sql).group(1))
        return rows[:limit]

    def _root_rows(self, wanted: set[str], scope: GraphScope) -> list[dict[str, Any]]:
        return sorted(
            (
                dict(row)
                for row in self.nodes.values()
                if row["node_id"] in wanted and self._visible(row, scope)
            ),
            key=lambda row: row["node_id"],
        )

    def _hop_rows(
        self, sql: str, params: tuple[Any, ...], scope: GraphScope
    ) -> list[dict[str, Any]]:
        outgoing = "AND e.source_id = ANY($6::text[])" in sql
        frontier, rels = set(params[5]), params[6]
        rows = []
        for edge in self.edges.values():
            row = self._hop_row(edge, outgoing, frontier, rels, scope)
            if row is not None:
                rows.append(row)
        rows.sort(key=lambda row: (row["edge_id"], row["node_id"]))
        return rows

    def _hop_row(
        self,
        edge: dict[str, Any],
        outgoing: bool,
        frontier: set[str],
        rels: list[str] | None,
        scope: GraphScope,
    ) -> dict[str, Any] | None:
        endpoint, neighbor_id = _edge_endpoints(edge, outgoing)
        neighbor = self.nodes.get(neighbor_id)
        other = self.nodes.get(endpoint)
        if endpoint not in frontier or neighbor is None or other is None:
            return None
        relation = edge["relation_class"] or edge["relation_type"]
        if not _relation_matches(rels, relation):
            return None
        if not all(self._visible(row, scope) for row in (edge, neighbor, other)):
            return None
        return {**edge, **neighbor, "rel": relation}


def _edge_endpoints(edge: dict[str, Any], outgoing: bool) -> tuple[str, str]:
    if outgoing:
        return edge["source_id"], edge["target_id"]
    return edge["target_id"], edge["source_id"]


def _relation_matches(rels: list[str] | None, relation: str) -> bool:
    return rels is None or relation in rels


def _scope_reads(project: str, paths: list[str] | None):
    from umrs.scopes.visibility import EVERY_ROW, NO_SCOPE

    return EVERY_ROW if paths is None else NO_SCOPE


def _rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes = [
        _node(name)
        for name in ("n-root", "n-a", "n-b", "n-c", "n-d", "n-e", "n-f", "n-g", "n-z")
    ]
    nodes += [
        _node("n-foreign", graph_id="g-foreign"),
        _node("n-hidden", status="proposed", scope_path="s-secret"),
        _node("n-invalid", invalidated_at="2026-01-01"),
    ]
    edges = [
        _edge("e-01-root-a", "n-root", "n-a"),
        _edge("e-02-root-b", "n-root", "n-b"),
        _edge("e-03-a-c", "n-a", "n-c"),
        _edge("e-04-b-d", "n-b", "n-d"),
        _edge("e-05-a-d", "n-a", "n-d"),
        _edge("e-06-c-e", "n-c", "n-e"),
        _edge("e-07-e-f", "n-e", "n-f"),
        _edge("e-08-f-g", "n-f", "n-g"),
        _edge("e-09-foreign", "n-root", "n-foreign"),
        _edge("e-10-hidden", "n-root", "n-hidden"),
        _edge("e-11-invalid-node", "n-root", "n-invalid"),
        _edge("e-12-invalid-edge", "n-root", "n-z", invalidated_at="2026-01-01"),
        _edge("e-13-other-relation", "n-root", "n-z", relation_class="r4:other"),
    ]
    return nodes, edges


def _read(conn: _MemoryConn, roots: list[str], **options: Any):
    return asyncio.run(read_slice(conn, _SCOPE, roots, **options))


def _assert_slice_shape(page: Any) -> None:
    assert [node["id"] for node in page.nodes] == [
        "n-root", "n-a", "n-b", "n-c", "n-d"
    ]
    assert [edge["id"] for edge in page.edges] == [
        "e-01-root-a", "e-02-root-b", "e-03-a-c", "e-04-b-d", "e-05-a-d",
    ]


def _assert_visible_edges(page: Any) -> None:
    visible = {node["id"] for node in page.nodes}
    assert all(
        edge["source"] in visible and edge["target"] in visible
        for edge in page.edges
    )


def _assert_read_only(conn: _MemoryConn) -> None:
    assert all(
        "INSERT" not in sql and "UPDATE" not in sql for sql, _params in conn.calls
    )


def _read_pages(
    conn: _MemoryConn,
    roots: list[str],
    options: dict[str, Any],
    *,
    byte_cap: int | None = None,
    max_pages: int = 10,
) -> list[Any]:
    pages = []
    cursor = None
    while True:
        page = _read(conn, roots, cursor=cursor, **options)
        if byte_cap is not None:
            assert json_size(page.as_dict()) <= byte_cap
        pages.append(page)
        if page.next_cursor is None:
            return pages
        cursor = page.next_cursor
        assert len(pages) < max_pages


def _assert_edges_follow_nodes(pages: list[Any]) -> None:
    seen = set()
    for page in pages:
        seen.update(node["id"] for node in page.nodes)
        assert all(
            edge["source"] in seen and edge["target"] in seen
            for edge in page.edges
        )


def test_slice_traversal_stays_within_scope_and_depth() -> None:
    nodes, edges = _rows()
    conn = _MemoryConn(nodes, edges)

    first = _read(
        conn, ["n-root", "n-foreign", "n-missing"], max_depth=2, direction="out",
        rels=["r4:relatedTo"],
    )
    second = _read(conn, ["n-root", "n-foreign", "n-missing"], max_depth=2,
                   direction="out", rels=["r4:relatedTo"])

    assert first.as_dict() == second.as_dict()
    _assert_slice_shape(first)
    _assert_visible_edges(first)
    assert first.omitted_roots == 2
    assert first.depth_limit_reached is True
    assert first.truncated is False
    assert first.next_cursor is None
    _assert_read_only(conn)


def test_empty_roots_and_invalid_selections_are_bounded() -> None:
    conn = _MemoryConn(*_rows())
    empty = _read(conn, [])
    assert empty.nodes == [] and empty.edges == [] and empty.next_cursor is None
    assert conn.calls == []

    for options in ({"max_depth": 5}, {"max_depth": -1}, {"direction": "sideways"},
                    {"rels": "r4:relatedTo"}, {"rels": [""]}, {"limit": 0}):
        with pytest.raises(SliceError):
            _read(conn, ["n-root"], **options)
    assert conn.calls == []


def test_depth_zero_and_relation_and_direction_selection() -> None:
    conn = _MemoryConn(*_rows())
    root = _read(conn, ["n-root"], max_depth=0)
    assert [node["id"] for node in root.nodes] == ["n-root"]
    assert root.edges == [] and root.depth_limit_reached is False

    _assert_direction_selection()
    other = _read(conn, ["n-root"], rels=["r4:other"])
    assert [node["id"] for node in other.nodes] == ["n-root", "n-z"]
    assert [edge["id"] for edge in other.edges] == ["e-13-other-relation"]


def _assert_direction_selection() -> None:
    incoming = _MemoryConn(
        [_node("n-root"), _node("n-parent")],
        [_edge("e-in", "n-parent", "n-root")],
    )
    assert _read(incoming, ["n-root"], direction="out").total_nodes == 1
    page = _read(incoming, ["n-root"], direction="in")
    assert [node["id"] for node in page.nodes] == ["n-root", "n-parent"]
    assert [edge["id"] for edge in page.edges] == ["e-in"]


def test_offset_pages_resume_without_duplicate_nodes_or_edges() -> None:
    conn = _MemoryConn(*_rows())
    options = {"max_depth": 3, "direction": "out", "rels": ["r4:relatedTo"], "limit": 2}
    pages = _read_pages(conn, ["n-root"], options)

    node_ids = [node["id"] for page in pages for node in page.nodes]
    edge_ids = [edge["id"] for page in pages for edge in page.edges]
    assert node_ids == ["n-root", "n-a", "n-b", "n-c", "n-d", "n-e"]
    assert len(node_ids) == len(set(node_ids))
    assert len(edge_ids) == len(set(edge_ids)) == 6
    _assert_edges_follow_nodes(pages)

    with pytest.raises(CursorError):
        _read(conn, ["n-a"], cursor=pages[0].next_cursor, **options)


def test_caps_report_omitted_work_and_never_expose_an_endpoint(monkeypatch: Any) -> None:
    conn = _MemoryConn(*_rows())
    monkeypatch.setattr(agent_slice, "VISITED_MAX", 3)
    page = _read(conn, ["n-root"], max_depth=3, direction="out")
    assert len(page.nodes) == 3
    assert page.truncated is True and page.omitted > 0
    assert page.depth_limit_reached is True
    _assert_visible_edges(page)

    monkeypatch.setattr(agent_slice, "VISITED_MAX", 256)
    monkeypatch.setattr(agent_slice, "EDGES_MAX", 1)
    edge_capped = _read(conn, ["n-root"], max_depth=2, direction="out")
    assert len(edge_capped.edges) == 1
    assert edge_capped.truncated is True and edge_capped.omitted > 0


def test_page_text_is_capped_and_clipping_is_explicit(monkeypatch: Any) -> None:
    nodes = [_node("n-root", label="x" * 1000), _node("n-a", label="y" * 1000)]
    conn = _MemoryConn(nodes, [_edge("e-1", "n-root", "n-a")])
    monkeypatch.setattr(agent_slice, "SLICE_CAP_BYTES", 700)
    page = _read(conn, ["n-root"], max_depth=1, limit=2)
    assert json_size(page.as_dict()) <= 700
    assert page.truncated is True
    assert page.next_cursor is not None or page.omitted > 0


def test_byte_capped_pages_resume_without_losing_edges(monkeypatch: Any) -> None:
    conn = _MemoryConn(*_rows())
    monkeypatch.setattr(agent_slice, "SLICE_CAP_BYTES", 700)
    options = {"max_depth": 3, "direction": "out", "rels": ["r4:relatedTo"], "limit": 4}
    pages = _read_pages(conn, ["n-root"], options, byte_cap=700, max_pages=20)

    nodes = [node["id"] for page in pages for node in page.nodes]
    edges = [edge["id"] for page in pages for edge in page.edges]
    assert nodes == ["n-root", "n-a", "n-b", "n-c", "n-d", "n-e"]
    assert edges == [
        "e-01-root-a", "e-02-root-b", "e-03-a-c",
        "e-04-b-d", "e-05-a-d", "e-06-c-e",
    ]
    assert len(nodes) == len(set(nodes))
    assert len(edges) == len(set(edges))


def test_bounded_slice_uses_the_read_only_transaction() -> None:
    conn = _MemoryConn(*_rows())
    readonly_flags: list[bool] = []

    class _Transaction:
        def __init__(self, *, readonly: bool) -> None:
            readonly_flags.append(readonly)

        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *args: Any) -> None:
            return None

    conn.transaction = _Transaction  # type: ignore[method-assign]

    async def _execute(sql: str, *params: Any) -> None:
        conn.calls.append((sql, params))

    conn.execute = _execute  # type: ignore[attr-defined]

    class _Pool:
        @asynccontextmanager
        async def acquire(self):
            yield conn

    page = asyncio.run(bounded_slice(_Pool(), _SCOPE, ["n-root"], max_depth=0))
    assert [node["id"] for node in page.nodes] == ["n-root"]
    assert readonly_flags == [True]
    assert conn.calls[0][0] == "SELECT set_config('statement_timeout', $1, true)"
