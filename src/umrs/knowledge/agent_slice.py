"""Deterministic, bounded graph slices for agent reads (ADR-085 ``kg_slice``).

The traversal is a breadth-first expansion from readable roots.  Every hop
uses the same graph and work-level scope predicates as ``kg_path`` and joins
*both* edge endpoints, so an edge cannot connect the result to a hidden node.
Only live nodes and edges are read.  There is no HTTP code in this module.

Pages are deltas of one deterministic traversal, not independent subgraphs.
Nodes have breadth-first order (roots and every frontier sorted by id).  An
edge belongs to the page containing the later of its two endpoints in that
order.  Consequently concatenating pages yields every retained node and edge
once, and every edge endpoint has been returned on that page or an earlier
one.  The offset cursor is bound to the graph, roots and selection by the
shared :mod:`agent_text` cursor contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .agent_find import GraphScope, bounded_read, node_summary, scope_sql
from .agent_path import DEPTH_MAX, FRONTIER_MAX, HOP_ROWS_MAX
from .agent_text import (
    clean_text,
    decode_cursor,
    encode_cursor,
    json_size,
    query_digest,
)

__all__ = [
    "DEPTH_MAX",
    "EDGES_MAX",
    "FRONTIER_MAX",
    "HOP_ROWS_MAX",
    "PAGE_MAX",
    "ROOTS_MAX",
    "SLICE_CAP_BYTES",
    "VISITED_MAX",
    "SliceError",
    "SliceResult",
    "bounded_slice",
    "read_slice",
]

ROOTS_MAX = 16
VISITED_MAX = FRONTIER_MAX
EDGES_MAX = HOP_ROWS_MAX
PAGE_MAX = 64
SLICE_CAP_BYTES = 16_384
RELATIONS_MAX = 16
RELATION_MAX = 200

_ROOT_SQL = (
    "SELECT n.node_id, n.label, n.node_type, n.node_class, n.status "
    "FROM knowledge_nodes n WHERE n.node_id = ANY($6::text[]) "
    f"AND {scope_sql('n')} AND n.invalidated_at IS NULL "
    "ORDER BY n.node_id"
)

# The two instances are selected from this closed table, never from request
# text.  $6 is the frontier and $7 the relation list (NULL selects all).
_HOP_TEMPLATE = """SELECT e.edge_id, e.source_id, e.target_id,
       COALESCE(e.relation_class, e.relation_type) AS rel,
       n.node_id, n.label, n.node_type, n.node_class, n.status
FROM knowledge_edges e
JOIN knowledge_nodes n ON n.node_id = e.{neighbor}
JOIN knowledge_nodes other ON other.node_id = e.{other}
WHERE {edge_scope} AND {node_scope} AND {other_scope}
  AND e.invalidated_at IS NULL
  AND n.invalidated_at IS NULL AND other.invalidated_at IS NULL
  AND e.{endpoint} = ANY($6::text[])
  AND ($7::text[] IS NULL OR e.relation_type = ANY($7)
       OR e.relation_class = ANY($7))
ORDER BY e.edge_id, n.node_id
LIMIT {row_limit}"""
_HOPS = {
    "out": _HOP_TEMPLATE.format(
        neighbor="target_id",
        other="source_id",
        endpoint="source_id",
        edge_scope=scope_sql("e"),
        node_scope=scope_sql("n"),
        other_scope=scope_sql("other"),
        row_limit=HOP_ROWS_MAX + 1,
    ),
    "in": _HOP_TEMPLATE.format(
        neighbor="source_id",
        other="target_id",
        endpoint="target_id",
        edge_scope=scope_sql("e"),
        node_scope=scope_sql("n"),
        other_scope=scope_sql("other"),
        row_limit=HOP_ROWS_MAX + 1,
    ),
}


class SliceError(ValueError):
    """A bounded slice selection or cursor is invalid."""


@dataclass
class SliceResult:
    """One page of a slice; ``omitted`` counts known discarded work."""

    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    next_cursor: str | None = None
    offset: int = 0
    total_nodes: int = 0
    total_edges: int = 0
    omitted: int = 0
    omitted_roots: int = 0
    truncated: bool = False
    depth_limit_reached: bool = False

    def as_dict(self) -> dict[str, Any]:
        """A transport-neutral snapshot, also used to enforce the byte cap."""
        return {
            "nodes": self.nodes,
            "edges": self.edges,
            "next_cursor": self.next_cursor,
            "offset": self.offset,
            "total_nodes": self.total_nodes,
            "total_edges": self.total_edges,
            "omitted": self.omitted,
            "omitted_roots": self.omitted_roots,
            "truncated": self.truncated,
            "depth_limit_reached": self.depth_limit_reached,
            "cap_bytes": SLICE_CAP_BYTES,
        }


@dataclass
class _Traversal:
    nodes: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    depths: dict[str, int] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    edges: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    omitted: int = 0
    omitted_roots: int = 0
    truncated: bool = False
    depth_limit_reached: bool = False


def _selection(
    roots: Sequence[str],
    max_depth: int,
    direction: str,
    rels: Sequence[str] | None,
    limit: int,
) -> tuple[list[str], int, tuple[str, ...], list[str] | None, int]:
    return (
        _root_ids(roots),
        _depth(max_depth),
        _lanes(direction),
        _relations(rels),
        _page_limit(limit),
    )


def _root_ids(roots: Sequence[str]) -> list[str]:
    if isinstance(roots, (str, bytes)) or not isinstance(roots, Sequence):
        raise SliceError("roots must be a sequence of node ids")
    if len(roots) > ROOTS_MAX or any(
        not isinstance(root, str) or not 0 < len(root) <= RELATION_MAX for root in roots
    ):
        raise SliceError(f"roots must contain 0 to {ROOTS_MAX} valid node ids")
    return sorted(set(roots))


def _depth(max_depth: int) -> int:
    if (
        isinstance(max_depth, bool)
        or not isinstance(max_depth, int)
        or not 0 <= max_depth <= DEPTH_MAX
    ):
        raise SliceError(f"max_depth must be between 0 and {DEPTH_MAX}")
    return max_depth


def _page_limit(limit: int) -> int:
    valid = isinstance(limit, int) and not isinstance(limit, bool)
    if not valid or not 1 <= limit <= PAGE_MAX:
        raise SliceError(f"limit must be between 1 and {PAGE_MAX}")
    return limit


def _lanes(direction: str) -> tuple[str, ...]:
    lanes = {
        "out": ("out",),
        "outgoing": ("out",),
        "ancestors": ("out",),
        "in": ("in",),
        "incoming": ("in",),
        "descendants": ("in",),
        "both": ("out", "in"),
    }.get(direction)
    if lanes is None:
        raise SliceError("direction must be out, in or both")
    return lanes


def _relations(rels: Sequence[str] | None) -> list[str] | None:
    if rels is None:
        return None
    valid = isinstance(rels, Sequence) and not isinstance(rels, (str, bytes))
    if not valid or not 0 < len(rels) <= RELATIONS_MAX:
        raise SliceError(f"rels must contain 1 to {RELATIONS_MAX} valid relation ids")
    if any(not _valid_relation(rel) for rel in rels):
        raise SliceError(f"rels must contain 1 to {RELATIONS_MAX} valid relation ids")
    return sorted(set(rels))


def _valid_relation(rel: Any) -> bool:
    if not isinstance(rel, str) or not 0 < len(rel) <= RELATION_MAX:
        return False
    return not any(char.isspace() or ord(char) < 32 for char in rel)


def _digest(scope: GraphScope, roots: list[str], depth: int, lanes: tuple[str, ...],
            rels: list[str] | None, limit: int) -> str:
    return query_digest(
        scope.graph_id,
        scope.project_id,
        {"roots": roots, "depth": depth, "lanes": lanes, "rels": rels, "limit": limit},
    )


async def read_slice(
    conn: Any,
    scope: GraphScope,
    roots: Sequence[str],
    *,
    max_depth: int = DEPTH_MAX,
    direction: str = "both",
    rels: Sequence[str] | None = None,
    cursor: str | None = None,
    limit: int = 32,
) -> SliceResult:
    """Read one deterministic page inside the caller's READ ONLY transaction."""
    root_ids, depth, lanes, relations, page_limit = _selection(
        roots, max_depth, direction, rels, limit
    )
    digest = _digest(scope, root_ids, depth, lanes, relations, page_limit)
    offset = decode_cursor(cursor, digest)
    traversal = await _traverse(conn, scope, root_ids, depth, lanes, relations)
    return _page(traversal, offset, page_limit, digest)


async def bounded_slice(
    pool: Any, scope: GraphScope, roots: Sequence[str], **selection: Any
) -> SliceResult:
    """Open the established bounded READ ONLY transaction and read a slice."""
    async with bounded_read(pool) as conn:
        return await read_slice(conn, scope, roots, **selection)


async def _traverse(
    conn: Any,
    scope: GraphScope,
    roots: list[str],
    depth: int,
    lanes: tuple[str, ...],
    rels: list[str] | None,
) -> _Traversal:
    result = _Traversal()
    if not roots:
        return result
    found = await conn.fetch(_ROOT_SQL, *scope.params, roots)
    result.omitted_roots = len(roots) - len(found)
    for row in found:
        node_id = str(row["node_id"])
        result.nodes[node_id] = row
        result.depths[node_id] = 0
        result.order.append(node_id)
    frontier = sorted(result.nodes)
    for level in range(1, depth + 1):
        if not frontier:
            break
        rows = await _hop_rows(conn, scope, frontier, lanes, rels, result)
        frontier = _record_rows(result, rows, level)
        if level == depth and frontier:
            result.depth_limit_reached = True
    if result.truncated:
        # A cap can retain a node while preventing its next hop from running.
        result.depth_limit_reached = True
    return result


async def _hop_rows(
    conn: Any,
    scope: GraphScope,
    frontier: list[str],
    lanes: tuple[str, ...],
    rels: list[str] | None,
    result: _Traversal,
) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    for lane in lanes:
        fetched = await conn.fetch(_HOPS[lane], *scope.params, frontier, rels)
        if len(fetched) > HOP_ROWS_MAX:
            result.omitted += len(fetched) - HOP_ROWS_MAX
            result.truncated = True
            fetched = fetched[:HOP_ROWS_MAX]
        rows.extend(fetched)
    return sorted(rows, key=lambda row: (str(row["node_id"]), str(row["edge_id"])))


def _record_rows(
    result: _Traversal, rows: list[Mapping[str, Any]], level: int
) -> list[str]:
    next_nodes: set[str] = set()
    for row in rows:
        neighbor = str(row["node_id"])
        edge_id = str(row["edge_id"])
        if neighbor not in result.nodes and len(result.nodes) >= VISITED_MAX:
            result.omitted += 1
            result.truncated = True
            continue
        if edge_id not in result.edges and len(result.edges) >= EDGES_MAX:
            result.omitted += 1
            result.truncated = True
            continue
        result.edges.setdefault(edge_id, row)
        if neighbor not in result.nodes:
            result.nodes[neighbor] = row
            result.depths[neighbor] = level
            result.order.append(neighbor)
            next_nodes.add(neighbor)
    frontier = sorted(next_nodes)
    if len(frontier) > FRONTIER_MAX:
        result.omitted += len(frontier) - FRONTIER_MAX
        result.truncated = True
        frontier = frontier[:FRONTIER_MAX]
    return frontier


def _node_item(row: Mapping[str, Any], depth: int) -> dict[str, Any]:
    item = node_summary(row)
    for key in ("class", "node_type", "tier"):
        item[key] = clean_text(item[key] or "")
    item["depth"] = depth
    return item


def _edge_item(row: Mapping[str, Any], depth: int) -> dict[str, Any]:
    return {
        "id": row["edge_id"],
        "source": row["source_id"],
        "target": row["target_id"],
        "rel": clean_text(row["rel"] or ""),
        "depth": depth,
    }


def _page(traversal: _Traversal, offset: int, limit: int, digest: str) -> SliceResult:
    if offset > len(traversal.order):
        raise SliceError("cursor is past the last page this read serves")
    positions = {node_id: index for index, node_id in enumerate(traversal.order)}
    end = min(offset + limit, len(traversal.order))
    nodes = [
        _node_item(traversal.nodes[node_id], traversal.depths[node_id])
        for node_id in traversal.order[offset:end]
    ]
    edges = []
    for row in traversal.edges.values():
        edge_depth = max(
            positions[str(row["source_id"])], positions[str(row["target_id"])]
        )
        if offset <= edge_depth < end:
            edges.append(_edge_item(row, edge_depth))
    edges.sort(key=lambda edge: (edge["depth"], edge["id"]))
    result = SliceResult(
        nodes=nodes,
        edges=edges,
        offset=offset,
        total_nodes=len(traversal.order),
        total_edges=len(traversal.edges),
        omitted=traversal.omitted,
        omitted_roots=traversal.omitted_roots,
        truncated=traversal.truncated,
        depth_limit_reached=traversal.depth_limit_reached,
    )
    _fit_page(result, digest)
    return result


def _fit_page(result: SliceResult, digest: str) -> None:
    _advance_cursor(result, digest)
    if json_size(result.as_dict()) <= SLICE_CAP_BYTES:
        return
    result.truncated = True
    _defer_suffix(result, digest)
    _clip_first_node(result)
    if json_size(result.as_dict()) > SLICE_CAP_BYTES:
        _skip_oversized_node(result, digest)


def _defer_suffix(result: SliceResult, digest: str) -> None:
    """Leave a suffix for the next page, together with all of its edges."""
    while json_size(result.as_dict()) > SLICE_CAP_BYTES and len(result.nodes) > 1:
        result.nodes.pop()
        end = result.offset + len(result.nodes)
        result.edges = [edge for edge in result.edges if edge["depth"] < end]
        _advance_cursor(result, digest)


def _clip_first_node(result: SliceResult) -> None:
    if json_size(result.as_dict()) <= SLICE_CAP_BYTES or not result.nodes:
        return
    node = result.nodes[0]
    result.nodes[0] = {
        "id": node["id"],
        "label": clean_text(node["label"])[:32],
        "depth": node["depth"],
        "clipped": True,
    }


def _skip_oversized_node(result: SliceResult, digest: str) -> None:
    """An id alone can exceed the byte cap; skip it rather than stall paging."""
    result.omitted += len(result.nodes) + len(result.edges)
    result.nodes.clear()
    result.edges.clear()
    result.offset += 1
    _advance_cursor(result, digest)


def _advance_cursor(result: SliceResult, digest: str) -> None:
    next_offset = result.offset + len(result.nodes)
    result.next_cursor = (
        encode_cursor(next_offset, digest) if next_offset < result.total_nodes else None
    )
