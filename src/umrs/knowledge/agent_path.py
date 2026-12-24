"""``kg_path`` on the server: up to three shortest paths (ADR-085 D-1).

A hop-wise bidirectional breadth-first search. Each hop is **one** statement
on the edge indexes (``source_id = ANY`` / ``target_id = ANY``) that expands
the smaller of the two frontiers, so a search to depth 4 costs at most four
edge statements whatever the graph's size; nothing enumerates simple paths.

Both endpoints must be nodes of the graph: one statement selects them by id
and graph together, so a node of another graph and an unknown id are the
same miss. Every edge is read with both of its endpoints joined in the same
graph, so a path never leaves the graph it was asked in.

The two searches meet first at the shortest distance: after the sides have
gone ``i`` and ``j`` hops, every node within those distances is known, so a
path of length ``i + j`` is seen as soon as it can exist, and a shorter one
would have been seen a hop earlier. Frontiers and hop reads are bounded
(:data:`FRONTIER_MAX`, :data:`HOP_ROWS_MAX`); when a bound cuts something
the answer says ``truncated`` and a miss is not reported as exhaustive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .agent_find import GraphScope, node_summary
from .agent_text import clean_text, fit_items, json_size

__all__ = [
    "DEPTH_MAX",
    "FRONTIER_MAX",
    "HOP_ROWS_MAX",
    "PATHS_MAX",
    "PATH_CAP_BYTES",
    "PathResult",
    "path_page",
    "shortest_paths",
]

#: ADR-085 D-1: the path answer is at most 1.5 KB.
PATH_CAP_BYTES = 1500
DEPTH_MAX = 4
PATHS_MAX = 3
FRONTIER_MAX = 400
HOP_ROWS_MAX = 4000
#: Predecessors kept per node: enough to tell PATHS_MAX paths apart.
_PREDS_MAX = PATHS_MAX

_ENDPOINTS_SQL = (
    "SELECT n.node_id FROM knowledge_nodes n WHERE n.node_id = ANY($4::text[]) "
    "AND n.project_id = $1 AND (n.graph_id = $2 OR (n.graph_id = '' AND $3))"
)
_HOP_SQL = """SELECT e.edge_id, e.source_id, e.target_id, e.status,
       COALESCE(e.relation_class, e.relation_type) AS rel
FROM knowledge_edges e
JOIN knowledge_nodes s
  ON s.node_id = e.source_id AND s.project_id = $1
 AND (s.graph_id = $2 OR (s.graph_id = '' AND $3))
JOIN knowledge_nodes t
  ON t.node_id = e.target_id AND t.project_id = $1
 AND (t.graph_id = $2 OR (t.graph_id = '' AND $3))
WHERE e.project_id = $1 AND (e.graph_id = $2 OR (e.graph_id = '' AND $3))
  AND e.invalidated_at IS NULL AND e.source_id <> e.target_id
  AND (e.source_id = ANY($4::text[]) OR e.target_id = ANY($5::text[]))
  AND ($6::text[] IS NULL OR e.relation_type = ANY($6::text[])
       OR e.relation_class = ANY($6::text[]))
ORDER BY e.edge_id LIMIT $7"""
_SUMMARY_SQL = (
    "SELECT n.node_id, n.label, n.node_type, n.node_class, n.status "
    "FROM knowledge_nodes n WHERE n.node_id = ANY($4::text[]) "
    "AND n.project_id = $1 AND (n.graph_id = $2 OR (n.graph_id = '' AND $3))"
)

#: One step of a path, read from ``a`` towards ``b``: (from, edge row, to).
Step = tuple[str, Mapping[str, Any], str]


@dataclass
class _Side:
    """One search front. ``forward`` is the side that starts at ``a``."""

    start: str
    forward: bool
    depth: int = 0
    dist: dict[str, int] = field(default_factory=dict)
    preds: dict[str, list[tuple[str, Mapping[str, Any]]]] = field(default_factory=dict)
    frontier: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.dist[self.start] = 0
        self.frontier = [self.start]


@dataclass
class PathResult:
    """What the search found. ``missing`` is True when an endpoint is not a
    node of the graph (the route answers 404 without saying which)."""

    missing: bool = False
    paths: list[list[Step]] = field(default_factory=list)
    hops: int = 0
    depth_limit_reached: bool = False
    truncated: bool = False
    nodes: dict[str, Mapping[str, Any]] = field(default_factory=dict)


def _follows(side: _Side, direction: str) -> tuple[bool, bool]:
    """``(from sources, from targets)``: which edge ends this side expands.

    A path that follows edges forwards (``outgoing``) leaves ``a`` through
    edges whose source is in the frontier, and reaches ``b`` through edges
    whose target is.
    """
    if direction == "both":
        return True, True
    along = (direction == "outgoing") == side.forward
    return along, not along


async def _hop(
    conn: Any,
    scope: GraphScope,
    side: _Side,
    direction: str,
    rels: Sequence[str] | None,
) -> bool:
    """Expand ``side`` by one hop with one statement. True when a bound cut
    the frontier or the rows read."""
    from_sources, from_targets = _follows(side, direction)
    frontier = side.frontier[:FRONTIER_MAX]
    rows = await conn.fetch(
        _HOP_SQL,
        *scope.params,
        frontier if from_sources else [],
        frontier if from_targets else [],
        list(rels) if rels else None,
        HOP_ROWS_MAX + 1,
    )
    cut = len(side.frontier) > FRONTIER_MAX or len(rows) > HOP_ROWS_MAX
    side.depth += 1
    reached: list[str] = []
    inside = set(frontier)
    for row in rows[:HOP_ROWS_MAX]:
        for here, there in _crossings(row, inside, from_sources, from_targets):
            _reach(side, here, there, row, reached)
    side.frontier = sorted(reached)
    return cut


def _crossings(
    row: Mapping[str, Any], inside: set[str], from_sources: bool, from_targets: bool
) -> list[tuple[str, str]]:
    """``(frontier node, node reached)`` for each way ``row`` leaves the frontier."""
    out = []
    if from_sources and row["source_id"] in inside:
        out.append((row["source_id"], row["target_id"]))
    if from_targets and row["target_id"] in inside:
        out.append((row["target_id"], row["source_id"]))
    return out


def _reach(
    side: _Side, here: str, there: str, row: Mapping[str, Any], reached: list[str]
) -> None:
    """Record ``there`` at this depth, with ``here`` as one way to get to it."""
    known = side.dist.get(there)
    if known is None:
        side.dist[there] = side.depth
        side.preds[there] = [(here, row)]
        reached.append(there)
    elif known == side.depth and len(side.preds[there]) < _PREDS_MAX:
        side.preds[there].append((here, row))


def _chains(side: _Side, node: str) -> list[list[tuple[str, Mapping[str, Any], str]]]:
    """Up to PATHS_MAX shortest chains from ``side.start`` to ``node``, each a
    list of ``(nearer node, edge, farther node)`` in walking order."""
    if node == side.start:
        return [[]]
    chains: list[list[tuple[str, Mapping[str, Any], str]]] = []
    for nearer, row in side.preds.get(node, []):
        for chain in _chains(side, nearer):
            chains.append([*chain, (nearer, row, node)])
            if len(chains) >= PATHS_MAX:
                return chains
    return chains


def _joined(front: _Side, back: _Side, meeting: Sequence[str]) -> list[list[Step]]:
    """Whole paths ``a → b`` through the meeting nodes, at most PATHS_MAX."""
    paths: list[list[Step]] = []
    for node in meeting:
        tails = [
            [(far, row, near) for near, row, far in reversed(chain)]
            for chain in _chains(back, node)
        ]
        for head in _chains(front, node):
            for tail in tails:
                paths.append([*head, *tail])
                if len(paths) >= PATHS_MAX:
                    return paths
    return paths


def _meeting(front: _Side, back: _Side) -> list[str]:
    """The nodes both sides reached with the smallest summed distance."""
    both = [node for node in front.dist if node in back.dist]
    if not both:
        return []
    best = min(front.dist[node] + back.dist[node] for node in both)
    return sorted(n for n in both if front.dist[n] + back.dist[n] == best)


async def _search(
    conn: Any,
    scope: GraphScope,
    sides: tuple[_Side, _Side],
    max_depth: int,
    direction: str,
    rels: Sequence[str] | None,
    result: PathResult,
) -> list[str]:
    """Alternate hops, smaller frontier first, until the sides meet, the
    depth is spent or a side has nowhere to go."""
    front, back = sides
    meeting = _meeting(front, back)
    while not meeting and result.hops < max_depth and front.frontier and back.frontier:
        side = front if len(front.frontier) <= len(back.frontier) else back
        result.truncated |= await _hop(conn, scope, side, direction, rels)
        result.hops += 1
        meeting = _meeting(front, back)
    return meeting


async def shortest_paths(
    conn: Any,
    scope: GraphScope,
    a: str,
    b: str,
    *,
    max_depth: int = DEPTH_MAX,
    direction: str = "both",
    rels: Sequence[str] | None = None,
) -> PathResult:
    """Up to :data:`PATHS_MAX` shortest paths from ``a`` to ``b`` of at most
    ``max_depth`` hops (clamped to :data:`DEPTH_MAX`)."""
    result = PathResult()
    wanted = sorted({a, b})
    found = await conn.fetch(_ENDPOINTS_SQL, *scope.params, wanted)
    if len(found) != len(wanted):
        result.missing = True
        return result
    depth = max(0, min(int(max_depth), DEPTH_MAX))
    front, back = _Side(a, forward=True), _Side(b, forward=False)
    meeting = await _search(conn, scope, (front, back), depth, direction, rels, result)
    if meeting:
        result.paths = _joined(front, back, meeting)
    else:
        result.depth_limit_reached = bool(
            result.hops >= depth and front.frontier and back.frontier
        )
    ids = sorted({a, b, *(step[2] for path in result.paths for step in path)})
    rows = await conn.fetch(_SUMMARY_SQL, *scope.params, ids)
    result.nodes = {row["node_id"]: row for row in rows}
    return result


# ── answer ─────────────────────────────────────────────────────────────────


def _path_item(path: Sequence[Step], start: str, result: PathResult) -> dict[str, Any]:
    """``nodes`` in walking order and ``edges`` between them: ``edges[i]``
    joins ``nodes[i]`` and ``nodes[i + 1]``; its ``direction`` is
    ``outgoing`` when the edge points the way the path walks."""
    ids = [start, *(step[2] for step in path)]
    nodes = []
    for node_id in ids:
        summary = node_summary(result.nodes[node_id])
        summary.pop("node_type")
        summary["label"] = clean_text(summary["label"], 60)
        nodes.append(summary)
    edges = [
        {
            "id": row["edge_id"],
            "relation": clean_text(row["rel"], 80),
            "direction": "outgoing" if row["source_id"] == here else "incoming",
            "tier": row["status"],
        }
        for here, row, _there in path
    ]
    return {"nodes": nodes, "edges": edges}


def _short_path(item: Mapping[str, Any]) -> dict[str, Any]:
    """Ids, relations and directions only, for a path that would not fit."""
    return {
        "nodes": [{"id": node["id"]} for node in item["nodes"]],
        "edges": [
            {key: edge[key] for key in ("id", "relation", "direction")}
            for edge in item["edges"]
        ],
        "clipped": True,
    }


def _miss_code(result: PathResult) -> str:
    if result.depth_limit_reached:
        return "kg_path_depth_exceeded"
    if result.truncated:
        return "kg_path_not_found_in_bounded_search"
    return "kg_path_not_found"


def path_page(
    scope: GraphScope, a: str, b: str, max_depth: int, result: PathResult
) -> dict[str, Any]:
    """The JSON answer, within :data:`PATH_CAP_BYTES`."""
    usable = [
        path
        for path in result.paths
        if all(step[2] in result.nodes for step in path) and a in result.nodes
    ]
    page: dict[str, Any] = {
        "graph_id": scope.graph_id,
        "a": a,
        "b": b,
        "found": bool(usable),
        "depth": len(usable[0]) if usable else None,
        "paths": [],
        "shown": 0,
        "omitted": len(usable),
        "max_depth": max_depth,
        "depth_limit_reached": result.depth_limit_reached,
        "truncated": result.truncated,
        "cap_bytes": PATH_CAP_BYTES,
    }
    if not usable:
        page["code"] = _miss_code(result)
        return page
    items = [_path_item(path, a, result) for path in usable]
    kept, _consumed = fit_items(
        items, PATH_CAP_BYTES - json_size(page) - 8, _short_path
    )
    page["paths"], page["shown"] = kept, len(kept)
    page["omitted"] = len(usable) - len(kept)
    return page
