"""Bounded PROV lineage for agent graph reads (ADR-085 ``kg_lineage``).

The root is selected by id and graph in one statement, so an unknown id and a
node of another graph are the same miss. Each following hop uses the same
graph-aware, live-edge predicates as :mod:`agent_path`; only the four PROV
relations admitted by ADR-085 are traversed. Ancestors follow outgoing edges
and descendants follow incoming ones.

Traversal is iterative, not recursive: at most four hops per direction, with
bounded frontiers and hop rows. Cycles are cut by a shared visited set. The
JSON answer is a deterministic, depth-indented preorder tree capped at 2 KB.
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
    "LINEAGE_CAP_BYTES",
    "PROV_RELATIONS",
    "LineageEntry",
    "LineageResult",
    "lineage_page",
    "read_lineage",
]

LINEAGE_CAP_BYTES = 2048
DEPTH_MAX = 4
FRONTIER_MAX = 64
HOP_ROWS_MAX = 512
PROV_RELATIONS = frozenset(
    {
        "prov:used",
        "prov:wasAttributedTo",
        "prov:wasDerivedFrom",
        "prov:wasGeneratedBy",
    }
)

_ROOT_SQL = (
    "SELECT n.node_id, n.label, n.node_type, n.node_class, n.status "
    "FROM knowledge_nodes n WHERE n.node_id = $4 "
    "AND n.project_id = $1 AND (n.graph_id = $2 OR (n.graph_id = '' AND $3))"
)
_HOP_TEMPLATE = """SELECT e.edge_id, e.source_id, e.target_id,
       COALESCE(e.relation_class, e.relation_type) AS rel,
       n.node_id, n.label, n.node_type, n.node_class, n.status
FROM knowledge_edges e
JOIN knowledge_nodes n
  ON n.node_id = e.{neighbor}_id AND n.project_id = $1
 AND (n.graph_id = $2 OR (n.graph_id = '' AND $3))
JOIN knowledge_nodes f
  ON f.node_id = e.{frontier}_id AND f.project_id = $1
 AND (f.graph_id = $2 OR (f.graph_id = '' AND $3))
WHERE e.project_id = $1 AND (e.graph_id = $2 OR (e.graph_id = '' AND $3))
  AND e.{frontier}_id = ANY($4::text[])
  AND COALESCE(e.relation_class, e.relation_type) = ANY($5::text[])
  AND e.invalidated_at IS NULL AND e.status <> 'invalidated'
ORDER BY e.{frontier}_id, rel, n.node_id, e.edge_id
LIMIT {row_limit}"""


def _hop_sql(frontier: str, neighbor: str) -> str:
    return _HOP_TEMPLATE.format(
        frontier=frontier, neighbor=neighbor, row_limit=HOP_ROWS_MAX + 1
    )


_HOPS = {
    "ancestors": _hop_sql("source", "target"),
    "descendants": _hop_sql("target", "source"),
}


@dataclass(frozen=True)
class LineageEntry:
    """One non-root tree row; ``parent_id`` is the preceding tree parent."""

    parent_id: str
    node_id: str
    edge_id: str
    relation: str
    direction: str
    depth: int


@dataclass
class LineageResult:
    """The bounded database result, before the serialized byte cap."""

    root: Mapping[str, Any] | None = None
    nodes: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    entries: list[LineageEntry] = field(default_factory=list)
    missing: bool = False
    depth_limit_reached: bool = False
    truncated: bool = False


def _record_hop(
    result: LineageResult,
    rows: Sequence[Mapping[str, Any]],
    direction: str,
    depth: int,
    seen: set[str],
) -> list[str]:
    """Record new nodes in SQL order and return the next bounded frontier."""
    if len(rows) > HOP_ROWS_MAX:
        result.truncated = True
        rows = rows[:HOP_ROWS_MAX]
    following: list[str] = []
    parent_column = "source_id" if direction == "ancestors" else "target_id"
    for consumed, row in enumerate(rows):
        node_id = str(row["node_id"])
        if node_id in seen:
            continue
        seen.add(node_id)
        result.nodes[node_id] = row
        result.entries.append(
            LineageEntry(
                parent_id=str(row[parent_column]),
                node_id=node_id,
                edge_id=str(row["edge_id"]),
                relation=str(row["rel"]),
                direction=direction,
                depth=depth,
            )
        )
        following.append(node_id)
        if len(following) >= FRONTIER_MAX:
            result.truncated = True
            result.truncated |= consumed + 1 < len(rows)
            break
    return following


def _ordered_entries(root_id: str, entries: Sequence[LineageEntry]) -> list[LineageEntry]:
    """A stable preorder: ancestors first, then descendants, siblings sorted."""
    children: dict[tuple[str, str], list[LineageEntry]] = {}
    for entry in entries:
        children.setdefault((entry.direction, entry.parent_id), []).append(entry)
    for siblings in children.values():
        siblings.sort(key=lambda item: (item.relation, item.node_id, item.parent_id))
    ordered: list[LineageEntry] = []
    for direction in ("ancestors", "descendants"):
        stack = list(reversed(children.get((direction, root_id), [])))
        while stack:
            entry = stack.pop()
            ordered.append(entry)
            stack.extend(reversed(children.get((direction, entry.node_id), [])))
    return ordered


async def read_lineage(
    conn: Any,
    scope: GraphScope,
    node_id: str,
    *,
    max_depth: int = DEPTH_MAX,
    direction: str = "both",
) -> LineageResult:
    """Read a live, graph-local PROV tree of at most four hops per direction."""
    result = LineageResult()
    found = await conn.fetch(_ROOT_SQL, *scope.params, node_id)
    if not found:
        result.missing = True
        return result
    result.root = found[0]
    result.nodes[node_id] = found[0]
    seen = {node_id}
    depth = max(0, min(int(max_depth), DEPTH_MAX))
    directions = ("ancestors", "descendants") if direction == "both" else (direction,)
    for lane in directions:
        if lane not in _HOPS:
            raise ValueError("direction must be ancestors, descendants or both")
        frontier = [node_id]
        for level in range(1, depth + 1):
            if not frontier:
                break
            rows = await conn.fetch(
                _HOPS[lane], *scope.params, frontier, sorted(PROV_RELATIONS)
            )
            frontier = _record_hop(result, rows, lane, level, seen)
            if level == depth and frontier:
                result.depth_limit_reached = True
    return result


def _tree_item(entry: LineageEntry | None, result: LineageResult) -> dict[str, Any]:
    node_id = entry.node_id if entry is not None else str(result.root["node_id"])
    depth = entry.depth if entry is not None else 0
    return {
        "node": node_summary(result.nodes[node_id]),
        "rel": entry.relation if entry is not None else None,
        "direction": (
            {"ancestors": "ancestor", "descendants": "descendant"}[entry.direction]
            if entry is not None
            else "root"
        ),
        "edge_id": entry.edge_id if entry is not None else None,
        "depth": depth,
        "indent": "  " * depth,
    }


def _short_item(item: Mapping[str, Any]) -> dict[str, Any]:
    """The same tree row with only its identifying node fields."""
    node = item["node"]
    return {
        **item,
        "node": {"id": node["id"], "label": clean_text(node["label"])[:32]},
    }


def lineage_page(
    scope: GraphScope,
    node_id: str,
    max_depth: int,
    result: LineageResult,
) -> dict[str, Any]:
    """The deterministic JSON tree, trimmed to :data:`LINEAGE_CAP_BYTES`."""
    if result.root is None:
        raise ValueError("a missing node has no lineage page")
    depth = max(0, min(int(max_depth), DEPTH_MAX))
    entries = _ordered_entries(node_id, result.entries)
    items = [_tree_item(None, result)]
    items.extend(_tree_item(entry, result) for entry in entries)
    page: dict[str, Any] = {
        "graph_id": scope.graph_id,
        "node_id": node_id,
        "tree": [items[0]],
        "depth": 0,
        "max_depth": depth,
        "shown": 0,
        "omitted": len(entries),
        "depth_limit_reached": result.depth_limit_reached,
        "truncated": result.truncated,
        "cap_bytes": LINEAGE_CAP_BYTES,
    }
    room = LINEAGE_CAP_BYTES - json_size(page) - 8
    kept, _consumed = fit_items(items[1:], room, _short_item)
    page["tree"].extend(kept)
    page["shown"] = len(kept)
    page["omitted"] = len(entries) - len(kept)
    page["depth"] = max((item["depth"] for item in page["tree"]), default=0)
    page["truncated"] |= bool(page["omitted"])
    while len(page["tree"]) > 1 and json_size(page) > LINEAGE_CAP_BYTES:
        page["tree"].pop()
        page["shown"] -= 1
        page["omitted"] += 1
        page["truncated"] = True
    page["depth"] = max((item["depth"] for item in page["tree"]), default=0)
    _fit_root(page)
    return page


def _fit_root(page: dict[str, Any]) -> None:
    """Keep the identifying root row within the cap by shortening display fields."""
    if json_size(page) <= LINEAGE_CAP_BYTES:
        return
    page["truncated"] = True
    node = page["tree"][0]["node"]
    for key in ("label", "class", "node_class", "term_id"):
        if key not in node:
            continue
        value = str(node[key] or "")
        while value and json_size(page) > LINEAGE_CAP_BYTES:
            value = value[: max(0, len(value) // 2)]
            node[key] = clean_text(value, len(value)) if value else ""
        if json_size(page) <= LINEAGE_CAP_BYTES:
            return
