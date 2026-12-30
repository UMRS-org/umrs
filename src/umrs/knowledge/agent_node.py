"""``kg_node`` on the server: one node with grouped edges (ADR-085 D-1).

Two statements inside the caller's bounded read: the node row, selected by
id **and** graph in one predicate (a node of another graph and an unknown id
run the same statement and both return no row), and its incident edges,
ranked per relation and direction in SQL so only the few shown per group
leave the database, each with the group's full count.

The answer (:func:`node_page`) holds class, tier, attributes, the required
attributes the node lacks, the grouped edges and at most three evidence
fragments, cut in fixed steps until it fits :data:`NODE_CAP_BYTES`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .agent_find import GraphScope, json_object, node_summary, scope_sql
from .agent_text import clean_text, clean_value, json_size
from .term_types import TypingContext

__all__ = [
    "EDGES_PER_GROUP",
    "EVIDENCE_MAX",
    "NODE_CAP_BYTES",
    "RELS_MAX",
    "evidence_fragments",
    "fetch_edges",
    "fetch_node",
    "node_page",
    "stated",
]

#: ADR-085 D-1: the node answer is at most 2.5 KB.
NODE_CAP_BYTES = 2500
EVIDENCE_MAX = 3
EDGES_PER_GROUP = 5
#: Edge rows read for one node (groups times EDGES_PER_GROUP at most).
EDGE_ROWS_MAX = 60
RELS_MAX = 8
#: The longest text a reviewer gets with a node, outside the cap above.
STATED_MAX = 20_000
ATTRS_MAX = 12
_EVIDENCE_KEYS = (
    "evidence",
    "evidence_fragments",
    "fragments",
    "evidence_text",
    "evidence_refs",
)
_EVIDENCE_FIELDS = 6

_NODE_SQL = (
    "SELECT n.node_id, n.label, n.node_type, n.node_class, n.status, n.attrs, "
    "n.content, n.invalidated_at, n.invalid_reason, n.created_at, n.updated_at, "
    "n.scope_path "
    "FROM knowledge_nodes n WHERE n.node_id = $6 "
    f"AND {scope_sql('n')}"
)
_EDGES_SQL = f"""WITH incident AS (
    SELECT e.edge_id, e.status AS edge_tier,
           COALESCE(e.relation_class, e.relation_type) AS rel,
           CASE WHEN e.source_id = $6 THEN 'outgoing' ELSE 'incoming' END AS direction,
           CASE WHEN e.source_id = $6 THEN e.target_id ELSE e.source_id END AS other_id
    FROM knowledge_edges e
    WHERE {scope_sql("e")}
      AND (e.source_id = $6 OR e.target_id = $6)
      AND e.invalidated_at IS NULL
      AND ($7::text[] IS NULL OR e.relation_type = ANY($7::text[])
           OR e.relation_class = ANY($7::text[]))
), ranked AS (
    SELECT i.edge_id, i.edge_tier, i.rel, i.direction,
           o.node_id, o.label, o.node_type, o.node_class, o.status,
           row_number() OVER (PARTITION BY i.rel, i.direction ORDER BY i.edge_id) AS rank,
           count(*) OVER (PARTITION BY i.rel, i.direction) AS group_total
    FROM incident i
    JOIN knowledge_nodes o
      ON o.node_id = i.other_id AND {scope_sql("o")}
)
SELECT * FROM ranked WHERE rank <= $8
ORDER BY rel, direction, edge_id LIMIT $9"""


async def fetch_node(conn: Any, scope: GraphScope, node_id: str) -> Any:
    """The node row of this graph, or None (unknown id, or another graph's)."""
    return await conn.fetchrow(_NODE_SQL, *scope.params, node_id)


async def fetch_edges(
    conn: Any, scope: GraphScope, node_id: str, rels: Sequence[str] | None
) -> list[Any]:
    """Up to :data:`EDGES_PER_GROUP` current edges per relation and direction,
    each with its neighbor in the same graph and the group's full count."""
    rows = await conn.fetch(
        _EDGES_SQL,
        *scope.params,
        node_id,
        list(rels) if rels else None,
        EDGES_PER_GROUP,
        EDGE_ROWS_MAX,
    )
    return list(rows)


# ── answer ─────────────────────────────────────────────────────────────────


def _evidence_items(content: Mapping[str, Any]) -> list[Any]:
    """Every evidence entry the node's content carries, in key order."""
    review = content.get("review")
    found: list[Any] = []
    sources = [content.get(key) for key in _EVIDENCE_KEYS]
    if isinstance(review, Mapping):
        sources.append(review.get("evidence_refs"))
    for value in sources:
        if isinstance(value, (list, tuple)):
            found.extend(item for item in value if item)
        elif value:
            found.append(value)
    return found


def _evidence_fragment(item: Any) -> Any:
    """One fragment: cleaned text, or the first scalar fields of a record."""
    if not isinstance(item, Mapping):
        return clean_value(item)
    return {
        clean_text(str(key), 40): clean_value(item[key])
        for key in sorted(item, key=str)[:_EVIDENCE_FIELDS]
    }


def evidence_fragments(content: Mapping[str, Any]) -> list[Any]:
    """The bounded, normalized evidence view shared by agent read models."""
    found = _evidence_items(content)
    return [_evidence_fragment(item) for item in found[:EVIDENCE_MAX]]


def _edge_groups(rows: Sequence[Mapping[str, Any]], per_group: int) -> dict[str, Any]:
    """``relation -> {outgoing: [...], incoming: [...], *_total}``."""
    groups: dict[str, Any] = {}
    for row in rows:
        group = groups.setdefault(clean_text(row["rel"], 80), {})
        shown = group.setdefault(row["direction"], [])
        group[f"{row['direction']}_total"] = int(row["group_total"])
        if len(shown) < per_group:
            neighbor = node_summary(row)
            neighbor.pop("node_type")
            neighbor["edge_id"] = row["edge_id"]
            neighbor["edge_tier"] = row["edge_tier"]
            shown.append(neighbor)
    return groups


def _node_block(row: Mapping[str, Any], ctx: TypingContext | None) -> dict[str, Any]:
    attrs = json_object(row["attrs"])
    node = node_summary(row)
    node["attrs"] = {key: clean_value(attrs[key]) for key in sorted(attrs)[:ATTRS_MAX]}
    node["attrs_more"] = max(0, len(attrs) - ATTRS_MAX)
    node["missing"] = _missing(row["node_class"], attrs, ctx)
    node["created_at"] = _stamp(row["created_at"])
    node["updated_at"] = _stamp(row["updated_at"])
    if row.get("scope_path"):
        node["scope_path"] = row["scope_path"]
    if row["invalidated_at"] is not None:
        node["invalidated"] = {
            "at": _stamp(row["invalidated_at"]),
            "reason": clean_text(row["invalid_reason"] or ""),
        }
    return node


def _missing(
    node_class: str | None, attrs: Mapping[str, Any], ctx: TypingContext | None
) -> list[str]:
    """Required attributes of the node's class that it does not carry."""
    if ctx is None or not node_class:
        return []
    return [a for a in ctx.required_attributes(node_class) if a not in attrs]


def _stamp(value: Any) -> str | None:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _steps(
    page: dict[str, Any],
    edges: Sequence[Mapping[str, Any]],
    evidence: Sequence[Any],
) -> list[Callable[[], None]]:
    """The cuts tried in order until the page fits; the last leaves only the
    node's identity, class, tier and counts."""

    def edges_to(count: int) -> Callable[[], None]:
        return lambda: page.update(edges=_edge_groups(edges, count))

    def evidence_to(count: int) -> Callable[[], None]:
        return lambda: page.update(evidence=list(evidence[:count]))

    def attrs_to(count: int) -> Callable[[], None]:
        def cut() -> None:
            attrs = page["node"]["attrs"]
            page["node"]["attrs"] = {key: attrs[key] for key in sorted(attrs)[:count]}

        return cut

    def bare() -> None:
        page["node"]["missing"] = page["node"]["missing"][:3]
        page["edges"] = {
            rel: {key: value for key, value in group.items() if key.endswith("_total")}
            for rel, group in list(page["edges"].items())[:6]
        }

    return [
        edges_to(2),
        evidence_to(1),
        attrs_to(4),
        edges_to(1),
        evidence_to(0),
        attrs_to(0),
        bare,
        lambda: page.update(edges={}),
    ]


def stated(row: Mapping[str, Any]) -> str:
    """What a finding says, for the person who reviews it ("" when the node
    has no statement of its own, such as a piece of a document)."""
    return clean_text(json_object(row["content"]).get("statement") or "", STATED_MAX)


def node_page(
    scope: GraphScope,
    row: Mapping[str, Any],
    edges: Sequence[Mapping[str, Any]],
    ctx: TypingContext | None,
) -> dict[str, Any]:
    """The JSON answer for one node, within :data:`NODE_CAP_BYTES`."""
    content = json_object(row["content"])
    found = _evidence_items(content)
    evidence = evidence_fragments(content)
    page: dict[str, Any] = {
        "graph_id": scope.graph_id,
        "node": _node_block(row, ctx),
        "edges": _edge_groups(edges, EDGES_PER_GROUP),
        "evidence": evidence,
        "evidence_total": len(found),
        "truncated": True,
        "cap_bytes": NODE_CAP_BYTES,
    }
    # A full edge read may have left whole groups in the database.
    cuts = int(len(edges) >= EDGE_ROWS_MAX)
    for step in _steps(page, edges, evidence):
        if json_size(page) <= NODE_CAP_BYTES:
            break
        step()
        cuts += 1
    page["truncated"] = cuts > 0
    return page
