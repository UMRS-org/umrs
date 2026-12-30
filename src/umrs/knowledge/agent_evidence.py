"""Scoped, bounded claim history for the agent graph read model.

A claim's functional coordinate survives supersession while its ``node_id``
changes.  The target and every history row are therefore resolved through a
readable claim node, but history selection uses the durable coordinate rather
than the target node id.  Only claim rows and evidence already stored on those
nodes are read; evidence references are never dereferenced.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .agent_find import GraphScope, json_object, scope_sql
from .agent_node import STATED_MAX, evidence_fragments
from .agent_text import OFFSET_MAX, TEXT_MAX, clean_text, fit_items, json_size

__all__ = [
    "CLAIM_HISTORY_CAP_BYTES",
    "EVIDENCE_REFS_MAX",
    "HISTORY_LIMIT_MAX",
    "claim_history_page",
    "read_claim_history",
]

HISTORY_LIMIT_MAX = 50
_DEFAULT_LIMIT = 20
EVIDENCE_REFS_MAX = 32
CLAIM_HISTORY_CAP_BYTES = 24_000
_EVIDENCE_REFS_CAP_BYTES = 8_192

# scope_sql supplies $1..$5.  Both statements also reject a discard marker
# explicitly: no claim-node content marked as discarded belongs to this read.
_TARGET_SQL = f"""
SELECT c.subject, c.property, c.qualifier
FROM knowledge_claims c
JOIN knowledge_nodes n ON n.node_id = c.node_id AND {scope_sql("n")}
WHERE c.project_id = $1
  AND (c.graph_id = $2 OR ($3 AND c.graph_id = ''))
  AND c.node_id = $6
  AND n.discard_event IS NULL
"""

_HISTORY_SQL = f"""
SELECT c.claim_id, c.node_id, c.lifecycle, c.statement,
       c.superseded_by, c.revision_of, c.evidence_refs, n.content
FROM knowledge_claims c
JOIN knowledge_nodes n ON n.node_id = c.node_id AND {scope_sql("n")}
WHERE c.project_id = $1
  AND (c.graph_id = $2 OR ($3 AND c.graph_id = ''))
  AND c.subject = $6 AND c.property = $7 AND c.qualifier = $8
  AND c.lifecycle IN ('current', 'superseded', 'retracted')
  AND n.discard_event IS NULL
ORDER BY (c.lifecycle = 'current') DESC, c.stated_at DESC, c.claim_id ASC
LIMIT $9 OFFSET $10
"""


def _bounds(offset: int, limit: int) -> tuple[int, int]:
    bounded_offset = max(0, min(int(offset), OFFSET_MAX))
    bounded_limit = max(1, min(int(limit), HISTORY_LIMIT_MAX))
    return bounded_offset, bounded_limit


async def read_claim_history(
    conn: Any,
    scope: GraphScope,
    node_id: str,
    *,
    offset: int = 0,
    limit: int = _DEFAULT_LIMIT,
) -> list[Mapping[str, Any]] | None:
    """Return at most ``limit + 1`` visible rows, or ``None`` for no target.

    The extra row is pagination lookahead.  Both LIMIT and OFFSET are bind
    parameters; this function never enumerates an unbounded history.
    """
    offset, limit = _bounds(offset, limit)
    target = await conn.fetchrow(_TARGET_SQL, *scope.params, node_id)
    if target is None:
        return None
    rows = await conn.fetch(
        _HISTORY_SQL,
        *scope.params,
        target["subject"],
        target["property"],
        target["qualifier"],
        limit + 1,
        offset,
    )
    return list(rows)


def _refs(raw: Any) -> tuple[list[str], bool]:
    """Decode and bound durable identifiers without treating them as text."""
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return [], False
    if not isinstance(raw, (list, tuple)):
        return [], False
    return _bounded_refs(raw)


def _bounded_refs(raw: Sequence[Any]) -> tuple[list[str], bool]:
    """Keep whole identifiers, omitting only complete refs with a marker."""
    refs: list[str] = []
    used = 2
    truncated = False
    for ref in raw:
        if len(refs) >= EVIDENCE_REFS_MAX:
            truncated = True
            break
        if not isinstance(ref, str):
            truncated = True
            continue
        if len(ref) + used > _EVIDENCE_REFS_CAP_BYTES:
            truncated = True
            break
        cost = json_size(ref) + 1
        if cost + used > _EVIDENCE_REFS_CAP_BYTES:
            truncated = True
            break
        refs.append(ref)
        used += cost
    return refs, truncated


def _claim(row: Mapping[str, Any]) -> dict[str, Any]:
    content = json_object(row.get("content"))
    # The node read also understands legacy evidence keys.  This read model
    # deliberately exposes only content.evidence; refs stay in their own field.
    evidence = evidence_fragments({"evidence": content.get("evidence")})
    refs, refs_truncated = _refs(row.get("evidence_refs"))
    return {
        "claim_id": row["claim_id"],
        "node_id": row["node_id"],
        "lifecycle": row["lifecycle"],
        "status": row["lifecycle"],
        "statement": clean_text(row.get("statement") or "", STATED_MAX),
        "superseded_by": row.get("superseded_by"),
        "revision_of": row.get("revision_of"),
        "evidence_refs": refs,
        "evidence_refs_truncated": refs_truncated,
        "evidence": evidence,
    }


def _short_claim(claim: Mapping[str, Any]) -> dict[str, Any]:
    """Keep an oversized claim visible by shortening only its statement."""
    return {**claim, "statement": clean_text(claim["statement"], TEXT_MAX)}


def claim_history_page(
    scope: GraphScope,
    node_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    offset: int = 0,
    limit: int = _DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Serialize one already-bounded history read without performing I/O."""
    offset, limit = _bounds(offset, limit)
    page: dict[str, Any] = {
        "graph_id": scope.graph_id,
        "node_id": node_id,
        "claims": [],
        "shown": 0,
        "offset": offset,
        "limit": limit,
        "more": False,
        "next_offset": None,
        "cap_bytes": CLAIM_HISTORY_CAP_BYTES,
    }
    items = [_claim(row) for row in rows[:limit]]
    kept, consumed = fit_items(
        items, CLAIM_HISTORY_CAP_BYTES - json_size(page) - 8, _short_claim
    )
    following = offset + consumed
    page["claims"] = kept
    page["shown"] = len(kept)
    page["more"] = consumed < len(rows)
    page["next_offset"] = (
        following if page["more"] and following <= OFFSET_MAX else None
    )
    return page
