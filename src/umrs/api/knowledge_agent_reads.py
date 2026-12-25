"""Bounded, read-only knowledge-graph operations for agent clients.

Kept separate from the registry/schema routes so agent read additions do not
change the existing graph-content contract.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from asyncpg.exceptions import QueryCanceledError
from fastapi import APIRouter, Path, Query, Request

from ..knowledge.agent_find import bounded_read
from ..knowledge.agent_lineage import DEPTH_MAX, lineage_page, read_lineage
from ..knowledge.store import _GRAPH_NEIGHBORS_MAX_LIMIT
from ._access import graph_read_allowed
from ._scope_identity import get_caller_scope
from .knowledge_agent_find import _ID_MAX, _NODE_MISSING, _readable_scope, _timed_out
from .knowledge_graphs import _knowledge_pool, _knowledge_store, _registry
from .scope_tokens import read_scope
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/knowledge/graphs", tags=["knowledge-graphs"])


def _row_dict(row: Any) -> dict[str, Any]:
    payload = asdict(row)
    content = payload.get("content")
    if isinstance(content, str):
        try:
            payload["content"] = json.loads(content)
        except (TypeError, ValueError):
            pass
    return payload


@router.get("/{graph_id}/neighbors")
async def get_graph_neighbors(
    graph_id: str,
    request: Request,
    node_id: str = Query(..., min_length=1),
    rel: str | None = Query(None),
    node_type: str | None = Query(None),
    direction: str = Query("both", pattern="^(outgoing|incoming|both)$"),
    offset: int = Query(0, ge=0),
    limit: int = Query(
        _GRAPH_NEIGHBORS_MAX_LIMIT, ge=0, le=_GRAPH_NEIGHBORS_MAX_LIMIT
    ),
) -> dict[str, Any]:
    """Return one bounded page of incident edges and their neighbor nodes."""
    scope = get_caller_scope(request)
    graph = _registry(request).resolve_graph(graph_id)
    if graph is None:
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Graph {graph_id} not found")
        )
    if not graph_read_allowed(
        request,
        graph_id=graph.graph_id,
        kind=graph.kind,
        project_id=graph.project_id,
        owner_id=graph.owner_id,
        stored_access=graph.access,
        scope=scope,
    ):
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Graph {graph_id} not found")
        )

    store = _knowledge_store(await _knowledge_pool(request), read_scope(request))
    rows = await store.list_graph_neighbors(
        project_id=graph.project_id or scope.project_id or "",
        graph_id=graph.graph_id,
        node_id=node_id,
        relation=rel,
        node_type=node_type,
        direction=direction,
        limit=limit,
        offset=offset,
    )
    return {
        "graph_id": graph.graph_id,
        "node_id": node_id,
        "neighbors": [
            {"edge": _row_dict(edge), "neighbor": _row_dict(neighbor)}
            for edge, neighbor in rows
        ],
        "offset": offset,
        "limit": limit,
    }


@router.get("/{graph_id}/nodes/{node_id}/lineage")
async def get_graph_lineage(
    graph_id: str,
    request: Request,
    node_id: str = Path(..., min_length=1, max_length=_ID_MAX),
    max_depth: int = Query(DEPTH_MAX, ge=0, le=DEPTH_MAX),
    direction: str = Query("both", pattern="^(ancestors|descendants|both)$"),
) -> dict[str, Any]:
    """A graph-local PROV ancestor/descendant tree (``kg_lineage``)."""
    scope = _readable_scope(request, graph_id)
    pool = await _knowledge_pool(request)
    try:
        async with bounded_read(pool) as conn:
            result = await read_lineage(
                conn,
                scope,
                node_id,
                max_depth=max_depth,
                direction=direction,
            )
    except QueryCanceledError as exc:
        _timed_out(exc)
    if result.missing:
        raise_typed(PlatformError.knowledgegraphs("not_found", _NODE_MISSING))
    return lineage_page(scope, node_id, max_depth, result)
