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

from ..knowledge.agent_find import (
    FindError,
    FindQuery,
    Predicate,
    bounded_read,
    compile_find,
    find_page,
    run_find,
    typing_context,
)
from ..knowledge.agent_lineage import DEPTH_MAX, lineage_page, read_lineage
from ..knowledge.agent_slice import DEPTH_MAX as SLICE_DEPTH_MAX
from ..knowledge.agent_slice import SliceError, bounded_slice
from ..knowledge.agent_text import CURSOR_MAX, CursorError, decode_cursor
from ..knowledge.bundle_transaction import _pin
from ..knowledge.store import _GRAPH_NEIGHBORS_MAX_LIMIT
from ._access import graph_read_allowed
from ._scope_identity import get_caller_scope
from .knowledge_agent_find import (
    _ID_MAX,
    _NODE_MISSING,
    _bad_request,
    _readable_scope,
    _timed_out,
)
from .knowledge_graphs import _knowledge_pool, _knowledge_store, _registry
from .scope_tokens import read_scope
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/knowledge/graphs", tags=["knowledge-graphs"])

_RUN_KEY_MAX = 500
_RUNS_LIMIT_MAX = 50


def _row_dict(row: Any) -> dict[str, Any]:
    payload = asdict(row)
    content = payload.get("content")
    if isinstance(content, str):
        try:
            payload["content"] = json.loads(content)
        except (TypeError, ValueError):
            pass
    return payload


def _neighbor_page(
    graph_id: str,
    node_id: str,
    rows: list[tuple[Any, Any]],
    offset: int,
    limit: int,
    total: int,
) -> dict[str, Any]:
    more = offset + len(rows) < total
    return {
        "graph_id": graph_id,
        "node_id": node_id,
        "neighbors": [
            {"edge": _row_dict(edge), "neighbor": _row_dict(neighbor)}
            for edge, neighbor in rows
        ],
        "offset": offset,
        "limit": limit,
        "total": total,
        "shown": len(rows),
        "more": more,
        "next_cursor": str(offset + len(rows)) if more else None,
    }


@router.get("/{graph_id}/runs")
async def get_graph_runs(
    graph_id: str,
    request: Request,
    run_key: str = Query(..., min_length=1, max_length=_RUN_KEY_MAX),
    limit: int = Query(20, ge=1, le=_RUNS_LIMIT_MAX),
    cursor: str | None = Query(None, max_length=CURSOR_MAX),
) -> dict[str, Any]:
    """Current ``r4:Run`` rows with exactly this ``r4:runKey``."""
    if not run_key.strip():
        _bad_request("run_key must be non-empty text")
    scope = _readable_scope(request, graph_id)
    pool = await _knowledge_pool(request)
    query = FindQuery(
        class_name="r4:Run",
        where=(Predicate("r4:runKey", "eq", run_key),),
    )
    try:
        async with bounded_read(pool) as conn:
            plan = compile_find(await typing_context(conn, scope), scope, query)
            offset = decode_cursor(cursor, plan.digest)
            found = await run_find(conn, plan, offset=offset, limit=limit)
    except (FindError, CursorError) as exc:
        _bad_request(str(exc), exc)
    except QueryCanceledError as exc:
        _timed_out(exc)
    return find_page(plan, scope, found, offset=offset, limit=limit)


@router.get("/{graph_id}/neighbors")
async def get_graph_neighbors(
    graph_id: str,
    request: Request,
    node_id: str = Query(..., min_length=1),
    rel: str | None = Query(None),
    node_type: str | None = Query(None),
    direction: str = Query("both", pattern="^(outgoing|incoming|both)$"),
    collapse: str = Query("edge"),
    offset: int = Query(0, ge=0),
    limit: int = Query(
        _GRAPH_NEIGHBORS_MAX_LIMIT, ge=0, le=_GRAPH_NEIGHBORS_MAX_LIMIT
    ),
) -> dict[str, Any]:
    """Return one bounded page of incident edges and their neighbor nodes."""
    if collapse not in {"edge", "neighbor"}:
        _bad_request("collapse must be 'edge' or 'neighbor'")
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

    pool = await _knowledge_pool(request)
    store = _knowledge_store(pool, read_scope(request))
    try:
        async with bounded_read(pool) as conn:
            bound, pinned = _pin(store, conn)
            try:
                rows = await bound.list_graph_neighbors(
                    project_id=graph.project_id or scope.project_id or "",
                    graph_id=graph.graph_id,
                    node_id=node_id,
                    relation=rel,
                    node_type=node_type,
                    direction=direction,
                    limit=limit,
                    offset=offset,
                    collapse=collapse,
                )
                total = await bound.count_graph_neighbors(
                    project_id=graph.project_id or scope.project_id or "",
                    graph_id=graph.graph_id,
                    node_id=node_id,
                    relation=rel,
                    node_type=node_type,
                    direction=direction,
                    collapse=collapse,
                )
            finally:
                pinned.release()
    except QueryCanceledError as exc:
        _timed_out(exc)
    return _neighbor_page(graph.graph_id, node_id, rows, offset, limit, total)


@router.get("/{graph_id}/slice")
async def get_graph_slice(
    graph_id: str,
    request: Request,
    roots: list[str] = Query(...),
    max_depth: int = Query(SLICE_DEPTH_MAX),
    direction: str = Query("both"),
    rels: list[str] | None = Query(None),
    cursor: str | None = Query(None),
    limit: int = Query(32),
) -> dict[str, Any]:
    """A deterministic, bounded graph slice (``kg_slice``).

    Selection and cursor validation stays in ``bounded_slice`` so invalid
    selections use the knowledge API's typed bad-request response.
    """
    scope = _readable_scope(request, graph_id)
    pool = await _knowledge_pool(request)
    try:
        result = await bounded_slice(
            pool,
            scope,
            roots,
            max_depth=max_depth,
            direction=direction,
            rels=rels,
            cursor=cursor,
            limit=limit,
        )
    except (SliceError, CursorError) as exc:
        _bad_request(str(exc), exc)
    except QueryCanceledError as exc:
        _timed_out(exc)
    return result.as_dict()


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
