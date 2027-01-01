"""Agent graph reads ``find``, ``node`` and ``path`` (ADR-085 D-1).

Four read-only routes under the graphs router, one bounded database read
each:

- ``POST /umrs/knowledge/graphs/{g}/find``: typed rows by class, attribute
  comparisons, a related node, columns and a sort (3 KB);
- ``GET  /umrs/knowledge/graphs/{g}/nodes/{id}``: one node with grouped
  edges and at most three evidence fragments (2.5 KB);
- ``GET  /umrs/knowledge/graphs/{g}/nodes/{id}/evidence``: bounded current
  and superseded claim history for one readable claim node (24 KB);
- ``GET  /umrs/knowledge/graphs/{g}/path``: up to three shortest paths
  between two nodes, at most four hops (1.5 KB).

Shared rules. The caller is identified before the graph is looked at (an
anonymous caller in strict mode gets 401 whether or not the graph exists).
A graph the caller cannot read answers exactly as an unknown one, like the
other routes of this router: ``knowledgegraphs.not_found``. A node of
another graph is a 404 with the same text as an unknown id, from the same
statement. Nothing here writes: the read runs in a READ ONLY transaction
with a 1.5 s statement timeout, and no default graph is created. Answers
are JSON; the KGL line format stays a client rendering.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal, NoReturn

from asyncpg.exceptions import QueryCanceledError
from fastapi import APIRouter, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

from ..knowledge.agent_evidence import (
    HISTORY_LIMIT_MAX,
    claim_history_page,
    read_claim_history,
)
from ..knowledge.agent_find import (
    COLS_MAX,
    LIMIT_MAX,
    WHERE_MAX,
    FindError,
    FindQuery,
    GraphScope,
    Predicate,
    Related,
    bounded_read,
    compile_find,
    find_page,
    run_find,
    typing_context,
    validate_near,
)
from ..knowledge.agent_node import RELS_MAX, fetch_edges, fetch_node, node_page, stated
from ..knowledge.agent_path import DEPTH_MAX, path_page, shortest_paths
from ..knowledge.agent_text import CURSOR_MAX, OFFSET_MAX, CursorError, decode_cursor
from ..knowledge.graph_registry import graph_id_is_default
from ._access import graph_read_allowed
from ._scope_identity import get_caller_scope
from .knowledge_graphs import _knowledge_pool, _registry, review_scope
from .scope_tokens import read_scope
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/knowledge/graphs", tags=["knowledge-graphs"])

_ID_MAX = 256
_NODE_MISSING = "Node not found in this graph"
_TIMEOUT = "Graph read exceeded its time limit; narrow the request"


class WhereTerm(BaseModel):
    """One attribute comparison. ``name`` is accepted for ``op``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    attribute: str = Field(min_length=1, max_length=200)
    op: Literal["eq", "ne", "lt", "le", "gt", "ge", "in", "exists", "prefix"] = Field(
        "eq", alias="name"
    )
    value: Any = None


class RelatedTerm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node: str = Field(min_length=1, max_length=_ID_MAX)
    rel: str | None = Field(None, min_length=1, max_length=200)
    direction: Literal["outgoing", "incoming", "both"] = "both"


class NearBBox(BaseModel):
    """A requested rectangle, expressed as an origin and positive dimensions."""

    model_config = ConfigDict(extra="forbid")

    x: StrictInt | StrictFloat
    y: StrictInt | StrictFloat
    width: StrictInt | StrictFloat
    height: StrictInt | StrictFloat


class NearTerm(BaseModel):
    """Optional time and/or geometry overlap bounds for a typed find."""

    model_config = ConfigDict(extra="forbid")

    time_start_s: StrictInt | StrictFloat | None = None
    time_end_s: StrictInt | StrictFloat | None = None
    bbox: NearBBox | None = None


class FindBody(BaseModel):
    """The ``kg_find`` request. Unknown fields are refused."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    class_name: str | None = Field(None, alias="class", min_length=1, max_length=200)
    node_type: str | None = Field(None, min_length=1, max_length=40)
    status: Literal["proposed", "established"] | None = None
    q: str | None = Field(None, min_length=1, max_length=200)
    where: list[WhereTerm] = Field(default_factory=list, max_length=WHERE_MAX)
    related: RelatedTerm | None = None
    near: NearTerm | None = None
    cols: list[str] = Field(default_factory=list, max_length=COLS_MAX)
    sort: str | None = Field(None, min_length=1, max_length=201)
    limit: int = Field(20, ge=1, le=LIMIT_MAX)
    cursor: str | None = Field(None, max_length=CURSOR_MAX)
    include_invalidated: bool = False


def _bad_request(message: str, cause: Exception | None = None) -> NoReturn:
    raise_typed(PlatformError.knowledgegraphs("bad_request", message), cause=cause)


def _readable_scope(request: Request, identifier: str) -> GraphScope:
    """The rows of one graph the caller may read, or the typed 404.

    The caller's identity is resolved first, so an anonymous or forged
    caller is refused (401) before any graph is looked up.
    """
    scope = get_caller_scope(request)
    graph = _registry(request).resolve_graph(identifier)
    if graph is None or not graph_read_allowed(
        request,
        graph_id=graph.graph_id,
        kind=graph.kind,
        project_id=graph.project_id,
        owner_id=graph.owner_id,
        stored_access=graph.access,
        scope=scope,
    ):
        raise_typed(PlatformError.knowledgegraphs("not_found", "Graph not found"))
    project_id = graph.project_id or scope.project_id or ""
    return GraphScope(
        project_id=project_id,
        graph_id=graph.graph_id,
        legacy=bool(project_id) and graph_id_is_default(graph.graph_id, project_id),
        reads=read_scope(request),
    )


def _review(request: Request, scope: GraphScope) -> GraphScope:
    """``scope`` as a reviewer of the graph reads it, or the node's 404."""
    reads = review_scope(request, scope.graph_id, scope.project_id)
    if reads is None:
        raise_typed(PlatformError.knowledgegraphs("not_found", _NODE_MISSING))
    return replace(scope, reads=reads)


def _timed_out(exc: Exception) -> NoReturn:
    """The typed 503 for a statement the database cancelled at the timeout."""
    raise_typed(PlatformError.knowledgegraphs("unavailable", _TIMEOUT), cause=exc)


def _find_query(body: FindBody) -> FindQuery:
    related = body.related
    return FindQuery(
        class_name=body.class_name,
        node_type=body.node_type,
        status=body.status,
        q=body.q,
        where=tuple(Predicate(w.attribute, w.op, w.value) for w in body.where),
        related=None
        if related is None
        else Related(related.node, related.rel, related.direction),
        near=None if body.near is None else body.near.model_dump(exclude_none=True),
        cols=tuple(body.cols),
        sort=body.sort,
        include_invalidated=body.include_invalidated,
    )


async def _find(pool: Any, scope: GraphScope, body: FindBody) -> dict[str, Any]:
    query = _find_query(body)
    validate_near(query.near)
    async with bounded_read(pool) as conn:
        plan = compile_find(await typing_context(conn, scope), scope, query)
        offset = decode_cursor(body.cursor, plan.digest)
        found = await run_find(conn, plan, offset=offset, limit=body.limit)
    return find_page(plan, scope, found, offset=offset, limit=body.limit)


@router.post("/{graph_id}/find")
async def find_graph_nodes(
    graph_id: str, body: FindBody, request: Request
) -> dict[str, Any]:
    """Typed rows of one graph (``kg_find``): a read, never a write."""
    scope = _readable_scope(request, graph_id)
    if body.include_invalidated:
        scope = _review(request, scope)
    pool = await _knowledge_pool(request)
    try:
        return await _find(pool, scope, body)
    except (FindError, CursorError) as exc:
        _bad_request(str(exc), exc)
    except QueryCanceledError as exc:
        _timed_out(exc)


def _rels(raw: str | None) -> list[str] | None:
    """The comma-separated relation filter, or None for every relation."""
    if raw is None:
        return None
    names = [name.strip() for name in raw.split(",") if name.strip()]
    if not names or len(names) > RELS_MAX:
        _bad_request(f"rels takes 1 to {RELS_MAX} relation names")
    return names


async def _node(
    pool: Any, scope: GraphScope, node_id: str, rels: list[str] | None, review: bool
) -> dict[str, Any] | None:
    async with bounded_read(pool) as conn:
        row = await fetch_node(conn, scope, node_id)
        if row is None:
            return None
        edges = await fetch_edges(conn, scope, node_id, rels)
        ctx = await typing_context(conn, scope)
    page = node_page(scope, row, edges, ctx)
    return {**page, "statement": stated(row)} if review else page


@router.get("/{graph_id}/nodes/{node_id}")
async def get_graph_node(
    graph_id: str,
    request: Request,
    node_id: str = Path(..., min_length=1, max_length=_ID_MAX),
    rels: str | None = Query(None, max_length=1000),
    review: bool = Query(False, description="Open a proposal of any scope to review it"),
) -> dict[str, Any]:
    """One node with class, tier, attributes, grouped edges and evidence.
    ``review`` opens what the review inbox lists, for a person who may
    establish it (:func:`review_scope`), with the whole ``statement`` of a
    finding: the inbox shows only its start."""
    scope = _readable_scope(request, graph_id)
    if review:
        scope = _review(request, scope)
    selected = _rels(rels)
    pool = await _knowledge_pool(request)
    try:
        page = await _node(pool, scope, node_id, selected, review)
    except QueryCanceledError as exc:
        _timed_out(exc)
    if page is None:
        raise_typed(PlatformError.knowledgegraphs("not_found", _NODE_MISSING))
    return page


@router.get("/{graph_id}/nodes/{node_id}/evidence")
async def get_graph_node_evidence(
    graph_id: str,
    request: Request,
    node_id: str = Path(..., min_length=1, max_length=_ID_MAX),
    offset: int = Query(0, ge=0, le=OFFSET_MAX),
    limit: int = Query(20, ge=1, le=HISTORY_LIMIT_MAX),
) -> dict[str, Any]:
    """Current and superseded claims for one readable claim node."""
    scope = _readable_scope(request, graph_id)
    pool = await _knowledge_pool(request)
    try:
        async with bounded_read(pool) as conn:
            rows = await read_claim_history(
                conn, scope, node_id, offset=offset, limit=limit
            )
    except QueryCanceledError as exc:
        _timed_out(exc)
    if rows is None:
        raise_typed(PlatformError.knowledgegraphs("not_found", _NODE_MISSING))
    page = claim_history_page(scope, node_id, rows, offset=offset, limit=limit)
    next_offset = page.pop("next_offset")
    page["next_cursor"] = str(next_offset) if next_offset is not None else None
    return page


@router.get("/{graph_id}/path")
async def get_graph_path(
    graph_id: str,
    request: Request,
    a: str = Query(..., min_length=1, max_length=_ID_MAX),
    b: str = Query(..., min_length=1, max_length=_ID_MAX),
    max_depth: int = Query(DEPTH_MAX, ge=0, le=DEPTH_MAX),
    direction: str = Query("both", pattern="^(outgoing|incoming|both)$"),
    rels: str | None = Query(None, max_length=1000),
) -> dict[str, Any]:
    """Up to three shortest paths from ``a`` to ``b`` (``kg_path``)."""
    scope = _readable_scope(request, graph_id)
    selected = _rels(rels)
    pool = await _knowledge_pool(request)
    try:
        async with bounded_read(pool) as conn:
            result = await shortest_paths(
                conn,
                scope,
                a,
                b,
                max_depth=max_depth,
                direction=direction,
                rels=selected,
            )
    except QueryCanceledError as exc:
        _timed_out(exc)
    if result.missing:
        raise_typed(PlatformError.knowledgegraphs("not_found", _NODE_MISSING))
    return path_page(scope, a, b, max_depth, result)
