"""UMRS API routes for the knowledge graph registry (multi-graph Phase 1/3).

Routes (mounted under the gateway ``/gw/knowledge/`` prefix — no nginx edits):

  GET   /umrs/knowledge/graphs            — list (project/status filters, archive-aware)
  POST  /umrs/knowledge/graphs            — create a named graph
  GET   /umrs/knowledge/graphs/{graph_id} — graph detail
  PATCH /umrs/knowledge/graphs/{graph_id} — metadata update / archive (no hard delete)
  GET   /umrs/knowledge/graphs/{graph_id}/proposed — proposed rows awaiting review (K1.5)

Backward compatibility: listing with a ``project_id`` the caller may write
materializes that project's deterministic default graph first (H-1,
2026-10-17: never for another project), so existing projects appear
automatically.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from umrs.knowledge.store import KnowledgeStore

from umrs.knowledge.access_scope import (
    CallerScope,
    graph_readable,
    graph_writable,
    project_writable,
)
from umrs.knowledge.agent_find import STATEMENT_TIMEOUT_MS
from umrs.knowledge.graph_registry import (
    GRAPH_STATUSES,
    GraphAccessChanged,
    GraphRegistryStore,
    graph_id_is_default,
)
from umrs.scopes.visibility import EVERY_ROW, ReadScope

from ._access import (
    catalog_graph_ids,
    checked_access,
    grants_for_graph,
    graph_access_admits,
    graph_meta_readable,
    resource_caller,
)
from ._access import graph_read_allowed as _graph_read_allowed
from ._knowledge_mutation_guard import (
    AGENT_ACTOR,
    enforce_registry_write_authorization,
    request_actor,
)
from ._scope_identity import get_caller_scope
from ._share_gate import (
    ShareTarget,
    effective_readers,
    enforce_share_gate,
    project_tier,
    raise_access_changed,
)
from .jobs import CallerIdentity, get_caller_identity
from .scope_tokens import read_scope
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/knowledge/graphs", tags=["knowledge-graphs"])


def _registry(request: Request) -> GraphRegistryStore:
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        raise_typed(
            PlatformError.knowledgegraphs("unavailable", "Database unavailable")
        )
    return GraphRegistryStore(pool)


def _shared_read_admits(request: Request, graph: Any, scope: CallerScope) -> bool:
    """ADR-080: does the row's access list admit this caller (beyond the tier
    ladder)? Circle membership resolves lazily against the request pool; a
    circle of the graph's own project, or any circle on a graph without a
    project, admits only an insider of the circle's project (KN-S4b)."""
    caller = resource_caller(
        request,
        user_id=scope.user_id,
        project_id=scope.project_id,
        is_admin=scope.is_admin,
    )
    return graph_access_admits(
        request, project_id=graph.project_id, stored_access=graph.access, caller=caller
    )


def _stored_project(
    kind: str | None, project_id: str | None, scope: CallerScope
) -> str | None:
    """The project a new graph is stored under.

    Owner-only graphs are not project-bound and system graphs stay global.
    Any other graph created without a project gets the caller's project, the
    one create_graph's write check admitted. Persisting NULL left a graph no
    non-admin could ever update, archive or decide proposals on, its creator
    included (2026-10-09).
    """
    kind_reduced = (kind or "").strip().lower()
    if kind_reduced in ("user", "personal"):
        return None
    if project_id is None and kind_reduced != "system":
        return scope.project_id or None
    return project_id


class AccessUpdate(BaseModel):
    """ADR-080 access list update (validated against the canonical grammar)."""

    access: list[str] = Field(
        default_factory=list,
        description=(
            "user:<id> | project:<id> | circle:<proj>/<id> | system; [] = tier ladder only"
        ),
    )


def _base_graph_list(
    registry: GraphRegistryStore,
    *,
    project_id: str | None,
    status: str | None,
    q: str | None,
    limit: int,
) -> list[Any]:
    """The tier-ladder listing (the caller materializes its default graph)."""
    if q:
        graphs = registry.search_graphs(q, project_id=project_id, limit=limit)
        if status:
            graphs = [g for g in graphs if g.status == status]
        return graphs
    return registry.list_graphs(project_id=project_id, status=status, limit=limit)


class CreateGraphRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    project_id: str | None = None
    kind: str = "research"
    ontology_id: str | None = None
    ontology_version: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)


class UpdateGraphRequest(BaseModel):
    description: str | None = None
    kind: str | None = None
    ontology_id: str | None = None
    ontology_version: str | None = None
    status: str | None = Field(default=None, description="Lifecycle: active | archived")


@router.get("")
async def list_graphs(
    request: Request,
    project_id: str | None = Query(None),
    status: str | None = Query("active"),
    q: str | None = Query(None, description="Name/description search"),
    limit: int = Query(200, ge=1, le=1000),
) -> dict[str, Any]:
    """List registered knowledge graphs with optional filters.

    When ``project_id`` names a project the caller may write, its default
    graph is materialized first so legacy projects are listed without any
    manual migration. That write ran before the scope check, for any named
    project (H-1, 2026-10-17); it now follows a passing check.
    """
    scope = get_caller_scope(request)
    registry = _registry(request)
    if project_id and project_writable(project_id, scope):
        registry.ensure_default_graph(project_id)
    graphs = _base_graph_list(
        registry, project_id=project_id, status=status, q=q, limit=limit
    )
    visible = [
        g
        for g in graphs
        if graph_readable(
            kind=g.kind, project_id=g.project_id, owner_id=g.owner_id, caller=scope
        )
    ]
    seen = {g.graph_id for g in visible}
    visible.extend(
        _shared_visible_graphs(request, registry, status=status, scope=scope, seen=seen)
    )
    return {"graphs": [g.to_dict() for g in visible], "total": len(visible)}


def _shared_visible_graphs(
    request: Request,
    registry: GraphRegistryStore,
    *,
    status: str | None,
    scope: CallerScope,
    seen: set[str],
) -> list[Any]:
    """ADR-080 rows outside the caller's tier whose access admits them."""
    out: list[Any] = []
    for shared in registry.list_shared_graphs(status=status):
        if shared.graph_id in seen:
            continue
        if _shared_read_admits(request, shared, scope):
            out.append(shared)
            seen.add(shared.graph_id)
    out.extend(
        _catalog_visible_graphs(
            request, registry, status=status, scope=scope, seen=seen
        )
    )
    return out


def _catalog_visible_graphs(
    request: Request,
    registry: GraphRegistryStore,
    *,
    status: str | None,
    scope: CallerScope,
    seen: set[str],
) -> list[Any]:
    """Graphs a shared Scientific Catalog lets the caller read (ADR-118 D-3)."""
    caller = resource_caller(
        request,
        user_id=scope.user_id,
        project_id=scope.project_id,
        is_admin=scope.is_admin,
    )
    ids = sorted(catalog_graph_ids(request, caller) - seen)
    if not ids:
        return []
    graphs = registry.list_graphs_by_id(ids, status=status)
    return [g for g in graphs if graph_meta_readable(request, g, scope)]


@router.post("", status_code=201)
async def create_graph(
    body: CreateGraphRequest,
    request: Request,
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Create a named, independent knowledge graph.

    Three-tier boundary: system graphs are admin-only; user/personal graphs
    are normalized to the caller's personal namespace; project-like graphs
    require the caller to belong to the target project.
    """
    enforce_registry_write_authorization(request)
    registry = _registry(request)
    scope = CallerScope(
        user_id=identity.user_id or "",
        project_id=identity.project_id or "",
        is_admin=identity.is_admin,
    )
    project_id = body.project_id
    if not graph_writable(
        kind=body.kind,
        project_id=project_id if project_id is not None else scope.project_id,
        owner_id=scope.user_id,
        caller=scope,
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "scope_denied",
                "message": (
                    f"Cannot create a '{body.kind}' graph in this namespace — "
                    "system graphs are admin-only, project graphs require "
                    "project membership, personal graphs are owner-only."
                ),
            },
        )
    project_id = _stored_project(body.kind, project_id, scope)
    ontology_version = _checked_ontology_version(
        request, body.ontology_id, body.ontology_version, project_id
    )
    graph = registry.create_graph(
        body.name,
        description=body.description,
        owner_id=identity.user_id or "",
        project_id=project_id,
        kind=body.kind,
        ontology_id=body.ontology_id,
        ontology_version=ontology_version,
        provenance=body.provenance,
    )
    return graph.to_dict()


def _checked_ontology_version(
    request: Request,
    ontology_id: str | None,
    version: str | None,
    project_id: str | None,
) -> str | None:
    """The ontology version to store for a graph binding (ADR-116 D-5).

    The coordinate must be built in or registered live (400
    ``ontology.not_found``); an id without a version pins the latest live
    version. A version without an id is 400 ``ontology.invalid``.
    """
    from . import knowledge_ontologies as ontology_api

    if not ontology_id:
        if version:
            ontology_api.ontology_error(
                "invalid", "ontology_version needs an ontology_id"
            )
        return version
    return ontology_api.pinned_ontology_version(
        request, ontology_id, version, project_id
    )


def _patched_ontology(
    request: Request, body: UpdateGraphRequest, existing: Any
) -> tuple[str | None, str | None]:
    """(ontology_id, ontology_version) a PATCH writes; (None, None) = unchanged.

    ``ontology_id: ""`` unbinds the graph (back to the default vocabulary).
    """
    ontology_id = body.ontology_id
    if ontology_id is None and body.ontology_version is not None:
        ontology_id = existing.ontology_id or None
    if ontology_id is None:
        _checked_ontology_version(request, None, body.ontology_version, None)
        return None, None
    if ontology_id == "":
        return "", ""
    version = _checked_ontology_version(
        request, ontology_id, body.ontology_version, existing.project_id
    )
    return ontology_id, version


@router.get("/{graph_id}")
async def get_graph(graph_id: str, request: Request) -> dict[str, Any]:
    """Fetch one graph by id (or resolve by exact name)."""
    registry = _registry(request)
    graph = registry.resolve_graph(graph_id)
    scope = get_caller_scope(request)
    if graph is None or not _graph_read_allowed(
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
    payload = graph.to_dict()
    # ADR-049 B-part-2: traversal surfaces carry the resolved ontology
    # (registry-first); unresolvable references named, never smudged.
    payload["ontology"] = _resolved_ontology_block(request, payload)
    return payload


def _resolved_ontology_block(request: Request, meta: dict[str, Any]) -> dict[str, Any]:
    """Registry-first ontology block for one graph meta (ADR-049 B-part-2).

    Shares the knowledge-query payload shape
    ({graph_id, ontology} | {graph_id, ontology_error}) so consumers have
    ONE language across query and traversal surfaces.
    """
    from .knowledge_query import _ontology_blocks_for

    pool = getattr(request.app.state, "umrs_db_pool", None)
    blocks = _ontology_blocks_for([meta], pool)
    if blocks:
        return blocks[0]
    return {"graph_id": meta.get("graph_id", "?"), "ontology_error": "unresolved"}


def _readable_graph(request: Request, identifier: str) -> Any:
    """Resolve a graph exactly as the content route and apply its read gate."""
    graph = _registry(request).resolve_graph(identifier)
    scope = get_caller_scope(request)
    if graph is None or not _graph_read_allowed(
        request,
        graph_id=graph.graph_id,
        kind=graph.kind,
        project_id=graph.project_id,
        owner_id=graph.owner_id,
        stored_access=graph.access,
        scope=scope,
    ):
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Graph {identifier} not found")
        )
    return graph


_SCHEMA_CAP_BYTES = 2048
_SCHEMA_GROUP_LIMIT = 32


def _schema_json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _schema_map(value: Any, *, truncated: list[bool] | None = None) -> dict[str, int]:
    """Normalize one aggregate JSON object without letting it grow unbounded."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return {}
    if not isinstance(value, Mapping):
        return {}
    items = list(value.items())
    if len(items) > _SCHEMA_GROUP_LIMIT and truncated is not None:
        truncated[0] = True
    return {str(key): int(number) for key, number in items[:_SCHEMA_GROUP_LIMIT]}


def _schema_nested_map(
    value: Any, *, truncated: list[bool] | None = None
) -> dict[str, dict[str, int]]:
    """Normalize bounded per-class/per-relation tier aggregates."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return {}
    if not isinstance(value, Mapping):
        return {}
    items = list(value.items())
    if len(items) > _SCHEMA_GROUP_LIMIT and truncated is not None:
        truncated[0] = True
    return {
        str(key): _schema_map(number, truncated=truncated)
        for key, number in items[:_SCHEMA_GROUP_LIMIT]
    }


def _empty_schema_summary() -> dict[str, Any]:
    return {
        "node_count": 0,
        "edge_count": 0,
        "class_counts": {},
        "relation_counts": {},
        "class_tiers": {},
        "relation_tiers": {},
        "node_tiers": {},
        "edge_tiers": {},
        "attribute_counts": {},
        "time_bases": {},
        "missing_required": 0,
        "gap_count": 0,
        "mode": "warn",
        "truncated": False,
        "graph_version": 0,
    }


def _schema_summary(request: Request, graph: Any) -> dict[str, Any]:
    """Read bounded aggregates; no graph rows or graph content leave the store."""
    from psycopg2.extras import RealDictCursor

    legacy = bool(graph.project_id and graph_id_is_default(graph.graph_id, graph.project_id))
    reads = read_scope(request)
    node_visible, node_params = reads.rows()
    edge_visible, edge_params = reads.edges()
    scope = "(graph_id = %s OR (%s AND graph_id = '' AND project_id = %s))"
    sql = f"""
        WITH node_scope AS (
            SELECT node_id, node_class, node_type, status, attrs,
                   created_at, updated_at, invalidated_at
            FROM knowledge_nodes
            WHERE {scope} AND {node_visible} AND invalidated_at IS NULL
        ), edge_scope AS (
            SELECT relation_class, relation_type, status
            FROM knowledge_edges
            WHERE {scope} AND {edge_visible} AND invalidated_at IS NULL
        ), class_counts AS (
            SELECT COALESCE(NULLIF(node_class, ''), node_type) AS name, COUNT(*)::int AS n
            FROM node_scope GROUP BY 1 ORDER BY 1 LIMIT %s
        ), relation_counts AS (
            SELECT COALESCE(NULLIF(relation_class, ''), relation_type) AS name, COUNT(*)::int AS n
            FROM edge_scope GROUP BY 1 ORDER BY 1 LIMIT %s
        ), class_tier_groups AS (
            SELECT COALESCE(NULLIF(node_class, ''), node_type) AS class_name,
                   COALESCE(NULLIF(status, ''), 'unknown') AS tier, COUNT(*)::int AS n,
                   COUNT(*) OVER () AS total_groups
            FROM node_scope GROUP BY 1, 2
        ), class_tiers AS (
            SELECT class_name, tier, n FROM class_tier_groups ORDER BY 1, 2 LIMIT %s
        ), relation_tier_groups AS (
            SELECT COALESCE(NULLIF(relation_class, ''), relation_type) AS relation_name,
                   COALESCE(NULLIF(status, ''), 'unknown') AS tier, COUNT(*)::int AS n,
                   COUNT(*) OVER () AS total_groups
            FROM edge_scope GROUP BY 1, 2
        ), relation_tiers AS (
            SELECT relation_name, tier, n FROM relation_tier_groups ORDER BY 1, 2 LIMIT %s
        ), node_tiers AS (
            SELECT COALESCE(NULLIF(status, ''), 'unknown') AS name, COUNT(*)::int AS n
            FROM node_scope GROUP BY 1 ORDER BY 1 LIMIT %s
        ), edge_tiers AS (
            SELECT COALESCE(NULLIF(status, ''), 'unknown') AS name, COUNT(*)::int AS n
            FROM edge_scope GROUP BY 1 ORDER BY 1 LIMIT %s
        ), attribute_counts AS (
            SELECT key AS name, COUNT(*)::int AS n
            FROM node_scope AS n
            CROSS JOIN LATERAL jsonb_object_keys(COALESCE(n.attrs, '{{}}'::jsonb)) AS key
            GROUP BY key ORDER BY key LIMIT %s
        ), time_bases AS (
            SELECT name, n FROM (
                SELECT 'created_at'::text AS name, COUNT(created_at)::int AS n FROM node_scope
                UNION ALL SELECT 'updated_at', COUNT(updated_at)::int FROM node_scope
                UNION ALL SELECT 'invalidated_at', COUNT(invalidated_at)::int FROM node_scope
                UNION ALL
                SELECT key, COUNT(*)::int
                FROM node_scope AS n
                CROSS JOIN LATERAL jsonb_object_keys(COALESCE(n.attrs, '{{}}'::jsonb)) AS key
                JOIN knowledge_terms AS t ON t.term_id = key
                WHERE t.kind = 'attribute' AND t.datatype IN ('date', 'datetime', 'interval')
                GROUP BY key
            ) AS all_time_bases ORDER BY name LIMIT %s
        ), missing_required AS (
            SELECT COALESCE(SUM(required.missing), 0)::int AS n
            FROM node_scope AS n
            CROSS JOIN LATERAL (
                SELECT COUNT(*)::int AS missing
                FROM knowledge_terms AS t
                WHERE t.kind = 'attribute' AND t.status = 'active'
                  AND (n.node_class = ANY(t.required_on)
                       OR EXISTS (SELECT 1 FROM knowledge_term_closure AS c
                                  WHERE c.descendant = n.node_class
                                    AND c.ancestor = ANY(t.required_on)))
                  AND NOT (COALESCE(n.attrs, '{{}}'::jsonb) ? t.term_id)
            ) AS required
        )
        SELECT (SELECT COUNT(*)::int FROM node_scope) AS node_count,
               (SELECT COUNT(*)::int FROM edge_scope) AS edge_count,
               (SELECT COALESCE(jsonb_object_agg(name, n), '{{}}'::jsonb) FROM class_counts) AS class_counts,
               (SELECT COALESCE(jsonb_object_agg(name, n), '{{}}'::jsonb) FROM relation_counts) AS relation_counts,
               (SELECT COALESCE(jsonb_object_agg(class_name, tiers), '{{}}'::jsonb)
                FROM (SELECT class_name, jsonb_object_agg(tier, n) AS tiers
                      FROM class_tiers GROUP BY class_name) AS grouped) AS class_tiers,
               (SELECT COALESCE(jsonb_object_agg(relation_name, tiers), '{{}}'::jsonb)
                FROM (SELECT relation_name, jsonb_object_agg(tier, n) AS tiers
                      FROM relation_tiers GROUP BY relation_name) AS grouped) AS relation_tiers,
               (SELECT COALESCE(bool_or(total_groups > %s), false)
                FROM class_tier_groups) AS class_tiers_truncated,
               (SELECT COALESCE(bool_or(total_groups > %s), false)
                FROM relation_tier_groups) AS relation_tiers_truncated,
               (SELECT COALESCE(jsonb_object_agg(name, n), '{{}}'::jsonb) FROM node_tiers) AS node_tiers,
               (SELECT COALESCE(jsonb_object_agg(name, n), '{{}}'::jsonb) FROM edge_tiers) AS edge_tiers,
               (SELECT COALESCE(jsonb_object_agg(name, n), '{{}}'::jsonb) FROM attribute_counts) AS attribute_counts,
               (SELECT COALESCE(jsonb_object_agg(name, n), '{{}}'::jsonb) FROM time_bases) AS time_bases,
               (SELECT n FROM missing_required) AS missing_required,
               (SELECT COUNT(*)::int FROM knowledge_vocab_gaps WHERE graph_id = %s) AS gap_count,
               (SELECT ontology_mode FROM knowledge_graphs WHERE graph_id = %s) AS mode,
               (SELECT graph_version FROM knowledge_graphs WHERE graph_id = %s) AS graph_version
    """
    params = (
        graph.graph_id, legacy, graph.project_id, *node_params,
        graph.graph_id, legacy, graph.project_id, *edge_params,
        *([_SCHEMA_GROUP_LIMIT + 1] * 8),
        _SCHEMA_GROUP_LIMIT + 1, _SCHEMA_GROUP_LIMIT + 1,
        graph.graph_id, graph.graph_id, graph.graph_id,
    )
    row = _pool_fetch(request, sql, params, many=False, cursor_factory=RealDictCursor)
    if not row:
        raise_typed(PlatformError.knowledgegraphs("unavailable", "Knowledge store unavailable"))
    return _schema_summary_from_row(row)


def _schema_summary_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    summary = _empty_schema_summary()
    truncated = [False]
    for key in ("node_count", "edge_count", "missing_required", "gap_count"):
        summary[key] = int(row.get(key) or 0)
    for key in ("class_counts", "relation_counts", "node_tiers", "edge_tiers", "attribute_counts", "time_bases"):
        summary[key] = _schema_map(row.get(key), truncated=truncated)
    for key in ("class_tiers", "relation_tiers"):
        summary[key] = _schema_nested_map(row.get(key), truncated=truncated)
    truncated[0] = truncated[0] or any(
        bool(row.get(key)) for key in ("class_tiers_truncated", "relation_tiers_truncated")
    )
    summary["truncated"] = truncated[0]
    summary["mode"] = str(row.get("mode") or "warn")
    summary["graph_version"] = int(row.get("graph_version") or 0)
    return summary


def _trim_schema_map(result: dict[str, Any], key: str) -> None:
    """Drop tail entries from one map until the whole document fits."""
    while result[key] and _schema_json_size(result) > _SCHEMA_CAP_BYTES:
        result[key].popitem()


def _cap_schema_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep the schema within ADR-085's 2 KB budget, marking every cut."""
    result = dict(payload)
    result["truncated"] = False
    if _schema_json_size(result) <= _SCHEMA_CAP_BYTES:
        return result
    result["truncated"] = True
    for key in ("classes", "relations"):
        result[key] = {name: {"name": name} for name in payload[key]}
    for key in ("relations", "classes", "attributes", "time_bases", "relation_counts", "class_counts"):
        result[key] = dict(result[key])
        _trim_schema_map(result, key)
    if _schema_json_size(result) > _SCHEMA_CAP_BYTES:
        result["tiers"] = {"nodes": {}, "edges": {}}
    if _schema_json_size(result) > _SCHEMA_CAP_BYTES:
        for key in ("classes", "relations", "attributes", "time_bases", "class_counts", "relation_counts"):
            result[key] = {}
    return result


def _schema_payload(ontology: Any, summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Project ontology vocabulary and bounded live planning aggregates."""
    descriptions = dict(ontology.descriptions)
    aliases = dict(ontology.aliases)
    buckets = dict(ontology.class_buckets)
    signatures = {
        relation: {"domain": domain, "range": range_class}
        for relation, domain, range_class in ontology.relation_signatures
    }
    classes = {
        name: {
            "name": name,
            "description": descriptions.get(name, ""),
            "aliases": list(aliases.get(name, ())),
            "bucket": buckets.get(name),
            "abstract": name in ontology.abstract_types,
        }
        for name in sorted(ontology.entity_types)
    }
    relations = {
        name: {
            "name": name,
            "description": descriptions.get(name, ""),
            "aliases": list(aliases.get(name, ())),
            "transitive": name in ontology.transitive_relations,
            **signatures.get(name, {}),
        }
        for name in sorted(ontology.relation_types)
    }
    live = dict(summary or _empty_schema_summary())
    for name, item in classes.items():
        item["count"] = live["class_counts"].get(name, 0)
        item["tiers"] = live["class_tiers"].get(name, {})
    for name, item in relations.items():
        item["count"] = live["relation_counts"].get(name, 0)
        item["tiers"] = live["relation_tiers"].get(name, {})
    capped = _cap_schema_payload({
        "classes": classes,
        "relations": relations,
        "mode": live["mode"],
        "counts": {"nodes": live["node_count"], "edges": live["edge_count"]},
        "class_counts": live["class_counts"],
        "relation_counts": live["relation_counts"],
        "tiers": {"nodes": live["node_tiers"], "edges": live["edge_tiers"]},
        "attributes": live["attribute_counts"],
        "time_bases": live["time_bases"],
        "missing_required": live["missing_required"],
        "gap_count": live["gap_count"],
    })
    capped["truncated"] = capped["truncated"] or live.get("truncated", False)
    return capped


@router.get("/{graph_id}/schema")
async def get_graph_schema(graph_id: str, request: Request, response: Response) -> dict[str, Any]:
    """Return the resolved ontology and its bounded class/relation metadata."""
    from umrs.knowledge.ontology import ontology_for_graph

    from .knowledge_query import _ontology_registry_for

    graph = _readable_graph(request, graph_id)
    registry, conn = _ontology_registry_for(
        getattr(request.app.state, "umrs_db_pool", None)
    )
    try:
        ontology = ontology_for_graph(graph.to_dict(), registry=registry)
    except ValueError as exc:
        raise_typed(
            PlatformError.knowledgegraphs(
                "unavailable", f"Ontology for graph {graph_id} is unavailable"
            ),
            cause=exc,
        )
    finally:
        if conn is not None:
            request.app.state.umrs_db_pool.putconn(conn)
    summary = _schema_summary(request, graph)
    response.headers["ETag"] = f'"{summary["graph_version"]}"'
    return {
        "graph_id": graph.graph_id,
        "graph_version": summary["graph_version"],
        "ontology": ontology.to_dict(),
        "schema": _schema_payload(ontology, summary),
    }


def _claim_subject(content: Mapping[str, Any]) -> str:
    subject = content.get("subject", content.get("subject_id", ""))
    if isinstance(subject, Mapping):
        return str(subject.get("id") or subject.get("subject_id") or "")
    return str(subject or content.get("hypothesis_id") or "")


def _is_durable_finding(row: Mapping[str, Any], content: Mapping[str, Any]) -> bool:
    return row.get("node_type") == "entity" and {
        "hypothesis_id",
        "workflow_run_id",
        "durable_job_id",
        "simulated",
    }.issubset(content)


def _claim_kind(row: Mapping[str, Any], content: Mapping[str, Any]) -> str:
    if row.get("claim_kind") in {"finding", "hypothesis"}:
        return str(row["claim_kind"])
    if content.get("kind"):
        return str(content["kind"])
    if _is_durable_finding(row, content):
        return "finding"
    label = str(row.get("label") or "")
    for prefix, kind in (("finding:", "finding"), ("hypothesis:", "hypothesis")):
        if label.startswith(prefix):
            return kind
    return str(row.get("node_type") or "")


def _claim_valid(content: Mapping[str, Any]) -> bool:
    value = content.get("valid")
    if value is None:
        value = content.get("validity", True)
    if isinstance(value, Mapping):
        value = value.get("valid", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "invalid", "expired"}
    return bool(value)


def _claim_content(row: Mapping[str, Any]) -> Mapping[str, Any]:
    raw_content = row.get("content")
    if isinstance(raw_content, str):
        try:
            raw_content = json.loads(raw_content)
        except (TypeError, ValueError):
            raw_content = {}
    return raw_content if isinstance(raw_content, Mapping) else {}


def _claim_evidence(content: Mapping[str, Any]) -> Any:
    if "evidence" in content:
        return content["evidence"]
    if "evidence_refs" in content:
        return content["evidence_refs"]
    review = content.get("review")
    if isinstance(review, Mapping):
        return review.get("evidence_refs", [])
    return []


def _claim_from_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    content = _claim_content(row)
    kind = _claim_kind(row, content)
    if kind not in {"finding", "hypothesis"}:
        return None
    claim = {
        "claim_id": str(content.get("claim_id") or row.get("node_id") or ""),
        "node_id": str(row.get("node_id") or ""),
        "subject": _claim_subject(content),
        "status": str(content.get("status") or row.get("status") or "proposed"),
        "kind": kind,
        "valid": _claim_valid(content),
        "statement": content.get("statement", row.get("label") or ""),
        "evidence": _claim_evidence(content),
        "reason": content.get("reason", ""),
        "project_id": row.get("project_id"),
        "graph_id": row.get("graph_id"),
    }
    if "validity" in content:
        claim["validity"] = content["validity"]
    return claim


def _claim_matches(
    claim: Mapping[str, Any], *, subject: str | None, status: str | None, kind: str | None,
    valid: bool | None
) -> bool:
    if subject is not None and str(claim.get("subject") or "") != subject:
        return False
    if status is not None and claim.get("status") != status:
        return False
    if kind is not None and claim.get("kind") != kind:
        return False
    return valid is None or claim.get("valid") is valid


def _pool_fetch(
    request: Request,
    sql: str,
    params: tuple[Any, ...],
    *,
    many: bool,
    cursor_factory: Any = None,
    read_only: bool = False,
) -> Any:
    """Read through the request pool; callers decide how to fail closed."""
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None or not hasattr(pool, "getconn"):
        return None
    conn = None
    try:
        conn = pool.getconn()
        cur = (
            conn.cursor()
            if cursor_factory is None
            else conn.cursor(cursor_factory=cursor_factory)
        )
        if read_only:
            _prepare_claim_read(cur)
        cur.execute(sql, params)
        return cur.fetchall() if many else cur.fetchone()
    except Exception:  # unreadable is answered by the caller (fail closed)
        logger.debug("knowledge graph read failed", exc_info=True)
        return None
    finally:
        _release_pool_connection(pool, conn, rollback=read_only)


def _prepare_claim_read(cur: Any) -> None:
    """Bind the claims statement to a read-only, time-bounded transaction."""
    cur.execute("SET TRANSACTION READ ONLY")
    cur.execute("SET LOCAL statement_timeout = %s", (STATEMENT_TIMEOUT_MS,))


def _release_pool_connection(pool: Any, conn: Any, *, rollback: bool) -> None:
    """End a bounded read and return its connection without masking errors."""
    if conn is None or not hasattr(pool, "putconn"):
        return
    if rollback and hasattr(conn, "rollback"):
        try:
            conn.rollback()
        except Exception:
            logger.debug("knowledge graph read rollback failed", exc_info=True)
            try:
                pool.putconn(conn, close=True)
            except Exception:
                logger.debug("knowledge graph pool discard failed", exc_info=True)
            return
    try:
        pool.putconn(conn)
    except Exception:  # pool return must not mask the response
        logger.debug("knowledge graph pool return failed", exc_info=True)


def _claim_kind_sql(edge_visible: str = "TRUE") -> str:
    """Recover claim kinds, including CanonicalGraphView's entity-bucket rows.
    ``edge_visible``: which edges ``e`` may tell the kind (it is used twice)."""
    project_edge = (
        "EXISTS (SELECT 1 FROM knowledge_edges e "
        "WHERE e.project_id = knowledge_nodes.project_id "
        "AND e.graph_id = knowledge_nodes.graph_id "
        "AND e.content->>'project_id' = knowledge_nodes.project_id "
        "AND e.relation_type IN ('supports', 'contradicts', 'refutes') "
        "AND COALESCE(e.content->>'kind', '') <> 'evidence_ref' "
        f"AND {edge_visible} "
        "AND e.{endpoint}_id = knowledge_nodes.node_id)"
    )
    return (
        "CASE "
        "WHEN COALESCE(content->>'kind', '') <> '' THEN content->>'kind' "
        "WHEN node_type = 'entity' AND content ? 'hypothesis_id' "
        "AND content ? 'workflow_run_id' AND content ? 'durable_job_id' "
        "AND content ? 'simulated' THEN 'finding' "
        "WHEN label LIKE 'finding:%%' THEN 'finding' "
        "WHEN label LIKE 'hypothesis:%%' THEN 'hypothesis' "
        "WHEN node_type IN ('finding', 'hypothesis') THEN node_type "
        f"WHEN {project_edge.format(endpoint='source')} THEN 'finding' "
        f"WHEN {project_edge.format(endpoint='target')} THEN 'hypothesis' "
        "ELSE node_type END"
    )


def _claim_subject_sql() -> str:
    """SQL equivalent of the subject precedence used by ``_claim_subject``."""
    return (
        "CASE WHEN content ? 'subject' THEN "
        "CASE WHEN jsonb_typeof(content->'subject') = 'object' THEN "
        "COALESCE(NULLIF(content->'subject'->>'id', ''), "
        "NULLIF(content->'subject'->>'subject_id', ''), '') "
        "ELSE COALESCE(NULLIF(content->>'subject', ''), "
        "NULLIF(content->>'hypothesis_id', ''), '') END "
        "WHEN content ? 'subject_id' THEN "
        "COALESCE(NULLIF(content->>'subject_id', ''), "
        "NULLIF(content->>'hypothesis_id', ''), '') "
        "ELSE COALESCE(content->>'hypothesis_id', '') END"
    )


def _claim_valid_value_sql() -> str:
    """Select the JSON value whose Python truthiness determines claim validity."""
    return (
        "CASE WHEN content->'valid' IS NOT NULL "
        "AND content->'valid' <> 'null'::jsonb THEN content->'valid' "
        "WHEN content ? 'validity' THEN content->'validity' "
        "ELSE 'true'::jsonb END"
    )


def _claim_valid_false_sql() -> str:
    """Match the false cases of ``_claim_valid`` for a JSONB value."""
    text = (
        "LOWER(BTRIM(COALESCE(content->>'valid', content->'validity'->>'valid', "
        "content->>'validity', 'true')))"
    )
    return (
        "(claim_validity IN ('null'::jsonb, 'false'::jsonb, '0'::jsonb, '[]'::jsonb) "
        f"OR CASE WHEN jsonb_typeof(claim_validity) = 'string' THEN {text} "
        "IN (%s, %s, %s, %s, %s) ELSE FALSE END "
        "OR CASE WHEN jsonb_typeof(claim_validity) = 'object' "
        "AND claim_validity ? 'valid' THEN "
        "claim_validity->'valid' IN "
        "('null'::jsonb, 'false'::jsonb, '0'::jsonb, '[]'::jsonb, '{}'::jsonb) "
        "OR CASE WHEN jsonb_typeof(claim_validity->'valid') = 'string' "
        "THEN LOWER(BTRIM(claim_validity->>'valid')) "
        "IN ('false', '0', 'no', 'invalid', 'expired') ELSE FALSE END "
        "ELSE FALSE END"
        ")"
    )


def _claim_rows(
    request: Request,
    graph: Any,
    *,
    subject: str | None,
    status: str | None,
    kind: str | None,
    valid: bool | None,
    limit: int,
    offset: int,
) -> Any:
    """Read one bounded page after applying the graph's claim filters in SQL."""
    from psycopg2.extras import RealDictCursor

    legacy_default = bool(
        graph.project_id and graph_id_is_default(graph.graph_id, graph.project_id)
    )
    reads = read_scope(request)
    visible, scope_params = reads.rows("knowledge_nodes")
    edge_visible, edge_params = reads.edges("e")
    kind_sql, kind_params = _claim_kind_sql(edge_visible), edge_params * 2
    clauses = [
        "(graph_id = %s OR (%s AND graph_id = '' AND project_id = %s))",
        visible,
        "COALESCE(project_id, '') = COALESCE(%s, '')",
        f"({kind_sql}) IN ('finding', 'hypothesis')",
    ]
    params: list[Any] = [
        *kind_params,  # the SELECT's kind, then the WHERE clauses in order
        graph.graph_id,
        legacy_default,
        graph.project_id,
        *scope_params,
        graph.project_id,
        *kind_params,
    ]
    if subject is not None:
        clauses.append(f"({_claim_subject_sql()}) = %s")
        params.append(subject)
    if status is not None:
        clauses.append(
            "COALESCE(NULLIF(content->>'status', ''), NULLIF(status, ''), 'proposed') = %s"
        )
        params.append(status)
    if kind is not None:
        clauses.append(f"({kind_sql}) = %s")
        params.extend([*kind_params, kind])
    validity_select = ""
    validity_clause = ""
    if valid is not None:
        validity_select = ", " + _claim_valid_value_sql() + " AS claim_validity"
        values = ("false", "0", "no", "invalid", "expired")
        validity_clause = (
            "WHERE " + ("NOT " if valid else "") + "(" + _claim_valid_false_sql() + ") "
        )
        params.extend(values)
    params.extend([limit, offset])
    sql = (
        "SELECT node_id, project_id, label, node_type, content, status, graph_id, created_at, "
        "claim_kind, COUNT(*) OVER () AS total FROM ("
        "SELECT node_id, project_id, label, node_type, content, status, graph_id, created_at, "
        + kind_sql + " AS claim_kind" + validity_select + " "
        "FROM knowledge_nodes WHERE " + " AND ".join(clauses) +
        ") AS claims " + validity_clause +
        "ORDER BY created_at DESC, node_id DESC LIMIT %s OFFSET %s"
    )
    return _pool_fetch(
        request, sql, tuple(params), many=True, cursor_factory=RealDictCursor, read_only=True
    )


def _claim_visible(
    claim: Mapping[str, Any] | None,
    graph: Any,
    *,
    subject: str | None,
    status: str | None,
    kind: str | None,
    valid: bool | None,
) -> bool:
    if claim is None:
        return False
    if str(claim.get("project_id") or "") != str(graph.project_id or ""):
        return False
    return _claim_matches(claim, subject=subject, status=status, kind=kind, valid=valid)


@router.get("/{graph_id}/claims")
async def get_graph_claims(
    graph_id: str,
    request: Request,
    subject: str | None = Query(None, max_length=200),
    status: str | None = Query(None, max_length=80),
    kind: str | None = Query(None, max_length=80),
    valid: bool | None = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    """Return governed finding/hypothesis claims for one readable graph."""
    graph = _readable_graph(request, graph_id)
    rows = _claim_rows(
        request,
        graph,
        subject=subject,
        status=status,
        kind=kind,
        valid=valid,
        limit=limit,
        offset=offset,
    )
    if rows is None:
        raise_typed(PlatformError.knowledgegraphs("unavailable", "Knowledge store unavailable"))
    claims = []
    for row in rows:
        claim = _claim_from_row(row)
        if _claim_visible(
            claim, graph, subject=subject, status=status, kind=kind, valid=valid
        ):
            claims.append(claim)
    page = claims[:limit]
    total = int(rows[0].get("total", offset + len(claims))) if rows else 0
    more = offset + len(page) < total
    return {
        "graph_id": graph.graph_id,
        "claims": page,
        "offset": offset,
        "limit": limit,
        "shown": len(page),
        "more": more,
        "next_cursor": str(offset + len(page)) if more else None,
    }


@router.get("/{graph_id}/content")
async def get_graph_content(
    graph_id: str,
    request: Request,
    node_limit: int = Query(200, ge=1, le=1000),
    edge_limit: int = Query(400, ge=1, le=2000),
) -> dict[str, Any]:
    """Bounded nodes+edges for one registered graph (webview visualization).

    Read-only; no mutation guard. ``graph_id`` may be an id or exact name
    (same resolution as the detail route). 404 when the graph is unknown
    or outside the caller's tier (existence is not disclosed).
    """
    registry = _registry(request)
    try:
        content = registry.graph_content(
            graph_id,
            node_limit=node_limit,
            edge_limit=edge_limit,
            reads=read_scope(request),
        )
    except KeyError:
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Graph {graph_id} not found")
        )
    scope = get_caller_scope(request)
    meta = registry.resolve_graph(graph_id)
    if not _graph_read_allowed(
        request,
        graph_id=meta.graph_id if meta is not None else "",
        kind=str(content.get("kind") or ""),
        project_id=content.get("project_id")
        if isinstance(content.get("project_id"), str)
        else None,
        owner_id=str(content.get("owner_id") or ""),
        stored_access=meta.access if meta is not None else [],
        scope=scope,
    ):
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Graph {graph_id} not found")
        )
    return content


def _review_queue(request: Request) -> Any:
    from umrs.knowledge.review_queue import ReviewQueueStore

    return ReviewQueueStore(getattr(request.app.state, "umrs_db_pool", None))


@router.get("/{graph_id}/proposed")
async def list_proposed_rows(
    graph_id: str,
    request: Request,
    limit: int = Query(200, ge=1, le=1000),
    run_id: str | None = Query(None, description="Only the rows of this run"),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Proposed (D-35) nodes and edges of one graph, newest first (K1.5).

    The review inbox reads this to show what waits for a person to
    establish. Read-only; needs the verified caller (401 without), and the
    graph detail route's visibility (404 when the graph is unknown or
    outside the caller's reach). Each row names its origin and run, for
    "establish run" (ADR-084 D-2); ``run_id`` narrows to one run, so a
    run is reachable past the newest ``limit`` rows. A person sees the
    proposals of every work-level scope, each with its ``scope_path``; a
    request under a scope only those its scope reads (ADR-108 D-4). A reader
    who may not write the graph (a circle, a shared catalog) sees only the
    proposals without a scope.
    ``?review=1`` on ``GET {graph_id}/nodes/{id}`` and
    ``GET /umrs/rag/passages/{id}`` opens a listed row before it is
    established.
    """
    graph = _registry(request).resolve_graph(graph_id)
    scope = CallerScope(
        user_id=identity.user_id or "",
        project_id=identity.project_id or "",
        is_admin=identity.is_admin,
    )
    if graph is None or not _graph_read_allowed(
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
    reads = read_scope(request)
    if graph_writable(
        kind=graph.kind, project_id=graph.project_id, owner_id=graph.owner_id, caller=scope
    ):
        reads = reads.for_review()
    rows = _review_queue(request).proposed_rows(
        graph, limit=limit, run_id=run_id, reads=reads
    )
    return {"graph_id": graph.graph_id, "project_id": graph.project_id, **rows}


@router.patch("/{graph_id}")
async def update_graph(
    graph_id: str,
    body: UpdateGraphRequest,
    request: Request,
) -> dict[str, Any]:
    """Update metadata or lifecycle status. Archiving is the only 'delete'.

    Tier rule: system graphs are admin-managed, user graphs owner-only,
    project graphs archive-able by project members.
    """
    enforce_registry_write_authorization(request)
    registry = _registry(request)
    existing = registry.get_graph(graph_id)
    if existing is None:
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Graph {graph_id} not found")
        )
    scope = get_caller_scope(request)
    if not graph_writable(
        kind=existing.kind,
        project_id=existing.project_id,
        owner_id=existing.owner_id,
        caller=scope,
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "scope_denied",
                "message": "Graph lifecycle is outside the caller's access tier.",
            },
        )
    # Validate the ontology binding before any write (ADR-116 D-5).
    ontology_id, ontology_version = _patched_ontology(request, body, existing)
    if body.status is not None:
        if body.status not in GRAPH_STATUSES:
            raise_typed(
                PlatformError.knowledgegraphs(
                    "bad_request", f"Invalid status {body.status!r}"
                )
            )
        registry.set_status(graph_id, body.status)
    graph = registry.update_graph(
        graph_id,
        description=body.description,
        kind=body.kind,
        ontology_id=ontology_id,
        ontology_version=ontology_version,
    )
    assert graph is not None
    return graph.to_dict()


@router.get("/{graph_id}/access")
async def get_graph_access(graph_id: str, request: Request) -> dict[str, Any]:
    """The graph's ADR-080 access list (any caller who may read the graph).
    # auth: verified
    """
    registry = _registry(request)
    graph = registry.resolve_graph(graph_id)
    scope = get_caller_scope(request)
    if graph is None or not _graph_read_allowed(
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
    return {"graph_id": graph.graph_id, "access": list(graph.access)}


def _share_target(graph: Any) -> ShareTarget:
    """One graph as the share gate sees it."""
    return ShareTarget(
        noun="graph",
        ref=graph.graph_id,
        project_id=graph.project_id or "",
        access=graph.access,
        error=PlatformError.knowledgegraphs,
    )


def _enforce_share_gate(
    request: Request, graph: Any, access: list[str], identity: CallerIdentity
) -> None:
    """ADR-118 D-8 for one graph (``_share_gate``, shared with catalogs)."""
    enforce_share_gate(request, _share_target(graph), access, identity)


def _effective_readers(request: Request, graph: Any) -> dict[str, Any]:
    """ADR-118 D-8: the readers a graph now has — its tier ladder, each
    access entry (circle rosters included) and the shared catalogs of its
    project that list it (D-3)."""
    if graph.project_id:
        tier = project_tier(graph.project_id)
    elif (graph.kind or "").strip().lower() == "system":
        tier = "every authenticated caller"
    else:
        tier = f"its owner {graph.owner_id}"
    readers = effective_readers(
        request, graph.project_id or "", graph.access, tier=tier
    )
    grants = grants_for_graph(
        request, graph_id=graph.graph_id, kind=graph.kind, project_id=graph.project_id
    )
    catalogs = [
        {
            "catalog_id": g.catalog_id,
            "access": g.access,
            "outside_access": g.outside_access,
        }
        for g in grants
    ]
    return {**readers, "catalogs": catalogs}


@router.put("/{graph_id}/access")
async def set_graph_access(
    graph_id: str,
    body: AccessUpdate,
    request: Request,
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Replace the graph's access list (write-tier owners or admin; audited).

    The list names who may READ the graph beyond its tier ladder;
    ``system`` entries are admin-only. Lifecycle writes are unaffected.
    Adding an audience outside the graph's project needs the project owner
    or an admin and a ``non_sensitive`` project (ADR-118 D-8, 2026-11-24);
    409 when the list changed during the request. The response carries
    ``effective_readers``.
    # auth: verified
    """
    enforce_registry_write_authorization(request)
    registry = _registry(request)
    graph = registry.resolve_graph(graph_id)
    scope = CallerScope(
        user_id=identity.user_id or "",
        project_id=identity.project_id or "",
        is_admin=identity.is_admin,
    )
    if graph is None or not graph_writable(
        kind=graph.kind,
        project_id=graph.project_id,
        owner_id=graph.owner_id,
        caller=scope,
    ):
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Graph {graph_id} not found")
        )
    caller = resource_caller(
        request,
        user_id=identity.user_id,
        project_id=identity.project_id or "",
        is_admin=identity.is_admin,
    )
    access = checked_access(body.access, caller, error=PlatformError.knowledgegraphs)
    _enforce_share_gate(request, graph, access, identity)
    try:
        updated = registry.set_access(graph.graph_id, access, judged=graph.access)
    except GraphAccessChanged:
        raise_access_changed(_share_target(graph))
    from .audit_events import emit_audit

    emit_audit(
        "knowledgegraph.access_changed",
        project_id=graph.project_id or "",
        details={"graph_id": graph.graph_id, "access": access, "by": scope.user_id},
    )
    result = updated or graph
    return {
        **result.to_dict(),
        "effective_readers": _effective_readers(request, result),
    }


class EstablishResponse(BaseModel):
    node_id: str | None = None
    edge_id: str | None = None
    status: str
    established_by: str
    evidence_refs: list[str] = Field(default_factory=list)
    confidence: float | None = None


class EstablishBody(BaseModel):
    """D-35 evidence refs on tiered rows: the human's promotion carries
    the evidence that justified it (+ optionally the settled confidence).

    Both optional — absent means the review block records the actor only
    (never an invented ref or confidence)."""

    evidence_refs: list[str] = Field(default_factory=list)
    confidence: float | None = Field(None, ge=0.0, le=1.0)


def _refuse_agent_promotion(request: Request) -> None:
    """D-35: proposed → established is a human decision, never the agent's."""
    if request_actor(request) == AGENT_ACTOR:
        raise_typed(
            PlatformError.knowledgegraphs(
                "forbidden",
                "Knowledge promotion (proposed → established) is a human "
                "decision; agents propose, humans establish.",
            )
        )


# Tier rows the establish routes promote: kind -> (table, key column, label).
_ESTABLISH_ROWS = {
    "node": ("knowledge_nodes", "node_id", "Node"),
    "edge": ("knowledge_edges", "edge_id", "Edge"),
}


async def _knowledge_pool(request: Request) -> Any:
    from . import _asyncpg_pool

    pool = await _asyncpg_pool.knowledge_asyncpg_pool(request)
    if pool is None:
        raise_typed(
            PlatformError.knowledgegraphs("unavailable", "Knowledge store unavailable")
        )
    return pool


def _knowledge_store(pool: Any, reads: ReadScope) -> KnowledgeStore:
    """``reads``: whose rows the store's lists hold; a write that must find
    the row it changes passes ``EVERY_ROW``."""
    from umrs.knowledge.store import KnowledgeStore

    return KnowledgeStore(pool, reads=reads)


async def _row_placement(pool: Any, kind: str, row_id: str) -> Any:
    """The (project_id, graph_id) of one node/edge row, or None."""
    table, key, _label = _ESTABLISH_ROWS[kind]
    async with pool.acquire() as conn:
        return await conn.fetchrow(
            f"SELECT project_id, graph_id FROM {table} WHERE {key} = $1", row_id
        )


def _row_in_graph(row: Any, graph_id: str) -> bool:
    """Legacy rows (graph_id '') belong to their project's default graph."""
    stored = str(row["graph_id"] or "")
    if stored:
        return stored == graph_id
    return graph_id_is_default(graph_id, str(row["project_id"] or ""))


def _graph_admits_write(
    request: Request, graph_id: str, row_project: str, scope: CallerScope
) -> bool:
    """May the caller write the graph? A default graph not yet materialized
    in the registry follows its project."""
    meta = _registry(request).get_graph(graph_id)
    if meta is None:
        return graph_id_is_default(graph_id, row_project) and project_writable(
            row_project, scope
        )
    return graph_writable(
        kind=meta.kind, project_id=meta.project_id, owner_id=meta.owner_id, caller=scope
    )


def review_scope(request: Request, graph_id: str, row_project: str) -> ReadScope | None:
    """Who opens one proposal by its id to review it (``review=1``): a person
    who may establish it sees those of every work level, each labelled with
    its ``scope_path``. An agent is refused by name; None when the caller may
    not write the graph (the route's 404, as on establish)."""
    _refuse_agent_promotion(request)
    if not _graph_admits_write(request, graph_id, row_project, get_caller_scope(request)):
        return None
    return read_scope(request).for_review()


async def _require_establishable(
    request: Request,
    pool: Any,
    *,
    graph_id: str,
    kind: str,
    row_id: str,
    identity: CallerIdentity,
) -> None:
    """404 unless the row is in ``graph_id`` and the caller may write it.

    The establish routes ignored ``graph_id`` and promoted any project's
    node or edge (H-1 A.2, 2026-10-17); a foreign row reads as not found.
    """
    scope = CallerScope(
        user_id=identity.user_id or "",
        project_id=identity.project_id or "",
        is_admin=identity.is_admin,
    )
    row = await _row_placement(pool, kind, row_id)
    if (
        row is None
        or not _row_in_graph(row, graph_id)
        or not _graph_admits_write(
            request, graph_id, str(row["project_id"] or ""), scope
        )
    ):
        label = _ESTABLISH_ROWS[kind][2]
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"{label} {row_id} not found")
        )


@router.post("/{graph_id}/nodes/{node_id}/establish", response_model=EstablishResponse)
async def establish_node(
    graph_id: str,
    node_id: str,
    request: Request,
    body: EstablishBody | None = None,
    identity: CallerIdentity = Depends(get_caller_identity),
) -> EstablishResponse:
    """Promote one node proposed → established (D-35 two-tier knowledge).

    Human-only (agent actor refused by name); idempotent on established
    rows; 404 when the node does not exist, is not in ``graph_id`` or the
    caller may not write that graph. The optional body carries
    the promotion's evidence refs and settled confidence (D-35 tail:
    evidence links on tiered rows).
    """
    _refuse_agent_promotion(request)
    pool = await _knowledge_pool(request)
    await _require_establishable(
        request, pool, graph_id=graph_id, kind="node", row_id=node_id, identity=identity
    )
    store = _knowledge_store(pool, EVERY_ROW)
    established_by = (identity.user_id or "user").strip() or "user"
    refs = list(body.evidence_refs) if body else []
    confidence = body.confidence if body else None
    ok = await store.establish_node(
        node_id,
        established_by=established_by,
        evidence_refs=refs,
        confidence=confidence,
    )
    if not ok:
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Node {node_id} not found")
        )
    return EstablishResponse(
        node_id=node_id,
        status="established",
        established_by=established_by,
        evidence_refs=refs,
        confidence=confidence,
    )


@router.post("/{graph_id}/edges/{edge_id}/establish", response_model=EstablishResponse)
async def establish_edge(
    graph_id: str,
    edge_id: str,
    request: Request,
    body: EstablishBody | None = None,
    identity: CallerIdentity = Depends(get_caller_identity),
) -> EstablishResponse:
    """Promote one edge proposed → established (same rules as nodes)."""
    _refuse_agent_promotion(request)
    pool = await _knowledge_pool(request)
    await _require_establishable(
        request, pool, graph_id=graph_id, kind="edge", row_id=edge_id, identity=identity
    )
    store = _knowledge_store(pool, EVERY_ROW)
    established_by = (identity.user_id or "user").strip() or "user"
    refs = list(body.evidence_refs) if body else []
    confidence = body.confidence if body else None
    ok = await store.establish_edge(
        edge_id,
        established_by=established_by,
        evidence_refs=refs,
        confidence=confidence,
    )
    if not ok:
        raise_typed(
            PlatformError.knowledgegraphs("not_found", f"Edge {edge_id} not found")
        )
    return EstablishResponse(
        edge_id=edge_id,
        status="established",
        established_by=established_by,
        evidence_refs=refs,
        confidence=confidence,
    )
