"""Small reviewed additions to the generated ADR-105 MCP operation set."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from umrs_protocol.workflows import WORKFLOW_TOOL_HELP

from .operations import Operation


def _string(
    description: str = "", *, min_length: int | None = None, max_length: int | None = None
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "string", "description": description}
    if min_length is not None:
        schema["minLength"] = min_length
    if max_length is not None:
        schema["maxLength"] = max_length
    return schema


def _integer(
    description: str = "", minimum: int | None = None, maximum: int | None = None
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "integer", "description": description}
    if minimum is not None:
        schema["minimum"] = minimum
    if maximum is not None:
        schema["maximum"] = maximum
    return schema


def _object(description: str = "") -> dict[str, Any]:
    return {"type": "object", "description": description, "additionalProperties": True}


def _array(description: str = "") -> dict[str, Any]:
    return {"type": "array", "items": {}, "description": description}


def _boolean(description: str = "") -> dict[str, Any]:
    return {"type": "boolean", "description": description}


def _operation(
    name: str,
    method: str,
    path: str,
    description: str,
    properties: dict[str, Any] | None = None,
    *,
    required: tuple[str, ...] = (),
    locations: dict[str, str] | None = None,
    has_body: bool = False,
    policy_operation: str | None = None,
    risk: str = "safe",
) -> Operation:
    properties = properties or {}
    return Operation(
        name=name,
        method=method,
        path=path,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
        locations=locations or {name: "query" for name in properties},
        has_body=has_body,
        policy_operation=policy_operation,
        risk=risk,
    )


def _body_operation(
    name: str,
    path: str,
    description: str,
    properties: dict[str, Any],
    required: tuple[str, ...],
    path_fields: tuple[str, ...] = (),
    **kwargs: Any,
) -> Operation:
    locations = {name: "path" if name in path_fields else "body" for name in properties}
    return _operation(
        name,
        "POST",
        path,
        description,
        properties,
        required=required,
        locations=locations,
        has_body=True,
        **kwargs,
    )


def _platform_operations() -> list[Operation]:
    return [
        _operation(
            "platform_health",
            "GET",
            "/umrs/endpoints/health",
            "Check UMRS endpoint-registry health and connectivity.",
        ),
        _operation(
            "platform_guide",
            "GET",
            "/umrs/endpoints/health",
            "Read packaged UMRS procedures (local; no HTTP request).",
            {
                "topic": _string(
                    "One of platform, workflows, knowledge, compute, or all."
                )
            },
        ),
    ]


def _compute_operations() -> list[Operation]:
    return [
        _body_operation(
            "endpoint_provision",
            "/umrs/endpoints/provision",
            "Provision an inference endpoint for a staged, visible model.",
            {
                "model": _string("Registered model name or ID."),
                "gpu_count": _integer("Requested GPU count.", 1),
                "ttl_sec": _integer("Idle time-to-live in seconds.", 1),
                "tier": {"type": "string", "enum": ["user", "project", "system"]},
            },
            ("model",),
            risk="elevated",
        ),
        _operation(
            "endpoint_stop",
            "DELETE",
            "/umrs/endpoints/{job_id}/deprovision",
            "Stop an inference endpoint and release its GPUs. Answers 'stopped', or "
            "'stopping' while its job still ends; anything else is an error and the "
            "endpoint may still run. Only an endpoint that your own user started can "
            "be stopped; another member of the project may be using it.",
            {"job_id": _string("job_id of endpoint_provision or endpoint_list.")},
            required=("job_id",),
            locations={"job_id": "path"},
            risk="elevated",
        ),
        _operation(
            "file_list",
            "GET",
            "/umrs/files/list",
            "List objects in an owned bucket without exposing storage credentials.",
            {
                "bucket": _string("Owned bucket name."),
                "prefix": _string("Optional object-key prefix."),
                "token": _string("Previous page next_token."),
                "limit": _integer("Maximum keys (1–1000).", 1),
            },
            required=("bucket",),
        ),
    ]


def _knowledge_search_operation(name: str, *, legacy: bool = False) -> Operation:
    q = _string("Free-text query (1–512 characters).")
    limit = _integer("Maximum hits (1–100).", 1)
    if not legacy:
        q = _string(
            "Free-text query (1–512 characters).", min_length=1, max_length=512
        )
        limit = _integer("Maximum hits (1–100).", 1, 100)
    return _operation(
        name,
        "GET",
        "/umrs/knowledge/query",
        "Search project catalog, graph, embedding, and RAG knowledge lanes.",
        {
            "q": q,
            "project_id": _string(),
            "scope": {
                "type": "string",
                "enum": ["catalog", "knowledge_graph", "embeddings", "rag", "all"],
            },
            "graphs": _string("Comma-separated graph IDs/names to include."),
            "exclude_graphs": _string("Comma-separated graph IDs/names to exclude."),
            "limit": limit,
        },
        required=("q",),
    )


def _knowledge_read_operations() -> list[Operation]:
    graph_id = _string("Knowledge graph identifier.")
    node_id = _string("Node identifier within the graph.")
    return [
        _body_operation(
            "kg_find",
            "/umrs/knowledge/graphs/{graph_id}/find",
            "Find typed nodes in one readable graph with bounded filters and an opaque cursor.",
            {
                "graph_id": graph_id,
                "class": _string("Node class name.", min_length=1, max_length=200),
                "node_type": _string(
                    "Optional node-type filter.", min_length=1, max_length=40
                ),
                "status": {
                    "type": "string",
                    "description": "Optional review-status filter.",
                    "enum": ["proposed", "established"],
                },
                "q": _string("Optional free-text filter.", min_length=1, max_length=200),
                "where": {
                    "type": "array",
                    "description": "Attribute comparisons (at most 20 terms).",
                    "maxItems": 20,
                    "items": {
                        "type": "object",
                        "properties": {
                            "attribute": _string(
                                "Attribute name.", min_length=1, max_length=200
                            ),
                            "op": {
                                "type": "string",
                                "enum": [
                                    "eq",
                                    "ne",
                                    "lt",
                                    "le",
                                    "gt",
                                    "ge",
                                    "in",
                                    "exists",
                                    "prefix",
                                ],
                            },
                            "value": {},
                        },
                        "required": ["attribute"],
                        "additionalProperties": False,
                    },
                },
                "related": {
                    "type": "object",
                    "description": "Require a relation to one node in the same graph.",
                    "properties": {
                        "node": _string("Related node ID.", min_length=1, max_length=256),
                        "rel": _string("Relation type.", min_length=1, max_length=200),
                        "direction": {
                            "type": "string",
                            "enum": ["outgoing", "incoming", "both"],
                        },
                    },
                    "required": ["node"],
                    "additionalProperties": False,
                },
                "cols": {
                    "type": "array",
                    "description": "Attributes to return (at most 8).",
                    "items": {"type": "string"},
                    "maxItems": 8,
                },
                "sort": _string("Optional typed sort expression.", min_length=1, max_length=201),
                "limit": _integer("Maximum rows (1–50).", 1, 50),
                "cursor": _string(
                    "Opaque next_cursor returned by the server.", max_length=200
                ),
                "include_invalidated": _boolean(
                    "Include invalidated versions when the caller has review access."
                ),
            },
            ("graph_id",),
            path_fields=("graph_id",),
        ),
        _knowledge_search_operation("kg_search"),
        _operation(
            "kg_node",
            "GET",
            "/umrs/knowledge/graphs/{graph_id}/nodes/{node_id}",
            "Read one knowledge-graph node and its bounded incident-edge groups.",
            {
                "graph_id": graph_id,
                "node_id": node_id,
                "rels": _string("Optional comma-separated relation filters."),
                "review": _boolean("Include the bounded review projection."),
            },
            required=("graph_id", "node_id"),
            locations={
                "graph_id": "path",
                "node_id": "path",
                "rels": "query",
                "review": "query",
            },
        ),
        _operation(
            "kg_neighbors",
            "GET",
            "/umrs/knowledge/graphs/{graph_id}/neighbors",
            "Read one bounded page of one-hop knowledge-graph neighbors.",
            {
                "graph_id": graph_id,
                "node_id": node_id,
                "rel": _string("Optional relation filter."),
                "node_type": _string("Optional neighbor node-type filter."),
                "direction": {
                    "type": "string",
                    "enum": ["outgoing", "incoming", "both"],
                    "default": "both",
                    "description": "Direction of incident edges to read.",
                },
                "collapse": {
                    "type": "string",
                    "enum": ["edge", "neighbor"],
                    "default": "edge",
                    "description": "Return one row per edge or collapse rows by neighbor.",
                },
                "offset": _integer(
                    "Zero-based row offset; pass the previous next_cursor.", 0
                ),
                "limit": _integer(
                    "Maximum rows to return, from 0 through 100.", 0, 100
                ),
            },
            required=("graph_id", "node_id"),
            locations={
                "graph_id": "path",
                "node_id": "query",
                "rel": "query",
                "node_type": "query",
                "direction": "query",
                "collapse": "query",
                "offset": "query",
                "limit": "query",
            },
        ),
        _operation(
            "kg_path",
            "GET",
            "/umrs/knowledge/graphs/{graph_id}/path",
            "Read the server's bounded shortest paths between two graph nodes.",
            {
                "graph_id": _string("Graph ID or name."),
                "a": _string("Start node ID.", min_length=1, max_length=200),
                "b": _string("End node ID.", min_length=1, max_length=200),
                "max_depth": _integer("Maximum path depth (0-4).", 0, 4),
                "direction": {
                    "type": "string",
                    "enum": ["outgoing", "incoming", "both"],
                    "description": "Edge direction for the server-side traversal.",
                },
                "rels": _string(
                    "Optional comma-separated relation filter, interpreted by the server.",
                    max_length=1000,
                ),
            },
            required=("graph_id", "a", "b"),
            locations={
                "graph_id": "path",
                "a": "query",
                "b": "query",
                "max_depth": "query",
                "direction": "query",
                "rels": "query",
            },
        ),
        _operation(
            "kg_lineage",
            "GET",
            "/umrs/knowledge/graphs/{graph_id}/nodes/{node_id}/lineage",
            "Read the server's bounded graph-local PROV lineage for one node.",
            {
                "graph_id": _string("Graph ID or name."),
                "node_id": _string("Lineage root node ID.", min_length=1, max_length=200),
                "max_depth": _integer("Maximum lineage depth (0-4).", 0, 4),
                "direction": {
                    "type": "string",
                    "enum": ["ancestors", "descendants", "both"],
                    "description": "Lineage direction for the server-side traversal.",
                },
            },
            required=("graph_id", "node_id"),
            locations={
                "graph_id": "path",
                "node_id": "path",
                "max_depth": "query",
                "direction": "query",
            },
        ),
    ]


def _extension_operations() -> list[Operation]:
    return [
        _operation(
            "mcp_list_servers",
            "GET",
            "/umrs/mcp/servers",
            "List visible MCP servers registered in UMRS.",
        ),
        _operation(
            "mcp_list_tools",
            "GET",
            "/umrs/mcp/tools",
            "List tools on visible UMRS-registered MCP servers.",
            {"server": _string("Optional server ID or name.")},
        ),
        _body_operation(
            "mcp_invoke",
            "/umrs/mcp/call",
            "Invoke a discovered tool through UMRS's trusted MCP proxy.",
            {
                "tool": _string("Exact registered tool name."),
                "arguments": _object("Arguments accepted by the selected tool."),
                "metadata": _object("Optional call metadata; never credentials."),
            },
            ("tool",),
            risk="elevated",
        ),
        _operation(
            "skill_list",
            "GET",
            "/umrs/skills",
            "List reviewed skills visible in the UMRS registry.",
            {
                "scope": {"type": "string", "enum": ["system", "project", "user"]},
                "tag": _string(),
            },
        ),
        _operation(
            "skill_get",
            "GET",
            "/umrs/skills/{skill_id_or_name}",
            "Read one visible skill by ID or manifest name.",
            {"skill_id_or_name": _string()},
            required=("skill_id_or_name",),
            locations={"skill_id_or_name": "path"},
        ),
    ]


def _knowledge_operations() -> list[Operation]:
    return [
        _operation(
            "knowledge_graph_list",
            "GET",
            "/umrs/knowledge/graphs",
            "List knowledge graphs visible to the caller.",
            {
                "project_id": _string(),
                "status": _string(),
                "q": _string("Name/description search."),
                "limit": _integer("Maximum rows.", 1),
            },
        ),
        _operation(
            "knowledge_graph_get",
            "GET",
            "/umrs/knowledge/graphs/{graph_id}",
            "Get metadata for one readable knowledge graph.",
            {"graph_id": _string("Graph ID or exact name.")},
            required=("graph_id",),
            locations={"graph_id": "path"},
        ),
        _operation(
            "knowledge_graph_content",
            "GET",
            "/umrs/knowledge/graphs/{graph_id}/content",
            "Read bounded nodes and edges from one readable graph.",
            {
                "graph_id": _string("Graph ID or exact name."),
                "node_limit": _integer("Maximum nodes (1–1000).", 1),
                "edge_limit": _integer("Maximum edges (1–2000).", 1),
            },
            required=("graph_id",),
            locations={
                "graph_id": "path",
                "node_limit": "query",
                "edge_limit": "query",
            },
        ),
        _knowledge_search_operation("knowledge_query", legacy=True),
        _body_operation(
            "knowledge_propose",
            "/umrs/knowledge/graphs/{graph_id}/proposals",
            "Stage a graph-extension proposal. A person must approve it outside MCP before ingest.",
            {
                "graph_id": _string("Target readable graph ID or exact name."),
                "reason": _string("Why the graph should be extended."),
                "missing_information": _array("Missing information to acquire."),
                "source_artifacts": _array("Source artifacts supporting the proposal."),
                "proposed_operations": _array(
                    "Operations proposed for execution after human approval."
                ),
                "session_id": _string(),
            },
            ("graph_id", "reason"),
            path_fields=("graph_id",),
            risk="elevated",
        ),
        _body_operation(
            "knowledge_ingest",
            "/umrs/k2/ingest",
            "Start governed durable knowledge ingestion after a person approved the proposal.",
            {
                "sources": _array(
                    "Source specifications (kind and uri/path); no host-local file reads."
                ),
                "proposal_id": _string(
                    "Approved graph-extension proposal ID (required for agents)."
                ),
                "project_id": _string(
                    "Optional override; must match the verified JWT project."
                ),
                "allow_domains": _array(
                    "Optional subset of the site's ingest domain allowlist."
                ),
                "graph_id": _string("Optional target graph ID or name."),
            },
            ("sources", "proposal_id"),
            risk="elevated",
        ),
        _operation(
            "knowledge_proposal_list",
            "GET",
            "/umrs/knowledge/graphs/{graph_id}/proposals",
            "List extension proposals for a readable graph.",
            {
                "graph_id": _string(),
                "status": _string(),
                "limit": _integer("Maximum rows.", 1),
            },
            required=("graph_id",),
            locations={"graph_id": "path", "status": "query", "limit": "query"},
        ),
        _operation(
            "knowledge_proposal_get",
            "GET",
            "/umrs/knowledge/proposals/{proposal_id}",
            "Read one visible graph-extension proposal, including its decision state.",
            {"proposal_id": _string()},
            required=("proposal_id",),
            locations={"proposal_id": "path"},
        ),
        _operation(
            "rag_get_document",
            "GET",
            "/umrs/rag/documents/{document_id}",
            "Get metadata for one document in the caller's readable RAG corpus.",
            {"document_id": _string()},
            required=("document_id",),
            locations={"document_id": "path"},
        ),
    ]


def manual_operations(generated: list[Operation]) -> list[Operation]:
    operations = _platform_operations() + _compute_operations()
    operations += _extension_operations() + _knowledge_operations()
    operations += _knowledge_read_operations()
    run = next(
        (operation for operation in generated if operation.name == "workflow_run"), None
    )
    if run is not None:
        operations.append(
            replace(run, name="workflow_trigger", description=WORKFLOW_TOOL_HELP["run"])
        )
    operations.extend(
        [
            _operation(
                "workflow_wait",
                "GET",
                "/umrs/workflows/executions/{execution_id}",
                WORKFLOW_TOOL_HELP["wait"],
                {
                    "execution_id": _string(),
                    "timeout_sec": _integer("Maximum client-side wait in seconds.", 0),
                },
                required=("execution_id",),
                locations={"execution_id": "path"},
                policy_operation="wait",
            ),
            _operation(
                "workflow_upload",
                "POST",
                "/umrs/workflows/upload",
                WORKFLOW_TOOL_HELP["upload"],
                {
                    "workflow_name": _string(),
                    "archive_path": _string(
                        "User-designated ZIP beneath UMRS_MCP_UPLOAD_ROOTS."
                    ),
                },
                required=("workflow_name", "archive_path"),
                locations={"workflow_name": "body", "archive_path": "body"},
                has_body=True,
                policy_operation="upload",
                risk="elevated",
            ),
        ]
    )
    return operations
