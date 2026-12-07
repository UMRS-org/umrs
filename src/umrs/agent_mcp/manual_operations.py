"""Small reviewed additions to the generated ADR-105 MCP operation set."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from umrs_protocol.workflows import WORKFLOW_TOOL_HELP

from .operations import Operation


def _string(description: str = "") -> dict[str, Any]:
    return {"type": "string", "description": description}


def _integer(description: str = "", minimum: int | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "integer", "description": description}
    if minimum is not None:
        schema["minimum"] = minimum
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
        _operation(
            "agent_brief",
            "GET",
            "/umrs/projects/{project_id}/agent-brief",
            "Get live project facts for an agent turn (ADR-105 D-8).",
            {
                "project_id": _string("Project whose brief should be read."),
                "session_id": _string("Optional external-agent session identifier."),
            },
            required=("project_id",),
            locations={"project_id": "path", "session_id": "query"},
        ),
    ]


def _compute_operations() -> list[Operation]:
    return [
        _operation(
            "endpoint_list",
            "GET",
            "/umrs/endpoints",
            "List visible inference endpoints, optionally filtering by model or including stopped rows.",
            {"model": _string(), "include_stopped": _boolean()},
        ),
        _operation(
            "endpoint_status",
            "GET",
            "/umrs/jobs/{job_id}",
            "Read the durable provisioning job for an endpoint.",
            {"job_id": _string("Endpoint provisioning job ID.")},
            required=("job_id",),
            locations={"job_id": "path"},
        ),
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
        ),
        _operation(
            "endpoint_stop",
            "POST",
            "/umrs/jobs/{job_id}/cancel",
            "Stop an inference endpoint by cancelling its durable provisioning job.",
            {"job_id": _string("Endpoint provisioning job ID.")},
            required=("job_id",),
            locations={"job_id": "path"},
        ),
        _operation(
            "model_list",
            "GET",
            "/umrs/models",
            "List models visible to the current user.",
            {
                "scope": {"type": "string", "enum": ["system", "project", "user"]},
                "model_type": _string(),
                "status": _string(),
                "project_id": _string(),
                "limit": _integer("Maximum rows.", 1),
                "offset": _integer("Pagination offset.", 0),
            },
        ),
        _operation(
            "model_get",
            "GET",
            "/umrs/models/{model_id}",
            "Get one visible model by its catalog ID.",
            {"model_id": _string("Model catalog ID, not a filesystem path.")},
            required=("model_id",),
            locations={"model_id": "path"},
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
        _operation(
            "knowledge_query",
            "GET",
            "/umrs/knowledge/query",
            "Search project catalog, graph, embedding, and RAG knowledge lanes.",
            {
                "q": _string("Free-text query (1–512 characters)."),
                "project_id": _string(),
                "scope": {
                    "type": "string",
                    "enum": ["catalog", "knowledge_graph", "embeddings", "rag", "all"],
                },
                "graphs": _string("Comma-separated graph IDs/names to include."),
                "exclude_graphs": _string(
                    "Comma-separated graph IDs/names to exclude."
                ),
                "limit": _integer("Maximum hits (1–100).", 1),
            },
            required=("q",),
        ),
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
    run = next(operation for operation in generated if operation.name == "workflow_run")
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
            ),
        ]
    )
    return operations
