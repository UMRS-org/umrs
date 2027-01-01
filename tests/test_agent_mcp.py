from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import subprocess
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from umrs.agent_mcp import skills as agent_skills
from umrs.agent_mcp.config import MCPConfig, resolve_config
from umrs.agent_mcp.http import GatewayTransport, gateway_path
from umrs.agent_mcp.server import UMRSAgentMCPServer
from umrs.agent_mcp.skills import SKILL_TOPICS, read_skill


class WorkflowGatewayHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.received.append((self.path, self.headers.get("Authorization")))
        body = json.dumps({"workflows": []}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Request-Id", "stdio-request")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


class RedirectGatewayHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._reply()

    def do_POST(self):
        self._reply()

    def _reply(self):
        self.server.received.append(self.path)
        if self.path == "/unrelated":
            self.send_response(200)
        else:
            self.send_response(302)
            self.send_header("Location", "/unrelated")
        body = b'{"unexpected": true}'
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


class _IncompleteReadResponse:
    status = 200
    headers = {
        "x-request-id": "req-success",
        "x-platform-error-code": "code.success",
    }

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        raise http.client.IncompleteRead(b"{")


class _TruncatedHTTPError(urllib.error.HTTPError):
    def read(self):
        raise http.client.IncompleteRead(b"{")


class FakeTransport:
    def __init__(
        self,
        status: int = 200,
        body: Any = None,
        platform_error_code: str | None = None,
        request_id: str | None = None,
    ):
        self.status = status
        self.body = {"status": "ok"} if body is None else body
        self.platform_error_code = platform_error_code
        self.request_id = request_id
        self.calls = []

    def request(self, method: str, path: str, **kwargs: Any):
        self.calls.append((method, path, kwargs))
        from umrs.agent_mcp.http import HTTPResult

        return HTTPResult(self.status, self.body, self.platform_error_code, self.request_id)


@pytest.fixture(autouse=True)
def _clean_agent_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "UMRS_WORKFLOW_POLICY_FILE",
        "UMRS_MCP_UPLOAD_ROOTS",
        "UMRS_MCP_AGENT_ID",
        "UMRS_API_PREFIX",
        "UMRS_API_KEY",
        "UMRS_JWT",
    ):
        monkeypatch.delenv(name, raising=False)


def _server(
    transport: FakeTransport | None = None,
    *,
    max_risk: str = "elevated",
    budget: int = 32_000,
) -> UMRSAgentMCPServer:
    return UMRSAgentMCPServer(
        MCPConfig(
            "https://gateway.example/rccs",
            "synthetic-token",
            max_risk=max_risk,
            output_char_budget=budget,
        ),
        transport or FakeTransport(),
    )


def _modern_params(**values: Any) -> dict[str, Any]:
    return {
        **values,
        "_meta": {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientInfo": {
                "name": "umrs-agent-mcp-tests",
                "version": "1.0",
            },
            "io.modelcontextprotocol/clientCapabilities": {},
        },
    }


def test_inventory_covers_umrs_agent_capabilities_without_companion_only_tools():
    server = _server()
    names = {operation.name for operation in server.operations}

    assert {
        "job_list",
        "job_events",
        "job_plan",
        "workflow_list",
        "workflow_plan",
        "workflow_run",
        "workflow_upload",
        "endpoint_provision",
        "model_list",
        "rag_query",
        "knowledge_query",
        "kg_find",
        "kg_search",
        "kg_node",
        "kg_neighbors",
        "kg_path",
        "kg_lineage",
        "knowledge_propose",
        "knowledge_ingest",
        "mcp_invoke",
        "skill_get",
    } <= names
    assert len(names) == 50
    assert not {"workflow_commit", "job_commit"} & names
    assert "rag_upload" not in names
    assert "knowledge_proposal_decide" not in names
    assert server.skipped_operations["rag_upload"].startswith("request body is multipart/")


def test_script_job_plan_is_safe_and_its_commit_is_companion_only():
    from umrs.agent_mcp.operations import load_contract

    manifest, _openapi = load_contract()
    rows = {row["operation_id"]: row for row in manifest["operations"]}
    assert [
        (rows[name]["tool"], rows[name]["risk"], rows[name]["scope"])
        for name in ("job_plan", "job_commit")
    ] == [
        ("job_plan", "safe", "mcp-eligible"),
        ("job_commit", "elevated", "companion-only"),
    ]


@pytest.mark.parametrize(
    ("status", "body", "is_error", "told"),
    [
        (204, {}, False, {"job_id": "ep-1", "status": "stopped"}),
        (202, {"job_id": "ep-1", "status": "stopping"}, False, {"job_id": "ep-1", "status": "stopping"}),
        (409, {"detail": "could not terminate"}, True, {"detail": "could not terminate"}),
    ],
)
def test_endpoint_stop_stops_the_endpoint_and_says_how_it_went(status, body, is_error, told):
    transport = FakeTransport(status, body)
    result = _server(transport).call_tool("endpoint_stop", {"job_id": "ep-1"})
    assert [call[:2] for call in transport.calls] == [("DELETE", "/umrs/endpoints/ep-1/deprovision")]
    assert result.is_error is is_error
    assert result.structured_content["error" if is_error else "result"] == told


def test_endpoint_stop_says_that_others_may_use_the_endpoint():
    (tool,) = [t for t in _server().operations if t.name == "endpoint_stop"]
    assert "another member of the project" in tool.description


def test_every_tool_maps_to_a_mounted_umrs_route(monkeypatch):
    from umrs.server import http_sidecar

    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    openapi = http_sidecar._create_app().openapi()

    missing = []
    for operation in _server().operations:
        methods = openapi["paths"].get(operation.path, {})
        if operation.method.lower() not in methods:
            missing.append((operation.name, operation.method, operation.path))

    assert missing == []


def test_generated_tool_schema_is_nested_and_hides_identity_inputs():
    tools = _server().handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    )["result"]["tools"]
    run = next(tool for tool in tools if tool["name"] == "workflow_run")

    assert run["inputSchema"]["additionalProperties"] is False
    assert run["inputSchema"]["properties"]["parameters"]["type"] == "object"
    assert run["inputSchema"]["properties"]["input_files"]["type"] == "array"
    forbidden = {"x-user-id", "x-verified-user-id", "caller_user_id", "is_admin", "api_key"}
    for tool in tools:
        assert forbidden.isdisjoint(tool["inputSchema"]["properties"])


def test_generated_call_preserves_body_and_returns_typed_http_error():
    transport = FakeTransport(409, {"detail": {"code": "workflows.plan_required"}})
    server = _server(transport)
    result = server.call_tool(
        "workflow_run",
        {
            "workflow_name": "relaxation",
            "parameters": {"cutoff": 4.5},
            "input_files": ["s3-key"],
        },
    )

    assert result.is_error is True
    assert result.structured_content["http_status"] == 409
    assert "workflows.plan_required" in result.text
    method, path, kwargs = transport.calls[0]
    assert method == "POST"
    assert path == "/umrs/workflows/relaxation/trigger"
    assert kwargs["json_body"] == {
        "parameters": {"cutoff": 4.5},
        "input_files": ["s3-key"],
    }


def test_path_values_cannot_reroute_or_add_query():
    transport = FakeTransport()
    result = _server(transport).call_tool("job_status", {"job_id": "../admin?x=1"})

    assert result.is_error is False
    assert transport.calls[0][1] == "/umrs/jobs/..%2Fadmin%3Fx%3D1"


def test_invalid_arguments_fail_before_http():
    transport = FakeTransport()
    result = _server(transport).call_tool("workflow_run", {"workflow_name": "x", "api_key": "no"})

    assert result.is_error is True
    assert "unexpected argument" in result.text
    assert transport.calls == []


def _kg_read_contract(server: UMRSAgentMCPServer) -> dict[str, tuple[Any, ...]]:
    operations = {operation.name: operation for operation in server.operations}
    return {
        name: (
            operations[name].risk,
            operations[name].has_body,
            operations[name].input_schema["additionalProperties"],
            operations[name].input_schema["required"],
            operations[name].locations,
        )
        for name in ("kg_node", "kg_neighbors")
    }


def test_kg_node_and_neighbors_forward_bounded_safe_reads(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"read_only": True}), encoding="utf-8")
    monkeypatch.setenv("UMRS_WORKFLOW_POLICY_FILE", str(policy))
    transport = FakeTransport()
    server = _server(transport, max_risk="safe")

    assert _kg_read_contract(server) == {
        "kg_node": (
            "safe",
            False,
            False,
            ["graph_id", "node_id"],
            {"graph_id": "path", "node_id": "path", "rels": "query", "review": "query"},
        ),
        "kg_neighbors": (
            "safe",
            False,
            False,
            ["graph_id", "node_id"],
            {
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
    }
    node = server.call_tool(
        "kg_node",
        {"graph_id": "graph 1", "node_id": "node/1", "rels": "cites,supports", "review": True},
    )
    neighbors = server.call_tool(
        "kg_neighbors",
        {
            "graph_id": "graph 1",
            "node_id": "node/1",
            "rel": "cites",
            "node_type": "paper",
            "direction": "outgoing",
            "collapse": "neighbor",
            "offset": 20,
            "limit": 10,
        },
    )

    assert node.is_error is False
    assert neighbors.is_error is False
    assert transport.calls == [
        (
            "GET",
            "/umrs/knowledge/graphs/graph%201/nodes/node%2F1",
            {"params": {"rels": "cites,supports", "review": True}, "json_body": None},
        ),
        (
            "GET",
            "/umrs/knowledge/graphs/graph%201/neighbors",
            {
                "params": {
                    "node_id": "node/1",
                    "rel": "cites",
                    "node_type": "paper",
                    "direction": "outgoing",
                    "collapse": "neighbor",
                    "offset": 20,
                    "limit": 10,
                },
                "json_body": None,
            },
        ),
    ]


def test_kg_path_and_lineage_forward_bounded_traversals(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"read_only": True}), encoding="utf-8")
    monkeypatch.setenv("UMRS_WORKFLOW_POLICY_FILE", str(policy))
    transport = FakeTransport()
    server = _server(transport, max_risk="safe")
    operations = {operation.name: operation for operation in server.operations}

    assert {
        name: (
            operations[name].method,
            operations[name].risk,
            operations[name].has_body,
            operations[name].input_schema["additionalProperties"],
        )
        for name in ("kg_path", "kg_lineage")
    } == {
        "kg_path": ("GET", "safe", False, False),
        "kg_lineage": ("GET", "safe", False, False),
    }
    assert operations["kg_path"].locations == {
        "graph_id": "path",
        "a": "query",
        "b": "query",
        "max_depth": "query",
        "direction": "query",
        "rels": "query",
    }
    assert operations["kg_lineage"].locations == {
        "graph_id": "path",
        "node_id": "path",
        "max_depth": "query",
        "direction": "query",
    }

    path = server.call_tool(
        "kg_path",
        {
            "graph_id": "graph 1",
            "a": "node/A",
            "b": "node B",
            "max_depth": 4,
            "direction": "incoming",
            "rels": "prov:used, cites",
        },
    )
    lineage = server.call_tool(
        "kg_lineage",
        {
            "graph_id": "graph 1",
            "node_id": "node/A",
            "max_depth": 0,
            "direction": "ancestors",
        },
    )

    assert path.is_error is False
    assert lineage.is_error is False
    assert transport.calls == [
        (
            "GET",
            "/umrs/knowledge/graphs/graph%201/path",
            {
                "params": {
                    "a": "node/A",
                    "b": "node B",
                    "max_depth": 4,
                    "direction": "incoming",
                    "rels": "prov:used, cites",
                },
                "json_body": None,
            },
        ),
        (
            "GET",
            "/umrs/knowledge/graphs/graph%201/nodes/node%2FA/lineage",
            {
                "params": {"max_depth": 0, "direction": "ancestors"},
                "json_body": None,
            },
        ),
    ]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("kg_path", {"graph_id": "g", "a": "a", "b": "b", "direction": "sideways"}),
        ("kg_lineage", {"graph_id": "g", "node_id": "n", "direction": "outgoing"}),
        ("kg_path", {"graph_id": "g", "a": "a", "b": "b", "max_depth": -1}),
        ("kg_path", {"graph_id": "g", "a": "a", "b": "b", "max_depth": 5}),
        ("kg_lineage", {"graph_id": "g", "node_id": "n", "max_depth": -1}),
        ("kg_lineage", {"graph_id": "g", "node_id": "n", "max_depth": 5}),
        ("kg_path", {"graph_id": "g", "a": "a", "b": "b", "rels": ["cites"]}),
        ("kg_path", {"graph_id": "g", "a": "a", "b": "b", "rels": "r" * 1001}),
        ("kg_path", {"graph_id": "g", "a": "a"}),
        ("kg_path", {"graph_id": "g", "b": "b"}),
        ("kg_lineage", {"graph_id": "g"}),
        ("kg_path", {"graph_id": "g", "a": "a", "b": "b", "from_id": "a"}),
        ("kg_lineage", {"graph_id": "g", "node_id": "n", "rels": "prov:used"}),
    ],
)
def test_kg_path_and_lineage_reject_invalid_arguments_before_transport(name, arguments):
    transport = FakeTransport()

    result = _server(transport).call_tool(name, arguments)

    assert result.is_error is True
    assert "Invalid arguments" in result.text
    assert transport.calls == []


def test_kg_find_and_search_forward_typed_and_legacy_queries(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"read_only": True}), encoding="utf-8")
    monkeypatch.setenv("UMRS_WORKFLOW_POLICY_FILE", str(policy))
    transport = FakeTransport()
    server = _server(transport, max_risk="safe")
    find_body = {
        "class": "Claim",
        "node_type": "claim",
        "q": "kinase",
        "where": [{"attribute": "confidence", "op": "ge", "value": 0.8}],
        "related": {"node": "node-1", "rel": "supports", "direction": "outgoing"},
        "cols": ["name", "confidence"],
        "sort": "-confidence",
        "limit": 25,
        "cursor": "opaque-server-cursor",
        "include_invalidated": True,
    }
    search_query = {
        "q": "kinase inhibitor",
        "project_id": "project-1",
        "scope": "knowledge_graph",
        "graphs": "graph-1,graph-2",
        "exclude_graphs": "graph-3",
        "limit": 7,
    }

    found = server.call_tool("kg_find", {"graph_id": "graph 1", **find_body})
    searched = server.call_tool("kg_search", search_query)
    legacy = server.call_tool("knowledge_query", search_query)

    assert found.is_error is False
    assert searched.is_error is False
    assert legacy.is_error is False
    assert searched.to_mcp() == legacy.to_mcp()
    assert transport.calls == [
        (
            "POST",
            "/umrs/knowledge/graphs/graph%201/find",
            {"params": None, "json_body": find_body},
        ),
        (
            "GET",
            "/umrs/knowledge/query",
            {"params": search_query, "json_body": None},
        ),
        (
            "GET",
            "/umrs/knowledge/query",
            {"params": search_query, "json_body": None},
        ),
    ]


def test_kg_find_forwards_optional_status():
    transport = FakeTransport()

    result = _server(transport).call_tool(
        "kg_find", {"graph_id": "graph 1", "status": "established"}
    )

    assert result.is_error is False
    assert transport.calls == [
        (
            "POST",
            "/umrs/knowledge/graphs/graph%201/find",
            {"params": None, "json_body": {"status": "established"}},
        )
    ]


def test_kg_find_and_search_schemas_mirror_current_routes():
    operations = {operation.name: operation for operation in _server().operations}
    find = operations["kg_find"]
    search = operations["kg_search"]
    legacy = operations["knowledge_query"]

    assert (find.method, find.path, find.risk, find.has_body) == (
        "POST",
        "/umrs/knowledge/graphs/{graph_id}/find",
        "safe",
        True,
    )
    assert set(find.input_schema["properties"]) == {
        "graph_id",
        "class",
        "node_type",
        "status",
        "q",
        "where",
        "related",
        "cols",
        "sort",
        "limit",
        "cursor",
        "include_invalidated",
    }
    assert (
        find.input_schema["properties"]["limit"],
        find.input_schema["properties"]["cursor"]["maxLength"],
    ) == (
        {
            "type": "integer",
            "description": "Maximum rows (1–50).",
            "minimum": 1,
            "maximum": 50,
        },
        200,
    )
    assert (set(search.input_schema["properties"]), search.locations) == (
        set(legacy.input_schema["properties"]),
        legacy.locations,
    )
    assert (search.method, search.path, search.risk, search.has_body) == (
        "GET",
        "/umrs/knowledge/query",
        "safe",
        False,
    )
    assert set(search.input_schema["properties"]) == {
        "q",
        "project_id",
        "scope",
        "graphs",
        "exclude_graphs",
        "limit",
    }
    assert (
        search.input_schema["properties"]["q"],
        search.input_schema["properties"]["limit"],
    ) == (
        {
            "type": "string",
            "description": "Free-text query (1–512 characters).",
            "minLength": 1,
            "maxLength": 512,
        },
        {
            "type": "integer",
            "description": "Maximum hits (1–100).",
            "minimum": 1,
            "maximum": 100,
        },
    )


def test_kg_find_status_schema_is_closed():
    operations = {operation.name: operation for operation in _server().operations}
    status = operations["kg_find"].input_schema["properties"]["status"]

    assert status["enum"] == ["proposed", "established"]


def test_knowledge_query_retains_legacy_validation_and_forwards_to_server():
    operations = {operation.name: operation for operation in _server().operations}
    legacy = operations["knowledge_query"]
    search = operations["kg_search"]
    assert legacy.input_schema["properties"]["q"] == {
        "type": "string",
        "description": "Free-text query (1–512 characters).",
    }
    assert legacy.input_schema["properties"]["limit"] == {
        "type": "integer",
        "description": "Maximum hits (1–100).",
        "minimum": 1,
    }
    assert (
        search.input_schema["required"],
        search.input_schema["additionalProperties"],
    ) == (legacy.input_schema["required"], legacy.input_schema["additionalProperties"])

    transport = FakeTransport()
    server = _server(transport)
    queries = (
        {"q": ""},
        {"q": "x" * 513},
        {"q": "kinase", "limit": 101},
    )
    for query in queries:
        result = server.call_tool("knowledge_query", query)
        assert result.is_error is False

    assert transport.calls == [
        ("GET", "/umrs/knowledge/query", {"params": query, "json_body": None})
        for query in queries
    ]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("kg_neighbors", {"direction": "sideways"}),
        ("kg_neighbors", {"collapse": "graph"}),
        ("kg_neighbors", {"offset": -1}),
        ("kg_neighbors", {"limit": 101}),
        ("kg_neighbors", {"cursor": "20"}),
        ("kg_node", {"unknown": True}),
    ],
)
def test_kg_reads_reject_invalid_arguments_before_transport(name, arguments):
    transport = FakeTransport()
    request = {"graph_id": "graph-1", "node_id": "node-1", **arguments}

    result = _server(transport).call_tool(name, request)

    assert result.is_error is True
    assert "Invalid arguments" in result.text
    assert transport.calls == []


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("kg_find", {"graph_id": "graph-1", "where": {"attribute": "name"}}),
        (
            "kg_find",
            {"graph_id": "graph-1", "where": [{"op": "eq", "value": "x"}]},
        ),
        (
            "kg_find",
            {
                "graph_id": "graph-1",
                "where": [
                    {"attribute": "name", "op": "eq", "value": "x", "unknown": True}
                ],
            },
        ),
        ("kg_find", {"graph_id": "graph-1", "related": []}),
        ("kg_find", {"graph_id": "graph-1", "related": {"rel": "cites"}}),
        ("kg_find", {"graph_id": "graph-1", "status": "not_stated"}),
        (
            "kg_find",
            {
                "graph_id": "graph-1",
                "related": {"node": "node-1", "rel": "cites", "direction": "sideways"},
            },
        ),
        ("kg_find", {"graph_id": "graph-1", "limit": 0}),
        ("kg_find", {"graph_id": "graph-1", "limit": 51}),
        ("kg_find", {"graph_id": "graph-1", "cursor": 20}),
        ("kg_find", {"graph_id": "graph-1", "cursor": "x" * 201}),
        ("kg_find", {"graph_id": "graph-1", "offset": 0}),
        ("kg_find", {"graph_id": "graph-1", "mode": "all"}),
        ("kg_find", {"graph_id": "graph-1", "graph_ids": ["graph-1"]}),
        ("kg_search", {"q": ""}),
        ("kg_search", {"q": "x" * 513}),
        ("kg_search", {"q": "kinase", "limit": 0}),
        ("kg_search", {"q": "kinase", "limit": 101}),
        ("kg_search", {"q": "kinase", "offset": 0}),
        ("kg_search", {"q": "kinase", "mode": "all"}),
        ("kg_search", {"q": "kinase", "graph_ids": ["graph-1"]}),
        ("knowledge_query", {"q": "kinase", "unknown": True}),
    ],
)
def test_kg_find_and_search_reject_invalid_arguments_before_transport(name, arguments):
    transport = FakeTransport()

    result = _server(transport).call_tool(name, arguments)

    assert result.is_error is True
    assert "Invalid arguments" in result.text
    assert transport.calls == []


def test_knowledge_proposal_splits_path_and_body_arguments():
    transport = FakeTransport(body={"proposal_id": "proposal-1"})
    result = _server(transport).call_tool(
        "knowledge_propose",
        {"graph_id": "graph 1", "reason": "missing evidence", "missing_information": ["paper"]},
    )

    assert result.is_error is False
    method, path, kwargs = transport.calls[0]
    assert method == "POST"
    assert path == "/umrs/knowledge/graphs/graph%201/proposals"
    assert kwargs["json_body"] == {
        "reason": "missing evidence",
        "missing_information": ["paper"],
    }


def test_knowledge_ingest_requires_approved_proposal_id_before_http():
    transport = FakeTransport()
    result = _server(transport).call_tool("knowledge_ingest", {"sources": []})

    assert result.is_error is True
    assert "proposal_id" in result.text
    assert transport.calls == []


def test_knowledge_ingest_uses_the_edge_k2_mapping():
    transport = FakeTransport(body={"job_id": "job-1"})
    result = _server(transport).call_tool(
        "knowledge_ingest",
        {"sources": [{"kind": "url", "uri": "https://example.com"}], "proposal_id": "p1"},
    )

    assert result.is_error is False
    assert transport.calls[0][1] == "/umrs/k2/ingest"
    assert gateway_path("/umrs/k2/ingest", "/gw") == "/gw/knowledge/ingest/ingest"
    assert gateway_path("/umrs/k2/ingest", "/umrs") == "/umrs/k2/ingest"


def test_http_transport_sends_bearer_and_agent_actor_without_printing_token():
    captured = []
    raw = io.BytesIO(b'{"server_ready": true}')

    class Response:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return raw.getvalue()

    def open(request, timeout):
        captured.append((request, timeout))
        return Response()

    transport = GatewayTransport(MCPConfig("https://gateway.example/rccs", "secret"))
    transport._opener.open = open

    result = transport.request("GET", "/umrs/jobs", params={"limit": 2})

    assert result.body == {"server_ready": True}
    request, timeout = captured[0]
    assert request.full_url == "https://gateway.example/rccs/gw/jobs?limit=2"
    assert request.get_header("Authorization") == "Bearer secret"
    assert request.get_header("X-r4-actor") == "agent"
    assert timeout == 30


def test_http_transport_does_not_follow_redirects():
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), RedirectGatewayHandler)
    gateway.received = []
    thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    thread.start()
    transport = GatewayTransport(MCPConfig(f"http://127.0.0.1:{gateway.server_port}", "secret"))
    try:
        result = transport.request(
            "POST", "/umrs/workflows/example/commit", json_body={"signed": {}}
        )
    finally:
        gateway.shutdown()
        gateway.server_close()
        thread.join(timeout=5)

    assert (result.status, result.ok, gateway.received) == (
        302,
        False,
        ["/gw/workflows/example/commit"],
    )


def test_truncated_http_response_becomes_a_connection_failure():
    transport = GatewayTransport(MCPConfig("https://gateway.example", "secret"))
    transport._opener.open = lambda *_args, **_kwargs: _IncompleteReadResponse()

    result = transport.request("GET", "/umrs/jobs")

    assert (
        result.status,
        result.body["error"],
        result.request_id,
        result.platform_error_code,
    ) == (0, "connection_failed", "req-success", "code.success")


def test_truncated_http_error_preserves_correlation_headers():
    error = _TruncatedHTTPError(
        "https://gateway.example",
        502,
        "upstream",
        {
            "x-request-id": "req-error",
            "x-platform-error-code": "gateway.upstream",
        },
        None,
    )

    def fail_open(*_args, **_kwargs):
        raise error

    transport = GatewayTransport(MCPConfig("https://gateway.example", "secret"))
    transport._opener.open = fail_open
    result = transport.request("GET", "/umrs/jobs")

    assert (
        result.status,
        result.body["error"],
        result.request_id,
        result.platform_error_code,
    ) == (0, "connection_failed", "req-error", "gateway.upstream")


def test_workflow_executions_uses_status_policy_and_reaches_http():
    transport = FakeTransport(body={"executions": []})
    result = _server(transport, max_risk="safe").call_tool("workflow_executions", {})

    assert (result.is_error, transport.calls[0][:2]) == (
        False,
        ("GET", "/umrs/workflows/executions"),
    )


def test_endpoint_list_forwards_lifecycle_and_admin_filters():
    transport = FakeTransport(body={"endpoints": []})
    result = _server(transport).call_tool(
        "endpoint_list",
        {"include_stopped": True, "status_filter": "terminated", "all_projects": True},
    )

    assert result.is_error is False
    method, path, kwargs = transport.calls[0]
    assert (method, path) == ("GET", "/umrs/endpoints")
    assert kwargs["params"] == {
        "model": None,
        "include_stopped": True,
        "status_filter": "terminated",
        "all_projects": True,
    }


def test_endpoint_include_stopped_is_forwarded_without_a_status_override():
    transport = FakeTransport(body={"endpoints": []})
    result = _server(transport).call_tool("endpoint_list", {"include_stopped": True})

    assert result.is_error is False
    assert transport.calls[0][2]["params"] == {
        "model": None,
        "include_stopped": True,
        "status_filter": None,
        "all_projects": None,
    }


@pytest.mark.parametrize(
    "arguments",
    [{"limit": 101}, {"session_id": "s" * 129}, {"kind_prefix": "k" * 65}],
)
def test_job_events_rejects_unbounded_inputs_before_http(arguments):
    transport = FakeTransport()
    result = _server(transport, max_risk="safe").call_tool("job_events", arguments)

    assert (result.is_error, transport.calls) == (True, [])


def _workflow_archive(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    archive = allowed / "workflow.zip"
    archive.write_bytes(b"zip bytes")
    return allowed, archive


def test_workflow_upload_requires_explicit_roots(tmp_path):
    _allowed, archive = _workflow_archive(tmp_path)
    transport = FakeTransport()

    refused = _server(transport).call_tool(
        "workflow_upload", {"workflow_name": "wf", "archive_path": str(archive)}
    )

    assert refused.is_error is True
    assert "UMRS_MCP_UPLOAD_ROOTS" in refused.text
    assert transport.calls == []


def test_workflow_upload_refuses_paths_outside_roots(tmp_path, monkeypatch):
    allowed, _archive = _workflow_archive(tmp_path)
    outside = tmp_path / "outside.zip"
    outside.write_bytes(b"private")
    monkeypatch.setenv("UMRS_MCP_UPLOAD_ROOTS", str(allowed))
    transport = FakeTransport()

    refused = _server(transport).call_tool(
        "workflow_upload", {"workflow_name": "wf", "archive_path": str(outside)}
    )

    assert refused.is_error is True
    assert transport.calls == []


def test_workflow_upload_reads_only_an_allowed_archive(tmp_path, monkeypatch):
    allowed, archive = _workflow_archive(tmp_path)
    monkeypatch.setenv("UMRS_MCP_UPLOAD_ROOTS", str(allowed))
    transport = FakeTransport(body={"workflow_name": "wf"})

    accepted = _server(transport).call_tool(
        "workflow_upload", {"workflow_name": "wf", "archive_path": str(archive)}
    )

    assert accepted.is_error is False
    method, path, kwargs = transport.calls[0]
    assert method == "POST" and path == "/umrs/workflows/upload"
    assert b"zip bytes" in kwargs["content"]
    assert kwargs["content_type"].startswith("multipart/form-data; boundary=")


def test_workflow_upload_rejects_archive_that_grows_after_stat(tmp_path, monkeypatch):
    allowed, archive = _workflow_archive(tmp_path)
    monkeypatch.setenv("UMRS_MCP_UPLOAD_ROOTS", str(allowed))
    monkeypatch.setenv("UMRS_MCP_MAX_UPLOAD_BYTES", str(archive.stat().st_size))
    transport = FakeTransport()
    original_open = Path.open

    def grow_before_read(path, mode="r", *args, **kwargs):
        if path == archive and mode == "rb":
            with original_open(path, "ab") as destination:
                destination.write(b" oversized")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", grow_before_read)

    refused = _server(transport).call_tool(
        "workflow_upload", {"workflow_name": "wf", "archive_path": str(archive)}
    )

    assert refused.is_error is True
    assert "MCP upload limit" in refused.text
    assert transport.calls == []


def test_workflow_wait_returns_connection_failure_without_polling():
    transport = FakeTransport(0, {"error": "connection_failed"})
    server = _server(transport)

    result = server.call_tool("workflow_wait", {"execution_id": "run-1"})

    assert result.is_error is True
    assert "connection_failed" in result.text
    assert len(transport.calls) == 1


def test_invalid_workflow_policy_fails_mutation_closed(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    policy.write_text("not json", encoding="utf-8")
    monkeypatch.setenv("UMRS_WORKFLOW_POLICY_FILE", str(policy))
    transport = FakeTransport()

    denied = _server(transport).call_tool("workflow_run", {"workflow_name": "wf"})
    allowed = _server(transport).call_tool("workflow_list", {})

    assert denied.is_error is True
    assert "no request reached UMRS" in denied.text
    assert allowed.is_error is False
    assert len(transport.calls) == 1


@pytest.mark.parametrize(
    "location",
    [
        "read_only",
        "defaults",
        "defaults_container",
        "project",
        "agent",
        "projects_container",
        "agents_container",
    ],
)
@pytest.mark.parametrize(
    "value", ["false", "true", 0, 1, None, [], ["false"], {}, {"enabled": True}]
)
def test_non_boolean_read_only_policy_fails_closed(
    tmp_path, monkeypatch, location, value
):
    allowed, archive = _workflow_archive(tmp_path)
    monkeypatch.setenv("UMRS_MCP_UPLOAD_ROOTS", str(allowed))
    monkeypatch.setenv("UMRS_MCP_AGENT_ID", "agent-1")
    arguments = _read_only_mutation_arguments(archive)
    arguments["workflow_run"]["project_id"] = "project-1"
    policy_data = {
        "read_only": False,
        "defaults": {"run": True},
        "projects": {"project-1": {"run": True}},
        "agents": {"agent-1": {"run": True}},
    }
    if location == "read_only":
        policy_data["read_only"] = value
    elif location == "defaults_container":
        policy_data["defaults"] = [["run", value]]
    elif location == "defaults":
        policy_data["defaults"]["run"] = value
    elif location == "projects_container":
        policy_data["projects"] = [["project-1", {"run": value}]]
    elif location == "agents_container":
        policy_data["agents"] = [["agent-1", {"run": value}]]
    elif location == "project":
        policy_data["projects"]["project-1"]["run"] = value
    else:
        policy_data["agents"]["agent-1"]["run"] = value
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(policy_data), encoding="utf-8")
    monkeypatch.setenv("UMRS_WORKFLOW_POLICY_FILE", str(policy))
    transport = FakeTransport()
    server = _server(transport)

    _assert_mutations_denied(server, transport, arguments)

    allowed_result = server.call_tool("workflow_list", {})
    assert allowed_result.is_error is False
    assert len(transport.calls) == 1


def _read_only_mutation_arguments(archive):
    return {
        "job_cancel": {"job_id": "job-1"},
        "job_retry": {"job_id": "job-1"},
        "workflow_cancel": {"execution_id": "run-1"},
        "workflow_run": {"workflow_name": "wf"},
        "endpoint_provision": {"model": "model-1"},
        "endpoint_stop": {"job_id": "ep-1"},
        "mcp_invoke": {"tool": "registered-tool"},
        "knowledge_propose": {"graph_id": "graph-1", "reason": "missing fact"},
        "knowledge_ingest": {"sources": [], "proposal_id": "proposal-1"},
        "workflow_trigger": {"workflow_name": "wf"},
        "workflow_upload": {"workflow_name": "wf", "archive_path": str(archive)},
    }


def _assert_mutations_allowed(server, transport, arguments):
    for name, call_arguments in arguments.items():
        result = server.call_tool(name, call_arguments)
        assert result.is_error is False, (name, result.text)
    assert len(transport.calls) == len(arguments)


def _assert_mutations_denied(server, transport, arguments):
    for name, call_arguments in arguments.items():
        denied = server.call_tool(name, call_arguments)
        assert denied.is_error is True, name
        assert denied.structured_content["error"]["code"] == "policy_denied", name
        assert "read-only" in denied.structured_content["error"]["message"], name
        assert "no request reached UMRS" in denied.text, name
    assert transport.calls == []


def test_read_only_policy_denies_manual_mutations(tmp_path, monkeypatch):
    allowed, archive = _workflow_archive(tmp_path)
    monkeypatch.setenv("UMRS_MCP_UPLOAD_ROOTS", str(allowed))
    arguments = _read_only_mutation_arguments(archive)
    transport = FakeTransport()
    server = _server(transport)
    mutations = {operation.name for operation in server.operations if operation.risk == "elevated"}
    assert mutations == set(arguments)
    _assert_mutations_allowed(server, transport, arguments)

    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"read_only": True}), encoding="utf-8")
    monkeypatch.setenv("UMRS_WORKFLOW_POLICY_FILE", str(policy))
    transport = FakeTransport(body={"execution": {"status": "succeeded"}})
    server = _server(transport)
    _assert_mutations_denied(server, transport, arguments)

    for name, call_arguments in (
        ("workflow_list", {}),
        ("workflow_wait", {"execution_id": "run-1"}),
        ("job_plan", {"spec": {"script_path": "run.sh"}}),
    ):
        allowed_result = server.call_tool(name, call_arguments)
        assert allowed_result.is_error is False, (name, allowed_result.text)
    assert len(transport.calls) == 3


def test_mcp_initialize_tools_and_packaged_skill_resources():
    server = _server()
    initialized = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        }
    )
    assert initialized["result"]["protocolVersion"] == "2025-03-26"
    assert initialized["result"]["serverInfo"] == {"name": "umrs", "version": "1.0.0"}

    resources = server.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": {}}
    )["result"]["resources"]
    assert {
        f"umrs://skills/{topic}" for topic in SKILL_TOPICS
    } <= {
        item["uri"] for item in resources
    }
    assert "resultType" not in server.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "resources/list", "params": {}}
    )["result"]
    read = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "umrs://skills/workflows"},
        }
    )
    assert "workflow_plan" in read["result"]["contents"][0]["text"]
    assert "name: workflows" in read_skill("workflows")


def test_server_discovery_advertises_skills_extension():
    response = _server().handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "server/discover",
            "params": _modern_params(),
        }
    )["result"]

    assert "2026-07-28" in response["supportedVersions"]
    assert response["capabilities"]["resources"] == {}
    assert response["capabilities"]["extensions"] == {
        "io.modelcontextprotocol/skills": {}
    }
    assert response["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "umrs"
    assert response["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert response["resultType"] == "complete"
    assert (
        _server()
        .handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {"protocolVersion": "2026-07-28"},
            }
        )["result"]["protocolVersion"]
        == "2024-11-05"
    )


def test_modern_requests_require_metadata_and_return_versioned_results():
    server = _server()
    invalid_discovery = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "server/discover",
            "params": {
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                }
            },
        }
    )
    assert invalid_discovery["error"]["code"] == -32602

    tools = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": _modern_params(),
        }
    )["result"]
    assert tools["resultType"] == "complete"
    assert tools["cacheScope"] == "public"
    assert tools["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert tools["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "umrs"


def test_modern_discovery_accepts_optional_client_identity():
    params = _modern_params()
    del params["_meta"]["io.modelcontextprotocol/clientInfo"]
    response = _server().handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": params}
    )
    assert response["result"]["resultType"] == "complete"


def test_modern_tool_call_returns_protocol_envelope():
    result = _server().handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": _modern_params(name="workflow_list", arguments={}),
        }
    )["result"]

    assert result["resultType"] == "complete"
    assert result["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"


def _assert_manifest_resource_integrity(resource: dict[str, Any]) -> None:
    content = agent_skills.read_skill_resource(resource["uri"]).encode("utf-8")
    assert resource["size"] == len(content)
    assert resource["digest"] == f"sha256:{hashlib.sha256(content).hexdigest()}"


def test_skills_list_has_frontmatter_and_complete_resources():
    server = _server()
    entries = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "skills/list",
            "params": _modern_params(),
        }
    )["result"]["skills"]

    assert {entry["frontmatter"]["name"] for entry in entries} == set(SKILL_TOPICS)
    for entry in entries:
        assert entry["uri"] == f"skill://{entry['frontmatter']['name']}/SKILL.md"
        assert entry["resources"]


def test_skill_resource_manifests_match_raw_content():
    entries = agent_skills.list_skills()["skills"]
    for entry in entries:
        for resource in entry["resources"]:
            _assert_manifest_resource_integrity(resource)


def test_skills_get_and_resources_read_support_nested_reference():
    server = _server()
    uri = "skill://workflows/SKILL.md"
    fetched = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "skills/get",
            "params": _modern_params(uri=uri),
        }
    )["result"]
    assert fetched["skill"]["uri"] == uri
    assert fetched["resultType"] == "complete"

    reference = "skill://workflows/references/workflow-bundle.md"
    read = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": _modern_params(uri=reference),
        }
    )["result"]
    assert "workflow.json" in read["contents"][0]["text"]
    assert read["ttlMs"] == agent_skills.SKILL_CACHE_TTL_MS
    assert read["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"


def test_skills_list_pagination_and_unknown_uri_errors(monkeypatch):
    monkeypatch.setattr(agent_skills, "SKILL_PAGE_SIZE", 2)
    server = _server()
    first = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "skills/list",
            "params": _modern_params(),
        }
    )["result"]
    second = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "skills/list",
            "params": _modern_params(cursor=first["nextCursor"]),
        }
    )["result"]

    assert len(first["skills"]) == len(second["skills"]) == 2
    assert "nextCursor" not in second
    unknown = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "skills/get",
            "params": _modern_params(uri="skill://unknown/SKILL.md"),
        }
    )
    assert unknown["error"]["code"] == -32602
    assert server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "skills/list",
            "params": _modern_params(cursor="not-a-cursor"),
        }
    )["error"]["code"] == -32602
    assert server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": _modern_params(uri="skill://workflows/../unknown.md"),
        }
    )["error"]["code"] == -32602


def test_umrs_profile_supplies_mcp_url_and_token_without_r4(tmp_path, monkeypatch):
    config_home = tmp_path / "umrs"
    connections = config_home / "connections"
    connections.mkdir(parents=True)
    profile = connections / "rccs.json"
    profile.write_text(
        json.dumps(
            {
                "name": "rccs",
                "mode": "direct",
                "gateway_url": "https://gateway.example/rccs",
                "zmq": {"host": "127.0.0.1"},
            }
        ),
        encoding="utf-8",
    )
    profile.with_suffix(".token").write_text("synthetic-profile-token\n", encoding="utf-8")
    (config_home / "current_connection_profile").write_text("rccs\n", encoding="utf-8")
    monkeypatch.setenv("UMRS_CONFIG", str(config_home))
    monkeypatch.delenv("UMRS_GATEWAY_URL", raising=False)

    resolved = resolve_config()

    assert resolved.gateway_url == "https://gateway.example/rccs"
    assert resolved.api_key == "synthetic-profile-token"


def test_real_stdio_round_trip_has_only_json_on_stdout(tmp_path):
    env = os.environ.copy()
    env["UMRS_CONFIG"] = str(tmp_path / "umrs")
    env.pop("UMRS_GATEWAY_URL", None)
    requests = (
        "\n".join(
            (
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "resources/read",
                        "params": {"uri": "umrs://skills/compute"},
                    }
                ),
            )
        )
        + "\n"
    )

    completed = subprocess.run(
        [sys.executable, "-m", "umrs.agent_mcp.cli", "--gateway-url", "http://127.0.0.1:8000"],
        input=requests,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=True,
    )

    lines = completed.stdout.splitlines()
    assert len(lines) == 3
    messages = [json.loads(line) for line in lines]
    assert [message["id"] for message in messages] == [1, 2, 3]
    assert len(messages[1]["result"]["tools"]) == 39
    assert {"kg_find", "kg_search", "kg_path", "kg_lineage", "knowledge_query"} <= {
        tool["name"] for tool in messages[1]["result"]["tools"]
    }
    assert "endpoint_provision" in messages[2]["result"]["contents"][0]["text"]


def test_safe_default_and_explicit_elevated_inventory():
    safe = _server(max_risk="safe")
    safe_names = {operation.name for operation in safe.operations}
    elevated_names = {operation.name for operation in _server().operations}
    mutations = {
        "workflow_run",
        "workflow_cancel",
        "workflow_upload",
        "endpoint_provision",
        "endpoint_stop",
        "job_cancel",
        "job_retry",
        "knowledge_propose",
        "knowledge_ingest",
        "mcp_invoke",
    }
    assert (
        len(safe_names),
        len(elevated_names),
        mutations.isdisjoint(safe_names),
        mutations <= elevated_names,
        {"job_events", "job_receipt", "model_get", "workflow_executions"} <= safe_names,
    ) == (39, 50, True, True, True)


def test_nested_schema_validation_sends_no_http_request():
    transport = FakeTransport()
    result = _server(transport).call_tool(
        "workflow_run", {"workflow_name": "relax", "parameters": []}
    )

    assert result.is_error is True
    assert "type validation" in result.text
    assert transport.calls == []


def test_bounded_errors_keep_typed_correlation_metadata():
    transport = FakeTransport(
        403,
        {"data": "x" * 2000},
        platform_error_code="workflows.plan_required",
        request_id="request-large",
    )
    result = _server(transport, budget=1000).call_tool("workflow_list", {})

    assert result.is_error is True
    assert result.structured_content["error"] == "response_too_large"
    assert result.structured_content["platform_error_code"] == "workflows.plan_required"
    assert result.structured_content["request_id"] == "request-large"
    assert len(result.text) <= 1000


def test_bounded_mutation_preserves_reconciliation_handles():
    payload = {"execution_id": "exec-1", "durable_job_id": "job-1", "data": "x" * 2000}
    transport = FakeTransport(200, payload)
    result = _server(transport, budget=1000).call_tool(
        "workflow_run", {"workflow_name": "relax", "parameters": {}}
    )

    assert result.structured_content["gateway_ok"] is True
    assert result.structured_content["reconciliation"] == {
        "execution_id": "exec-1",
        "durable_job_id": "job-1",
    }
    assert len(result.text) <= 1000


def test_real_stdio_tool_call_reaches_the_authenticated_gateway(tmp_path):
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), WorkflowGatewayHandler)
    gateway.received = []
    thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    thread.start()
    env = os.environ.copy()
    env["UMRS_CONFIG"] = str(tmp_path / "umrs")
    env["UMRS_GATEWAY_URL"] = f"http://127.0.0.1:{gateway.server_port}"
    env["UMRS_API_KEY"] = "stdio-test-token"
    env["UMRS_API_PREFIX"] = "/gw"
    request = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "workflow_list", "arguments": {}},
        }
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "umrs.agent_mcp.cli"],
            input=request + "\n",
            text=True,
            capture_output=True,
            env=env,
            timeout=15,
            check=True,
        )
    finally:
        gateway.shutdown()
        gateway.server_close()
        thread.join(timeout=5)

    response = json.loads(completed.stdout)
    result = response["result"]
    assert result["isError"] is False
    assert "resultType" not in result
    assert result["structuredContent"] == {
        "ok": True,
        "http_status": 200,
        "platform_error_code": None,
        "request_id": "stdio-request",
        "result": {"workflows": []},
    }
    assert gateway.received == [("/gw/workflows", "Bearer stdio-test-token")]
