from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from typing import Any

import pytest
from umrs.agent_mcp.config import MCPConfig, resolve_config
from umrs.agent_mcp.http import GatewayTransport, gateway_path
from umrs.agent_mcp.server import UMRSAgentMCPServer
from umrs.agent_mcp.skills import SKILL_TOPICS, read_skill


class FakeTransport:
    def __init__(self, status: int = 200, body: Any = None):
        self.status = status
        self.body = {"status": "ok"} if body is None else body
        self.calls = []

    def request(self, method: str, path: str, **kwargs: Any):
        self.calls.append((method, path, kwargs))
        from umrs.agent_mcp.http import HTTPResult

        return HTTPResult(self.status, self.body)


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


def _server(transport: FakeTransport | None = None) -> UMRSAgentMCPServer:
    return UMRSAgentMCPServer(
        MCPConfig("https://gateway.example/rccs", "synthetic-token"),
        transport or FakeTransport(),
    )


def test_inventory_covers_umrs_agent_capabilities_without_companion_only_tools():
    server = _server()
    names = {operation.name for operation in server.operations}

    assert {
        "job_list",
        "job_events",
        "workflow_list",
        "workflow_plan",
        "workflow_run",
        "workflow_upload",
        "endpoint_provision",
        "model_list",
        "rag_query",
        "knowledge_query",
        "knowledge_propose",
        "knowledge_ingest",
        "mcp_invoke",
        "skill_get",
    } <= names
    assert len(names) == 41
    assert "workflow_commit" not in names
    assert "rag_upload" not in names
    assert "knowledge_proposal_decide" not in names
    assert server.skipped_operations["workflow_commit"] == "scope is not mcp-eligible"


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
    assert "HTTP 409" in result.text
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


def test_http_transport_sends_bearer_and_agent_actor_without_printing_token(monkeypatch):
    captured = []
    raw = io.BytesIO(b'{"server_ready": true}')

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return raw.getvalue()

    def open(request, timeout):
        captured.append((request, timeout))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", open)
    transport = GatewayTransport(MCPConfig("https://gateway.example/rccs", "secret"))

    result = transport.request("GET", "/umrs/jobs", params={"limit": 2})

    assert result.body == {"server_ready": True}
    request, timeout = captured[0]
    assert request.full_url == "https://gateway.example/rccs/gw/jobs?limit=2"
    assert request.get_header("Authorization") == "Bearer secret"
    assert request.get_header("X-r4-actor") == "agent"
    assert timeout == 30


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
    assert {item["uri"] for item in resources} == {
        f"umrs://skills/{topic}" for topic in SKILL_TOPICS
    }
    read = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "umrs://skills/workflows"},
        }
    )
    assert "workflow_plan" in read["result"]["contents"][0]["text"]
    assert "name: umrs-workflows" in read_skill("workflows")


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
    assert len(messages[1]["result"]["tools"]) == 41
    assert "endpoint_provision" in messages[2]["result"]["contents"][0]["text"]
