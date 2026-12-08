"""UMRS-owned, R4-independent MCP stdio server."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from umrs_protocol.workflows import WORKFLOW_TERMINAL_STATUSES

from .config import MCPConfig
from .http import GatewayTransport, HTTPResult, multipart_archive
from .manual_operations import manual_operations
from .operations import Operation, argument_problem, build_operations, load_contract
from .policy import load_policy
from .skills import platform_guide, read_skill, skill_resources


@dataclass(frozen=True)
class ToolResult:
    text: str
    is_error: bool = False
    structured_content: dict[str, Any] | None = None

    def to_mcp(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "content": [{"type": "text", "text": self.text}],
            "isError": self.is_error,
        }
        if self.structured_content is not None:
            result["structuredContent"] = self.structured_content
        return result


_RECONCILIATION_FIELDS = ("execution_id", "durable_job_id", "job_id", "plan_id")


def _bounded_metadata(value: Any) -> str | int | None:
    if isinstance(value, (str, int)) and len(str(value)) <= 128:
        return value
    return None


def _bounded_identifiers(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        return {}
    result = {}
    for name in _RECONCILIATION_FIELDS:
        value = _bounded_metadata(body.get(name))
        if value is not None:
            result[name] = value
        if len(result) == 2:
            break
    return result


def _oversized_payload(
    result: HTTPResult, original: str, budget: int
) -> dict[str, Any]:
    body = result.body if result.ok else {}
    return {
        "ok": False,
        "gateway_ok": result.ok,
        "error": "response_too_large",
        "http_status": result.status,
        "platform_error_code": _bounded_metadata(result.platform_error_code),
        "request_id": _bounded_metadata(result.request_id),
        "original_characters": len(original),
        "output_char_budget": budget,
        "reconciliation": _bounded_identifiers(body),
        "message": (
            "Response content withheld; no request was retried. Use safe reads and any "
            "preserved identifiers to reconcile before another mutation."
        ),
    }


def _bounded_oversized_result(
    payload: dict[str, Any], budget: int
) -> tuple[dict[str, Any], str]:
    text = json.dumps(payload, indent=2)
    if len(text) <= budget:
        return payload, text
    payload["reconciliation"] = {}
    payload["message"] = "Use safe reads to reconcile; no request was retried."
    text = json.dumps(payload, indent=2)
    if len(text) <= budget:
        return payload, text
    minimal = {
        "ok": False,
        "error": "response_too_large",
        "http_status": payload["http_status"],
    }
    return minimal, json.dumps(minimal, indent=2)


class UMRSAgentMCPServer:
    name = "umrs"
    version = "1.0.0"
    protocol_versions = ("2025-06-18", "2025-03-26", "2024-11-05")

    def __init__(self, config: MCPConfig, transport: Any = None):
        self.config = config
        self.transport = transport or GatewayTransport(config)
        generated, self.skipped_operations = build_operations(
            *load_contract(), max_risk=config.max_risk
        )
        additional = manual_operations(generated)
        allowed = generated + [
            operation
            for operation in additional
            if config.max_risk == "elevated" or operation.risk == "safe"
        ]
        self._operations = {operation.name: operation for operation in allowed}

    @property
    def operations(self) -> list[Operation]:
        return list(self._operations.values())

    def _format(self, result: HTTPResult) -> ToolResult:
        payload = result.payload()
        text = json.dumps(payload, indent=2, default=str)
        if len(text) > self.config.output_char_budget:
            payload = _oversized_payload(result, text, self.config.output_char_budget)
            payload, text = _bounded_oversized_result(
                payload, self.config.output_char_budget
            )
            return ToolResult(text, is_error=True, structured_content=payload)
        return ToolResult(text, is_error=not result.ok, structured_content=payload)

    def _policy_denied(self, name: str, arguments: dict[str, Any]) -> ToolResult | None:
        parameters = arguments.get("parameters")
        project_id = arguments.get("project_id")
        if isinstance(parameters, dict):
            project_id = project_id or parameters.get("project_id")
        policy = load_policy(project_id, os.environ.get("UMRS_MCP_AGENT_ID"))
        if policy.get(name, False):
            return None
        return ToolResult(
            json.dumps(
                {
                    "error": "policy_denied",
                    "operation": name,
                    "surface": "umrs_mcp.local_policy",
                    "message": (
                        "Disabled by UMRS_WORKFLOW_POLICY_FILE; no request reached UMRS. "
                        "This local veto is not a server authorization decision."
                    ),
                },
                indent=2,
            ),
            is_error=True,
        )

    def _request(
        self,
        operation: Operation,
        arguments: dict[str, Any],
    ) -> ToolResult:
        problem = argument_problem(operation, arguments)
        if problem:
            return ToolResult(problem, is_error=True)
        if operation.policy_operation:
            denied = self._policy_denied(operation.policy_operation, arguments)
            if denied:
                return denied
        try:
            path, query, body = operation.split(arguments)
        except (KeyError, ValueError) as exc:
            return ToolResult(f"Invalid arguments for {operation.name}: {exc}", True)
        result = self.transport.request(
            operation.method, path, params=query or None, json_body=body
        )
        return self._format(result)

    def _custom_call(self, name: str, arguments: dict[str, Any]) -> ToolResult | None:
        if name == "platform_guide":
            return self._guide(arguments)
        if name == "endpoint_list":
            return self._endpoint_list(arguments)
        if name == "workflow_wait":
            return self._workflow_wait(arguments)
        if name == "workflow_upload":
            return self._workflow_upload(arguments)
        return None

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        operation = self._operations.get(name)
        if operation is None:
            return ToolResult(f"Unknown tool: {name}", True)
        if not isinstance(arguments, dict):
            return ToolResult("Tool arguments must be a JSON object", True)
        try:
            custom = self._custom_call(name, arguments)
            if custom is not None:
                return custom
            if name == "mcp_invoke":
                arguments = {"arguments": {}, **arguments}
            return self._request(operation, arguments)
        except Exception as exc:  # noqa: BLE001 — one tool failure must not kill stdio MCP
            return ToolResult(f"Tool execution failed: {exc}", True)

    def _guide(self, arguments: dict[str, Any]) -> ToolResult:
        unexpected = set(arguments) - {"topic"}
        if unexpected:
            return ToolResult(f"Unexpected guide arguments: {sorted(unexpected)}", True)
        try:
            return ToolResult(platform_guide(arguments.get("topic", "all")))
        except ValueError as exc:
            return ToolResult(str(exc), True)

    def _endpoint_list(self, arguments: dict[str, Any]) -> ToolResult:
        operation = self._operations["endpoint_list"]
        problem = argument_problem(operation, arguments)
        if problem:
            return ToolResult(problem, True)
        include_stopped = bool(arguments.get("include_stopped", False))
        model = arguments.get("model")
        status_filter = arguments.get("status_filter")
        all_projects = arguments.get("all_projects")
        path = (
            "/umrs/endpoints"
            if any((include_stopped, status_filter, all_projects))
            else "/umrs/endpoints/active"
        )
        params = {
            "model": model,
            "include_stopped": include_stopped,
            "status_filter": status_filter,
            "all_projects": all_projects,
        }
        result = self.transport.request("GET", path, params=params)
        if not 200 <= result.status < 400:
            return self._format(result)
        if not include_stopped or not model:
            return self._format(result)
        return self._format(self._filter_endpoint_model(result, str(model)))

    def _filter_endpoint_model(self, result: HTTPResult, model: str) -> HTTPResult:
        body = result.body
        endpoints = body.get("endpoints", []) if isinstance(body, dict) else []
        visible = [
            endpoint
            for endpoint in endpoints
            if model
            in (
                endpoint.get("model"),
                endpoint.get("served_model_name"),
                (endpoint.get("metadata") or {}).get("served_model_name"),
            )
        ]
        return HTTPResult(
            result.status, {**body, "endpoints": visible, "total": len(visible)}
        )

    @staticmethod
    def _wait_timeout(arguments: dict[str, Any]) -> int | None:
        try:
            timeout = int(arguments.get("timeout_sec", 300))
        except (TypeError, ValueError):
            return None
        return timeout if 0 <= timeout <= 3600 else None

    @staticmethod
    def _execution_status(body: Any) -> str:
        execution = body.get("execution", {}) if isinstance(body, dict) else {}
        return str(execution.get("status", ""))

    def _workflow_wait(self, arguments: dict[str, Any]) -> ToolResult:
        operation = self._operations["workflow_wait"]
        problem = argument_problem(operation, arguments)
        if problem:
            return ToolResult(problem, True)
        denied = self._policy_denied("wait", arguments)
        if denied:
            return denied
        timeout = self._wait_timeout(arguments)
        if timeout is None:
            return ToolResult("timeout_sec must be between 0 and 3600", True)
        deadline = time.monotonic() + timeout
        execution_id = arguments["execution_id"]
        while True:
            path, _query, _body = operation.split({"execution_id": execution_id})
            result = self.transport.request("GET", path)
            if not 200 <= result.status < 400:
                return self._format(result)
            if self._execution_status(result.body) in WORKFLOW_TERMINAL_STATUSES:
                return self._format(result)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return ToolResult(
                    f"Timed out waiting for execution {execution_id}", True
                )
            time.sleep(min(1.0, remaining))

    def _upload_roots(self) -> list[Path]:
        raw = os.environ.get("UMRS_MCP_UPLOAD_ROOTS", "")
        return [
            Path(item).expanduser().resolve() for item in raw.split(os.pathsep) if item
        ]

    def _allowed_archive(self, raw_path: str) -> Path:
        path = Path(raw_path).expanduser().resolve()
        roots = self._upload_roots()
        if not roots:
            raise ValueError(
                "workflow_upload requires UMRS_MCP_UPLOAD_ROOTS to name allowed directories"
            )
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError(
                "archive_path is outside every UMRS_MCP_UPLOAD_ROOTS directory"
            )
        if not path.is_file():
            raise ValueError(f"Workflow archive is not a file: {path}")
        maximum = int(
            os.environ.get("UMRS_MCP_MAX_UPLOAD_BYTES", str(50 * 1024 * 1024))
        )
        if path.stat().st_size > maximum:
            raise ValueError(
                f"Workflow archive exceeds the {maximum}-byte MCP upload limit"
            )
        return path

    def _workflow_upload(self, arguments: dict[str, Any]) -> ToolResult:
        operation = self._operations["workflow_upload"]
        problem = argument_problem(operation, arguments)
        if problem:
            return ToolResult(problem, True)
        denied = self._policy_denied("upload", arguments)
        if denied:
            return denied
        try:
            path = self._allowed_archive(arguments["archive_path"])
            archive = path.read_bytes()
        except (OSError, ValueError) as exc:
            return ToolResult(str(exc), True)
        content, content_type = multipart_archive(
            workflow_name=arguments["workflow_name"],
            archive_name=path.name,
            archive=archive,
        )
        result = self.transport.request(
            "POST", operation.path, content=content, content_type=content_type
        )
        return self._format(result)

    def _capabilities(self) -> dict[str, Any]:
        return {"tools": {}, "resources": {}}

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        version = requested if requested in self.protocol_versions else "2024-11-05"
        return {
            "protocolVersion": version,
            "capabilities": self._capabilities(),
            "serverInfo": {"name": self.name, "version": self.version},
        }

    def _handle_request(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [operation.to_mcp_tool() for operation in self.operations]}
        if method == "tools/call":
            return self.call_tool(
                params.get("name", ""), params.get("arguments", {})
            ).to_mcp()
        if method == "resources/list":
            return {"resources": skill_resources()}
        if method == "resources/read":
            uri = params.get("uri", "")
            topic = uri.removeprefix("umrs://skills/")
            text = read_skill(topic)
            return {
                "contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]
            }
        raise ValueError(f"Method not found: {method}")

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method", "")
        message_id = message.get("id")
        if method.startswith("notifications/"):
            return None
        if message_id is None:
            return None
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": message_id,
                "error": {"code": -32602, "message": "params must be an object"},
            }
        try:
            result = self._handle_request(method, params)
            return {"jsonrpc": "2.0", "id": message_id, "result": result}
        except ValueError as exc:
            code = -32601 if str(exc).startswith("Method not found:") else -32602
            return {
                "jsonrpc": "2.0",
                "id": message_id,
                "error": {"code": code, "message": str(exc)},
            }

    def run_stdio(self) -> None:
        for line in sys.stdin:
            try:
                message = json.loads(line)
                if not isinstance(message, dict):
                    raise ValueError("MCP message must be a JSON object")  # noqa: TRY004
                response = self.handle_message(message)
            except (json.JSONDecodeError, ValueError) as exc:
                response = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": str(exc)},
                }
            if response is not None:
                sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
                sys.stdout.flush()
