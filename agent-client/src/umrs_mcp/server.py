"""Official MCP SDK server exposing manifest-generated UMRS operations."""

from __future__ import annotations

import json
from typing import Any

import httpx
from mcp import MCPError
from mcp.server import NotificationOptions, Server
from mcp.server.stdio import stdio_server as lowlevel_stdio_server
from mcp.types import (
    INVALID_PARAMS,
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)

from . import __version__
from .config import MCPConfig
from .gateway import GatewayClient, GatewayResult
from .manifest import Operation, argument_problem, build_operations, load_contract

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


def _oversized_payload(result: GatewayResult, original: str, budget: int) -> dict[str, Any]:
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


def _bounded_oversized_result(payload: dict[str, Any], budget: int) -> tuple[dict[str, Any], str]:
    text = json.dumps(payload, indent=2)
    if len(text) <= budget:
        return payload, text
    payload["reconciliation"] = {}
    payload["message"] = "Use safe reads to reconcile; no request was retried."
    text = json.dumps(payload, indent=2)
    if len(text) <= budget:
        return payload, text
    minimal = {"ok": False, "error": "response_too_large", "http_status": payload["http_status"]}
    return minimal, json.dumps(minimal, indent=2)


class UMRSApplication:
    """One isolated MCP application with no durable client-side state."""

    def __init__(
        self, config: MCPConfig, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.config = config
        self.client = GatewayClient(config, transport)
        operations, self.skipped_operations = build_operations(
            *load_contract(), max_risk=config.max_risk
        )
        self.operations = {operation.name: operation for operation in operations}
        self.mcp = Server(
            "umrs",
            version=__version__,
            on_list_tools=self.list_tools,
            on_call_tool=self.call_tool,
        )

    async def list_tools(
        self, _context: Any, _params: PaginatedRequestParams | None
    ) -> ListToolsResult:
        """Advertise the exact generated JSON Schema for every visible tool."""
        tools = [
            Tool(
                name=operation.name,
                description=operation.description,
                input_schema=operation.input_schema,
            )
            for operation in self.operations.values()
        ]
        return ListToolsResult(tools=tools)

    async def call_tool(self, _context: Any, params: CallToolRequestParams) -> CallToolResult:
        """Dispatch one validated call, returning failures as tool results."""
        operation = self.operations.get(params.name)
        if operation is None:
            raise MCPError(INVALID_PARAMS, f"Unknown or disabled UMRS tool: {params.name}")
        return await self.invoke(operation, params.arguments or {})

    async def invoke(self, operation: Operation, arguments: dict[str, Any]) -> CallToolResult:
        """Validate arguments before the only gateway request."""
        problem = argument_problem(operation, arguments)
        if problem:
            return self._tool_error("invalid_arguments", problem)
        try:
            path, query, body = operation.split(arguments)
        except ValueError as exc:
            return self._tool_error("invalid_path_argument", str(exc))
        result = await self.client.request(
            operation.method, path, params=query or None, json_body=body
        )
        return self._result(result)

    def _result(self, result: GatewayResult) -> CallToolResult:
        payload = result.payload()
        text = json.dumps(payload, indent=2, default=str)
        if len(text) > self.config.output_char_budget:
            payload = _oversized_payload(result, text, self.config.output_char_budget)
            payload, text = _bounded_oversized_result(payload, self.config.output_char_budget)
            return self._call_result(payload, text, is_error=True)
        return self._call_result(payload, text, is_error=not result.ok)

    def _tool_error(self, code: str, message: str) -> CallToolResult:
        payload = {"ok": False, "error": code, "message": message}
        return self._call_result(payload, json.dumps(payload, indent=2), is_error=True)

    @staticmethod
    def _call_result(payload: dict[str, Any], text: str, is_error: bool) -> CallToolResult:
        return CallToolResult(
            content=[TextContent(type="text", text=text)],
            structured_content=payload,
            isError=is_error,
        )


async def run_stdio(config: MCPConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
    """Serve MCP over stdin/stdout; logs must remain on stderr."""
    application = UMRSApplication(config, transport)
    async with lowlevel_stdio_server() as (read_stream, write_stream):
        await application.mcp.run(
            read_stream,
            write_stream,
            application.mcp.create_initialization_options(
                notification_options=NotificationOptions(tools_changed=False)
            ),
        )
