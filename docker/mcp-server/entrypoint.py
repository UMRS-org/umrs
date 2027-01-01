"""Run one packaged MCP server under the UMRS front-end launch contract.

The image deliberately has no runtime dependencies beyond Python. The small
``echo`` server is useful for checking an installation without credentials or
network access. UMRS discovers and calls tools at ``/tools`` and
``/tools/call``; JSON-RPC is available at the launcher's root endpoint.
"""

from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_MAX_REQUEST_BYTES = 1024 * 1024
_PROTOCOL_VERSION = "2024-11-05"
_SUPPORTED_PROTOCOL_VERSIONS = frozenset(("2024-11-05", "2025-03-26", "2025-06-18"))
_ECHO_TOOL = {
    "name": "echo",
    "description": "Return the supplied text unchanged.",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    },
}
_PACKAGED_SERVERS = {"echo": "A small credential-free MCP echo server."}


class EntrypointError(RuntimeError):
    """A startup error whose class name is safe to show to an operator."""


class ServerSelectionError(EntrypointError):
    """The launcher selected no packaged server or an unknown one."""


class RequestError(ValueError):
    """An invalid JSON-RPC request."""


def _select_server(name: str) -> str:
    selected = name.strip()
    if not selected:
        raise ServerSelectionError("MCP_SERVER_NAME is empty; packaged servers: echo")
    if selected not in _PACKAGED_SERVERS:
        raise ServerSelectionError(
            f"unknown packaged MCP server {selected!r}; packaged servers: echo"
        )
    return selected


def _parse_port(raw: str) -> int:
    try:
        port = int(raw)
    except ValueError as exc:
        raise EntrypointError("MCP_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise EntrypointError("MCP_PORT must be between 1 and 65535")
    return port


def _read_credentials(raw_path: str | None) -> None:
    """Validate the launcher's optional JSON credential file without logging it."""
    if not raw_path:
        return
    try:
        credentials = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EntrypointError(
            f"MCP_CREDENTIALS_FILE could not be read: {type(exc).__name__}"
        ) from exc
    if not isinstance(credentials, dict):
        raise EntrypointError("MCP_CREDENTIALS_FILE must contain a JSON object")


def _initialize(params: Any) -> dict[str, Any]:
    requested = params.get("protocolVersion") if isinstance(params, dict) else None
    version = requested if requested in _SUPPORTED_PROTOCOL_VERSIONS else _PROTOCOL_VERSION
    return {
        "protocolVersion": version,
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "echo", "version": "1.0.0"},
    }


def _call_tool(params: Any) -> dict[str, Any]:
    if not isinstance(params, dict) or params.get("name") != "echo":
        raise RequestError("unknown tool; packaged tools: echo")
    arguments = params.get("arguments", {})
    text = arguments.get("text") if isinstance(arguments, dict) else None
    if not isinstance(text, str):
        raise RequestError("echo requires a string arguments.text")
    return {"content": [{"type": "text", "text": text}], "isError": False}


class EchoMcpServer:
    """The JSON-RPC surface of the packaged echo server."""

    def handle(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(message, -32600, "request must be a JSON-RPC 2.0 object")
        method = message.get("method")
        if method == "notifications/initialized":
            return None
        handlers = {
            "initialize": _initialize,
            "ping": lambda _params: {},
            "tools/list": lambda _params: {"tools": [_ECHO_TOOL]},
            "tools/call": _call_tool,
        }
        handler = handlers.get(method)
        if handler is None:
            return self._error(message, -32601, f"method not found: {method}")
        try:
            result = handler(message.get("params", {}))
        except RequestError as exc:
            return self._error(message, -32602, str(exc))
        if message.get("id") is None:
            return None
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    @staticmethod
    def _error(message: Any, code: int, text: str) -> dict[str, Any]:
        request_id = message.get("id") if isinstance(message, dict) else None
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": text},
        }


class McpHttpServer(ThreadingHTTPServer):
    """A threaded server so a health probe never waits behind an MCP call."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], dispatcher: EchoMcpServer) -> None:
        self.dispatcher = dispatcher
        super().__init__(address, McpRequestHandler)


class McpRequestHandler(BaseHTTPRequestHandler):
    """Health and JSON-RPC over HTTP; no request data is written to disk."""

    server: McpHttpServer

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(200, {"status": "ok", "server": "echo"})
        elif path == "/tools":
            self._send_json(200, {"tools": [_ECHO_TOOL]})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if urlsplit(self.path).path not in ("/", "/tools/call"):
            self._send_json(404, {"error": "not found"})
            return
        try:
            message = self._read_json()
        except (RequestError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        response = self.server.dispatcher.handle(message)
        if response is None:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send_json(200, response)

    def _read_json(self) -> Any:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise RequestError("invalid Content-Length") from exc
        if not 0 < length <= _MAX_REQUEST_BYTES:
            raise RequestError("request body must be between 1 byte and 1 MiB")
        return json.loads(self.rfile.read(length))

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *args: Any) -> None:
        """Do not write access logs outside the launcher's captured output."""


def main() -> int:
    try:
        _select_server(os.environ.get("MCP_SERVER_NAME", ""))
        port = _parse_port(os.environ.get("MCP_PORT", "8000"))
        _read_credentials(os.environ.get("MCP_CREDENTIALS_FILE"))
        server = McpHttpServer(("0.0.0.0", port), EchoMcpServer())
    except (EntrypointError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
