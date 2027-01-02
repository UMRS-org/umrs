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
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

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
_MODEL_LIST_TOOL = {
    "name": "model_list",
    "description": "List models visible to the current user.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "scope": {
                "description": "Filter by scope",
                "enum": ["system", "project", "user"],
                "title": "ModelScope",
                "type": "string",
            },
            "model_type": {
                "description": "Filter by type",
                "enum": ["llm", "embedding", "vision", "reranker", "ocr", "vlm", "science"],
                "title": "ModelType",
                "type": "string",
            },
            "status": {
                "description": "Filter by status",
                "enum": ["staging", "available", "deprecated"],
                "title": "ModelStatus",
                "type": "string",
            },
            "project_id": {"type": "string", "description": "Filter by project"},
            "limit": {
                "default": 100,
                "description": "Max results",
                "maximum": 1000,
                "minimum": 1,
                "type": "integer",
            },
            "offset": {
                "default": 0,
                "description": "Pagination offset",
                "minimum": 0,
                "type": "integer",
            },
        },
        "required": [],
        "additionalProperties": False,
    },
}
_JOB_LIST_TOOL = {
    "name": "job_list",
    "description": "List jobs with optional filters, newest first.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "project_id": {"type": "string", "description": "Filter by project ID"},
            "status": {"type": "string", "description": "Filter by status"},
            "job_type": {"type": "string", "description": "Filter by job type"},
            "limit": {
                "default": 100,
                "description": "Max results to return",
                "maximum": 1000,
                "minimum": 1,
                "type": "integer",
            },
            "offset": {
                "default": 0,
                "description": "Offset for pagination",
                "minimum": 0,
                "type": "integer",
            },
            "cursor": {
                "type": "string",
                "description": "next_cursor of the previous page (not with offset)",
            },
            "fields": {
                "type": "string",
                "description": "Comma-separated columns to return (job_id always kept)",
            },
            "summary": {
                "default": False,
                "description": "Counts by status and type instead of rows",
                "type": "boolean",
            },
        },
        "required": [],
        "additionalProperties": False,
    },
}
_RAG_QUERY_TOOL = {
    "name": "rag_query",
    "description": "Query the project document corpus.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "filters": {
                "additionalProperties": True,
                "type": "object",
                "description": "Metadata filters",
            },
            "include_sources": {
                "default": True,
                "description": "Include source documents",
                "type": "boolean",
            },
            "project_id": {"description": "Project ID", "type": "string"},
            "query": {"description": "Query text", "type": "string"},
            "threshold": {
                "maximum": 1.0,
                "minimum": 0.0,
                "type": "number",
                "description": (
                    "Legacy absolute similarity cut (top_k at or above it). Unset "
                    "(ADR-093 D-3): the adaptive cut and calibrated sufficiency"
                ),
            },
            "top_k": {
                "default": 5,
                "description": (
                    "Most passages: k in threshold mode. In adaptive mode the cut's "
                    "k_max (capped at 12) when sent with a value other than the legacy "
                    "default 5, which every pre-ADR-093 client serializes; unset or the "
                    "legacy default means the site's UMRS_RAG_FINAL_K_MAX"
                ),
                "maximum": 20.0,
                "minimum": 1.0,
                "type": "integer",
            },
        },
        "required": ["project_id", "query"],
        "additionalProperties": False,
    },
}
_SERVER_TOOLS = {
    "default-platform-tools": [_MODEL_LIST_TOOL, _JOB_LIST_TOOL],
    "default-rag-search": [_RAG_QUERY_TOOL],
}
_API_TOOLS = (*_SERVER_TOOLS["default-platform-tools"], *_SERVER_TOOLS["default-rag-search"])
_PACKAGED_SERVERS = {
    "echo": "A small credential-free MCP echo server.",
    "default-platform-tools": "Read-only UMRS model and job listings.",
    "default-rag-search": "Read-only UMRS document search.",
}
_API_ROUTES = {
    "model_list": ("GET", "/umrs/models"),
    "job_list": ("GET", "/umrs/jobs"),
    "rag_query": ("POST", "/umrs/rag/query"),
}
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_API_TIMEOUT_SECONDS = 30.0
_LOOPBACK_HOSTS = frozenset(("localhost", "127.0.0.1", "::1"))


class EntrypointError(RuntimeError):
    """A startup error whose class name is safe to show to an operator."""


class ServerSelectionError(EntrypointError):
    """The launcher selected no packaged server or an unknown one."""


class RequestError(ValueError):
    """An invalid JSON-RPC request."""


def _select_server(name: str) -> str:
    selected = name.strip()
    packaged = ", ".join(_PACKAGED_SERVERS)
    if not selected:
        raise ServerSelectionError(f"MCP_SERVER_NAME is empty; packaged servers: {packaged}")
    if selected not in _PACKAGED_SERVERS:
        raise ServerSelectionError(
            f"unknown packaged MCP server {selected!r}; packaged servers: {packaged}"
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


def _read_credentials(raw_path: str | None) -> dict[str, Any] | None:
    """Validate the launcher's optional JSON credential file without logging it."""
    if not raw_path:
        return None
    try:
        credentials = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EntrypointError(
            f"MCP_CREDENTIALS_FILE could not be read: {type(exc).__name__}"
        ) from exc
    if not isinstance(credentials, dict):
        raise EntrypointError("MCP_CREDENTIALS_FILE must contain a JSON object")
    return credentials


class ToolError(RuntimeError):
    """An API or credential failure safe to return as a tool error."""


def _credential(credentials: dict[str, Any], names: tuple[str, ...]) -> str:
    for name in names:
        value = credentials.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _api_credentials(credentials: dict[str, Any]) -> tuple[str, str]:
    url = _credential(
        credentials,
        ("url", "base_url", "api_url", "gateway_url", "umrs_url", "UMRS_API_URL"),
    )
    token = _credential(
        credentials,
        ("token", "api_key", "access_token", "jwt", "UMRS_API_KEY", "UMRS_JWT"),
    )
    if not url:
        raise ToolError("UMRS API credential is missing: an API URL is required")
    if not token:
        raise ToolError("UMRS API credential is missing: a bearer token is required")
    _validate_api_url(url)
    return url.rstrip("/"), token


def _validate_api_url(url: str) -> None:
    parsed = urlsplit(url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolError("UMRS API credential URL must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ToolError("UMRS API credential URL must not contain credentials, a query or fragment")
    if parsed.scheme != "https" and parsed.hostname not in _LOOPBACK_HOSTS:
        raise ToolError("UMRS API credential URL must use HTTPS except on loopback")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_API_OPENER = build_opener(_NoRedirect)


def _api_url(base_url: str, path: str) -> str:
    """Join a gateway or direct-API base URL without accepting a tool URL."""
    base_path = urlsplit(base_url).path.rstrip("/")
    suffix = path.removeprefix("/umrs") if base_path.endswith(("/gw", "/umrs")) else path
    return base_url + suffix


def _argument_problem(tool: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    schema = tool["inputSchema"]
    properties = schema["properties"]
    unexpected = sorted(set(arguments) - set(properties))
    missing = [name for name in schema.get("required", []) if name not in arguments]
    if unexpected:
        return f"unexpected argument(s): {', '.join(unexpected)}"
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    problems = (
        _value_problem(name, value, properties[name].get("type"))
        for name, value in arguments.items()
    )
    return next((problem for problem in problems if problem), None)


def _value_problem(name: str, value: Any, expected: str | None) -> str | None:
    checks = {
        "string": (str, "a string"),
        "integer": (int, "an integer"),
        "number": ((int, float), "a number"),
        "boolean": (bool, "a boolean"),
        "object": (dict, "an object"),
    }
    if expected not in checks:
        return None
    python_type, description = checks[expected]
    valid = isinstance(value, python_type)
    if expected in ("integer", "number"):
        valid = valid and not isinstance(value, bool)
    return None if valid else f"argument {name} must be {description}"


def _api_request(
    base_url: str, token: str, name: str, arguments: dict[str, Any]
) -> Any:
    method, path = _API_ROUTES[name]
    url = _api_url(base_url, path)
    body = None
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    query, body = _api_request_payload(method, arguments)
    url += query
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=body, headers=headers, method=method)
    try:
        response = _API_OPENER.open(request, timeout=_API_TIMEOUT_SECONDS)
        with response:
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
            status = response.status
    except HTTPError as exc:
        raise ToolError(f"UMRS API request failed with HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ToolError("UMRS API request failed: connection error") from exc
    return _api_response(raw, status)


def _api_request_payload(
    method: str, arguments: dict[str, Any]
) -> tuple[str, bytes | None]:
    if method != "GET":
        return "", json.dumps(arguments, separators=(",", ":")).encode("utf-8")
    query = urlencode([(key, value) for key, value in arguments.items() if value is not None])
    return ("?" + query if query else ""), None


def _api_response(raw: bytes, status: int) -> Any:
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise ToolError("UMRS API response exceeded the 8 MiB limit")
    if not 200 <= status < 300:
        raise ToolError(f"UMRS API request failed with HTTP {status}")
    try:
        return json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ToolError("UMRS API returned invalid JSON") from exc


def _tool_error(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "isError": True}


def _api_tool_result(
    name: str, arguments: dict[str, Any], credentials_path: str | None
) -> dict[str, Any]:
    tool = next(tool for tool in _API_TOOLS if tool["name"] == name)
    problem = _argument_problem(tool, arguments)
    if problem:
        return _tool_error(f"Invalid arguments for {name}: {problem}")
    try:
        credentials = _read_credentials(credentials_path) or {}
        base_url, token = _api_credentials(credentials)
        answer = _api_request(base_url, token, name, arguments)
    except (EntrypointError, ToolError) as exc:
        return _tool_error(str(exc))
    result = {
        "content": [{"type": "text", "text": json.dumps(answer, separators=(",", ":"))}],
        "isError": False,
    }
    if isinstance(answer, dict):
        result["structuredContent"] = answer
    return result


def _initialize(params: Any, server_name: str = "echo") -> dict[str, Any]:
    requested = params.get("protocolVersion") if isinstance(params, dict) else None
    version = requested if requested in _SUPPORTED_PROTOCOL_VERSIONS else _PROTOCOL_VERSION
    return {
        "protocolVersion": version,
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": server_name, "version": "1.0.0"},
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

    name = "echo"
    tools = (_ECHO_TOOL,)

    def _call(self, params: Any) -> dict[str, Any]:
        return _call_tool(params)

    def handle(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(message, -32600, "request must be a JSON-RPC 2.0 object")
        method = message.get("method")
        if method == "notifications/initialized":
            return None
        handlers = {
            "initialize": lambda params: _initialize(params, self.name),
            "ping": lambda _params: {},
            "tools/list": lambda _params: {"tools": list(self.tools)},
            "tools/call": self._call,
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


class ApiMcpServer(EchoMcpServer):
    """A read-only MCP facade over the authenticated UMRS HTTP API."""

    def __init__(self, server_name: str, credentials_path: str | None) -> None:
        self.name = server_name
        self.tools = tuple(_SERVER_TOOLS[server_name])
        self._credentials_path = credentials_path

    def _call(self, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise RequestError("tool call parameters must be an object")
        name = params.get("name")
        if name not in {tool["name"] for tool in self.tools}:
            raise RequestError(f"unknown tool for this server: {name!r}")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            return _tool_error("tool arguments must be an object")
        return _api_tool_result(name, arguments, self._credentials_path)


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
            self._send_json(200, {"status": "ok", "server": self.server.dispatcher.name})
        elif path == "/tools":
            self._send_json(200, {"tools": list(self.server.dispatcher.tools)})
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
        server_name = _select_server(os.environ.get("MCP_SERVER_NAME", ""))
        port = _parse_port(os.environ.get("MCP_PORT", "8000"))
        credentials_path = os.environ.get("MCP_CREDENTIALS_FILE")
        if server_name == "echo":
            _read_credentials(credentials_path)
            dispatcher: EchoMcpServer = EchoMcpServer()
        else:
            dispatcher = ApiMcpServer(server_name, credentials_path)
        server = McpHttpServer(("0.0.0.0", port), dispatcher)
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
