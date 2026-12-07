"""Real SDK clients discover and call UMRS through stdio subprocesses."""

import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from mcp import Client, StdioServerParameters


def _server_parameters(gateway_url="https://edge.example.test", token="stdio-test-token"):
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "umrs_mcp"],
        env={"UMRS_GATEWAY_URL": gateway_url, "UMRS_GATEWAY_TOKEN": token},
    )


@contextmanager
def _gateway():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            body = json.dumps({"workflows": []}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.asyncio
async def test_stdio_client_discovers_the_safe_manifest():
    async with Client(_server_parameters()) as client:
        result = await client.list_tools()
        names = {tool.name for tool in result.tools}
        run = next(tool for tool in result.tools if tool.name == "workflow_describe")
        assert client.server_info is not None
        assert client.server_info.name == "umrs"
        assert "workflow_list" in names
        assert "workflow_run" not in names
        assert run.input_schema["additionalProperties"] is False


@pytest.mark.asyncio
async def test_stdio_client_rejects_wrong_input_types_without_http():
    async with Client(_server_parameters()) as client:
        invalid = await client.call_tool("workflow_describe", {"workflow_name": 42})
        assert invalid.is_error is True
        assert invalid.structured_content["error"] == "invalid_arguments"
        assert "type validation" in invalid.content[0].text


@pytest.mark.asyncio
async def test_stdio_tool_call_reaches_the_authenticated_gateway():
    with _gateway() as (server, seen):
        url = f"http://127.0.0.1:{server.server_port}"
        async with Client(_server_parameters(gateway_url=url, token="loopback-token")) as client:
            result = await client.call_tool("workflow_list", {})
        assert result.is_error is False
        assert result.structured_content["result"] == {"workflows": []}
        assert seen == [("/gw/workflows", "Bearer loopback-token")]
