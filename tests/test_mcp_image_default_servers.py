"""The packaged default MCP servers call UMRS through the launch contract."""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from umrs.agent_mcp.operations import build_operations, load_contract

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "docker" / "mcp-server" / "entrypoint.py"
MODEL_ANSWER = {"models": [{"id": "model-1"}], "total": 1, "limit": 2, "offset": 0}
JOB_ANSWER = {"jobs": [{"id": "job-1", "status": "running"}], "total": 1}
RAG_ANSWER = {"answer": "from the fake UMRS API", "sources": [{"id": "doc-1"}]}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http(port: int, method: str, path: str, payload: dict | None = None) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    connection.request(method, path, body=body, headers=headers)
    response = connection.getresponse()
    raw = response.read()
    connection.close()
    assert response.status == 200, raw.decode()
    return json.loads(raw)


def _tools(port: int) -> list[dict]:
    return _http(port, "GET", "/tools")["tools"]


def _call(port: int, name: str, arguments: dict) -> dict:
    answer = _http(
        port,
        "POST",
        "/tools/call",
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
    )
    assert answer["jsonrpc"] == "2.0" and answer["id"] == 1
    assert "error" not in answer
    return answer["result"]


def _assert_answer(result: dict, expected: dict) -> None:
    assert result["isError"] is False
    assert result["structuredContent"] == expected
    assert json.loads(result["content"][0]["text"]) == expected


def _assert_routes(calls: list[dict], expected: list[tuple[str, str]]) -> None:
    assert [(call["method"], call["path"]) for call in calls] == expected
    assert all(call["authorized"] for call in calls)


@pytest.fixture
def fake_umrs() -> Iterator[tuple[str, list[dict]]]:
    calls: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._answer()

        def do_POST(self) -> None:
            self._answer()

        def _answer(self) -> None:
            parsed = urlsplit(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            calls.append(
                {
                    "method": self.command,
                    "path": parsed.path,
                    "query": parse_qs(parsed.query),
                    "body": body,
                    "authorized": self.headers.get("Authorization") == "Bearer test-token",
                }
            )
            if self.headers.get("Authorization") != "Bearer test-token":
                self._reply(401, {"detail": "credential refused"})
                return
            answers = {
                "/umrs/models": MODEL_ANSWER,
                "/umrs/jobs": JOB_ANSWER,
                "/umrs/rag/query": RAG_ANSWER,
            }
            answer = answers.get(parsed.path)
            self._reply(200 if answer is not None else 404, answer or {"detail": "not found"})

        def _reply(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, _format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _credentials(path: Path, url: str, token: str = "test-token") -> Path:
    path.write_text(json.dumps({"url": url, "token": token}), encoding="utf-8")
    return path


@contextmanager
def _running_server(name: str, credentials: Path | None) -> Iterator[int]:
    port = _free_port()
    environment = os.environ.copy()
    environment.update(
        {
            "MCP_SERVER_NAME": name,
            "MCP_PORT": str(port),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    if credentials is None:
        environment.pop("MCP_CREDENTIALS_FILE", None)
    else:
        environment["MCP_CREDENTIALS_FILE"] = str(credentials)
    process = subprocess.Popen(
        [sys.executable, str(ENTRYPOINT)],
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(100):
            if process.poll() is not None:
                _, stderr = process.communicate()
                raise AssertionError(f"MCP server exited: {stderr}")
            try:
                if _http(port, "GET", "/health")["status"] == "ok":
                    break
            except (OSError, AssertionError):
                time.sleep(0.03)
        else:
            raise AssertionError("MCP server did not become ready")
        yield port
    finally:
        process.terminate()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()


def test_platform_tools_lists_and_calls_model_and_job_apis(
    fake_umrs: tuple[str, list[dict]], tmp_path: Path
) -> None:
    url, calls = fake_umrs
    credentials = _credentials(tmp_path / "credentials.json", url)
    with _running_server("default-platform-tools", credentials) as port:
        tools = _tools(port)
        assert [tool["name"] for tool in tools] == ["model_list", "job_list"]
        assert all(tool["inputSchema"]["additionalProperties"] is False for tool in tools)
        models = _call(port, "model_list", {"project_id": "project-a", "limit": 2})
        jobs = _call(port, "job_list", {"status": "running"})

    _assert_answer(models, MODEL_ANSWER)
    _assert_answer(jobs, JOB_ANSWER)
    _assert_routes(calls, [("GET", "/umrs/models"), ("GET", "/umrs/jobs")])
    assert calls[0]["query"] == {"project_id": ["project-a"], "limit": ["2"]}
    assert calls[1]["query"] == {"status": ["running"]}


def test_rag_search_lists_and_calls_document_query_api(
    fake_umrs: tuple[str, list[dict]], tmp_path: Path
) -> None:
    url, calls = fake_umrs
    credentials = _credentials(tmp_path / "credentials.json", url)
    arguments = {
        "query": "find the document",
        "project_id": "project-a",
        "top_k": 3,
        "include_sources": True,
    }
    with _running_server("default-rag-search", credentials) as port:
        tools = _tools(port)
        assert [tool["name"] for tool in tools] == ["rag_query"]
        assert tools[0]["inputSchema"]["required"] == ["project_id", "query"]
        result = _call(port, "rag_query", arguments)

    _assert_answer(result, RAG_ANSWER)
    _assert_routes(calls, [("POST", "/umrs/rag/query")])
    assert calls[0]["body"] == arguments


@pytest.mark.parametrize(
    ("server_name", "tool", "arguments"),
    [
        ("default-platform-tools", "model_list", {}),
        ("default-rag-search", "rag_query", {"query": "q", "project_id": "p"}),
    ],
)
def test_missing_credentials_are_clear_tool_errors(
    server_name: str, tool: str, arguments: dict, tmp_path: Path
) -> None:
    with _running_server(server_name, tmp_path / "missing.json") as port:
        result = _call(port, tool, arguments)
    assert result["isError"] is True
    assert "MCP_CREDENTIALS_FILE could not be read" in result["content"][0]["text"]


@pytest.mark.parametrize(
    ("server_name", "tool", "arguments"),
    [
        ("default-platform-tools", "job_list", {}),
        ("default-rag-search", "rag_query", {"query": "q", "project_id": "p"}),
    ],
)
def test_refused_credentials_are_clear_tool_errors_without_secrets(
    fake_umrs: tuple[str, list[dict]],
    tmp_path: Path,
    server_name: str,
    tool: str,
    arguments: dict,
) -> None:
    url, _calls = fake_umrs
    credentials = _credentials(tmp_path / "credentials.json", url, token="refused-token")
    with _running_server(server_name, credentials) as port:
        result = _call(port, tool, arguments)
    text = result["content"][0]["text"]
    assert result["isError"] is True
    assert "UMRS API request failed with HTTP 401" in text
    assert "refused-token" not in text


def test_unknown_server_still_fails() -> None:
    environment = os.environ.copy()
    environment.update(
        {
            "MCP_SERVER_NAME": "not-packaged",
            "MCP_PORT": str(_free_port()),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    result = subprocess.run(
        [sys.executable, str(ENTRYPOINT)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 2
    assert "unknown packaged MCP server" in result.stderr


@pytest.mark.parametrize(
    ("server_name", "names"),
    [
        ("default-platform-tools", {"model_list", "job_list"}),
        ("default-rag-search", {"rag_query"}),
    ],
)
def test_tool_schemas_match_the_umrs_agent_contract(server_name: str, names: set[str]) -> None:
    """Read from the running server: what a client is offered."""
    with _running_server(server_name, None) as port:
        offered = {tool["name"]: tool["inputSchema"] for tool in _tools(port)}
    operations, _skipped = build_operations(*load_contract())
    assert set(offered) == names
    assert offered == {op.name: op.input_schema for op in operations if op.name in names}
