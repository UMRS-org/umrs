"""The packaged MCP image meets the launcher's real process contract."""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from umrs.hosts import mcp_launch

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "docker" / "mcp-server"
ENTRYPOINT = IMAGE_DIR / "entrypoint.py"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _launcher_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    server_name: str = "echo",
    credentials: tuple[str, ...] = (),
) -> dict[str, str]:
    port = _free_port()
    monkeypatch.setattr(mcp_launch, "INSTANCE_PORT", port)
    if credentials:
        monkeypatch.setattr(mcp_launch, "CREDENTIALS_PATH", str(tmp_path / "credentials.json"))
    config = mcp_launch.McpInstanceConfig(
        instance_id="image-test",
        attempt_id="image-test-attempt",
        server_name=server_name,
        image="mcp-test@sha256:" + "a" * 64,
        credentials=credentials,
    )
    args = mcp_launch.instance_run_args(config)
    launched = dict(
        value.split("=", 1) for flag, value in zip(args, args[1:], strict=False) if flag == "--env"
    )
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        **launched,
    }


def _request(port: int, method: str, path: str = "/", body: dict | None = None) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        payload = None if body is None else json.dumps(body)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def _rpc(port: int, method: str, params: dict | None = None) -> dict:
    status, answer = _request(
        port,
        "POST",
        body={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
    )
    assert status == 200
    assert answer["jsonrpc"] == "2.0" and answer["id"] == 1
    assert "error" not in answer
    return answer["result"]


@contextmanager
def _running_entrypoint(environment: dict[str, str]) -> Iterator[int]:
    process = subprocess.Popen(
        [sys.executable, "-B", str(ENTRYPOINT)],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    port = int(environment["MCP_PORT"])
    try:
        for _attempt in range(100):
            if process.poll() is not None:
                _stdout, stderr = process.communicate()
                raise AssertionError(f"entrypoint exited before health: {stderr}")
            try:
                status, health = _request(port, "GET", "/health")
            except (ConnectionError, OSError):
                time.sleep(0.05)
            else:
                assert status == 200
                assert health == {"status": "ok", "server": "echo"}
                break
        else:
            raise AssertionError("entrypoint did not become healthy")
        yield port
    finally:
        process.terminate()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()


def test_entrypoint_serves_health_and_packaged_tools(monkeypatch, tmp_path) -> None:
    environment = _launcher_environment(monkeypatch, tmp_path)
    with _running_entrypoint(environment) as port:
        initialized = _rpc(
            port,
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "image-test", "version": "1"},
            },
        )
        assert initialized["serverInfo"]["name"] == "echo"
        negotiated = _rpc(
            port,
            "initialize",
            {"protocolVersion": "1900-01-01", "capabilities": {}},
        )
        assert negotiated["protocolVersion"] == "2024-11-05"
        tools = _rpc(port, "tools/list")["tools"]
        assert [tool["name"] for tool in tools] == ["echo"]
        assert tools[0]["inputSchema"]["required"] == ["text"]
        called = _rpc(port, "tools/call", {"name": "echo", "arguments": {"text": "hello"}})
        assert called["content"] == [{"type": "text", "text": "hello"}]


def test_entrypoint_supports_the_front_end_tool_routes(monkeypatch, tmp_path) -> None:
    environment = _launcher_environment(monkeypatch, tmp_path)
    with _running_entrypoint(environment) as port:
        tools = _rpc(port, "tools/list")["tools"]
        status, discovered = _request(port, "GET", "/tools")
        assert status == 200
        assert discovered == {"tools": tools}
        status, answer = _request(
            port,
            "POST",
            "/tools/call",
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": {"text": "front end"}},
            },
        )
        assert status == 200
        assert answer["result"]["content"] == [{"type": "text", "text": "front end"}]


def test_entrypoint_accepts_the_launchers_credential_file(monkeypatch, tmp_path) -> None:
    environment = _launcher_environment(monkeypatch, tmp_path, credentials=("unused",))
    credential_path = Path(environment["MCP_CREDENTIALS_FILE"])
    credential_path.write_text("{}", encoding="utf-8")
    with _running_entrypoint(environment) as port:
        status, health = _request(port, "GET", "/health")
        assert status == 200
        assert health["status"] == "ok"


def test_entrypoint_rejects_a_malformed_credential_file(monkeypatch, tmp_path) -> None:
    environment = _launcher_environment(monkeypatch, tmp_path, credentials=("unused",))
    Path(environment["MCP_CREDENTIALS_FILE"]).write_text("[]", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", str(ENTRYPOINT)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert "EntrypointError:" in result.stderr
    assert "MCP_CREDENTIALS_FILE" in result.stderr


@pytest.mark.parametrize("server_name", [None, "", "   ", "not-packaged"])
def test_unknown_or_empty_server_is_a_named_startup_error(
    monkeypatch, tmp_path, server_name
) -> None:
    environment = _launcher_environment(monkeypatch, tmp_path, server_name or "")
    if server_name is None:
        environment.pop("MCP_SERVER_NAME")
    result = subprocess.run(
        [sys.executable, "-B", str(ENTRYPOINT)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert "ServerSelectionError:" in result.stderr
    assert "Traceback" not in result.stderr


def test_containerfile_pins_the_step_base_and_uses_a_non_root_user() -> None:
    definition = (IMAGE_DIR / "Containerfile").read_text(encoding="utf-8")
    step_definition = (ROOT / "docker" / "Containerfile.step").read_text(encoding="utf-8")
    step_base = next(line for line in step_definition.splitlines() if line.startswith("FROM "))
    assert step_base in definition.splitlines()
    assert "USER 65534:65534" in definition.splitlines()
    assert "USER root" not in definition


def test_containerfile_writes_only_to_tmp() -> None:
    definition = (IMAGE_DIR / "Containerfile").read_text(encoding="utf-8")
    assert "WORKDIR /tmp" in definition.splitlines()
    for setting in ("HOME=/tmp", "TMPDIR=/tmp", "XDG_CACHE_HOME=/tmp"):
        assert setting in definition
    assert "PYTHONDONTWRITEBYTECODE=1" in definition
    instructions = [line.split(maxsplit=1)[0] for line in definition.splitlines() if line]
    assert "RUN" not in instructions
    assert "VOLUME" not in instructions
