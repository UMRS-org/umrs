"""CLI dispatch and a real Linux-PTY commit against one loopback request."""

import json
import os
import pty
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from umrs.agent_mcp import cli

DIGEST = "d" * 64
FUTURE = "2999-01-01T00:00:00Z"


class CommitHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.received.append((self.path, dict(self.headers), json.loads(body)))
        response = json.dumps({"execution_id": "exec-pty", "existing_run": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.send_header("X-Request-Id", "request-pty")
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, _format, *_args):
        return


def saved_envelope():
    signed = {
        "project_id": "demo",
        "user_id": "alice",
        "workflow_name": "a/b c",
        "version": None,
        "source_sha256": "e" * 64,
        "parameters": {},
        "input_files": [],
        "lane": "inproc",
        "partition": None,
        "account": None,
        "gpu_steps": 0,
        "max_wall_seconds": 60,
        "max_gpu_hours": 0.0,
        "expires_at": FUTURE,
        "future_extension": {"preserved": True},
    }
    return {
        "ok": True,
        "http_status": 200,
        "platform_error_code": None,
        "request_id": "unverified-pty-request",
        "result": {
            "status": "ok",
            "plan_id": f"plan-{DIGEST[:24]}",
            "digest": DIGEST,
            "expires_at": FUTURE,
            "signed": signed,
            "workflow_name": signed["workflow_name"],
            "version": None,
            "source_sha256": signed["source_sha256"],
            "steps": [
                {
                    "name": "one",
                    "lane": "inproc",
                    "gate": False,
                    "gpu": False,
                    "gpus": 0,
                    "attempt_seconds": 60,
                    "attempts": 1,
                    "max_wall_seconds": 60,
                }
            ],
            "lane": "inproc",
            "partition": None,
            "account": None,
            "gpu_steps": 0,
            "max_wall_seconds": 60,
            "max_gpu_hours": 0.0,
            "quota": {"active_units": None, "max_units": 1},
            "auto_commit_max_gpu_hours": None,
            "require_plan": True,
            "auto_commit_allowed": False,
            "requires_intent": False,
            "grant_id": None,
        },
    }


def write_plan(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(saved_envelope()), encoding="utf-8")
    return path


def drain_fd(descriptor, chunks):
    try:
        while True:
            chunk = os.read(descriptor, 4096)
            if not chunk:
                break
            chunks.append(chunk)
    except OSError:
        pass


def test_cli_dispatches_workflow_and_skills_without_confusion(monkeypatch, capsys, tmp_path):
    seen = []

    def fake_commit(path):
        seen.append(path)
        return 0

    monkeypatch.setattr(cli, "commit_saved_plan", fake_commit)
    destination = tmp_path / "saved.json"
    assert cli.main(["workflow", "commit", str(destination)]) == 0
    assert seen == [destination]
    assert cli.main(["skills", "list"]) == 0
    assert cli.main(["skills", "export", str(tmp_path / "exported")]) == 0
    assert seen == [destination]
    assert "workflows" in capsys.readouterr().out


def test_commit_has_no_yes_or_force_bypass(monkeypatch, tmp_path):
    def unexpected_commit(_path):
        raise AssertionError("a bypass argument must not start the command")

    monkeypatch.setattr(cli, "commit_saved_plan", unexpected_commit)
    for flag in ("--yes", "--force"):
        with pytest.raises(SystemExit) as caught:
            cli.main(["workflow", "commit", str(tmp_path / "plan.json"), flag])
        assert caught.value.code == 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="real PTY test targets Linux")
def test_real_pty_commit_makes_one_loopback_request(tmp_path):
    path = write_plan(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), CommitHandler)
    server.received = []
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    master, slave = pty.openpty()
    environment = os.environ.copy()
    environment["UMRS_GATEWAY_URL"] = f"http://127.0.0.1:{server.server_port}"
    environment["UMRS_API_KEY"] = "pty-test-token"
    environment["UMRS_API_PREFIX"] = "/gw"
    environment["UMRS_CONFIG"] = str(tmp_path / "no-profiles")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "umrs.agent_mcp.cli",
            "workflow",
            "commit",
            str(path),
        ],
        stdin=slave,
        stdout=subprocess.PIPE,
        stderr=slave,
        env=environment,
        close_fds=True,
    )
    os.close(slave)
    chunks = []
    reader = threading.Thread(target=drain_fd, args=(master, chunks), daemon=True)
    reader.start()
    try:
        os.write(master, f"COMMIT {DIGEST}\n".encode())
        stdout, _ = process.communicate(timeout=15)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        reader.join(timeout=5)
        os.close(master)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)
    assert (process.returncode, len(server.received)) == (0, 1)
    route, headers, body = server.received[0]
    assert (route, headers["Authorization"]) == (
        "/gw/workflows/a%2Fb%20c/commit",
        "Bearer pty-test-token",
    )
    assert (set(body), body["signed"]["future_extension"], body["auto"]) == (
        {"signed", "digest", "auto"},
        {"preserved": True},
        False,
    )
    payload = json.loads(stdout)
    assert (payload["request_id"], payload["result"]) == (
        "request-pty",
        {"execution_id": "exec-pty", "existing_run": True},
    )
    rendered = b"".join(chunks).decode()
    assert all(
        [
            "NOT independently covered by digest" in rendered,
            "UNVERIFIED metadata" in rendered,
            "UNVERIFIED intent/grant metadata" in rendered,
            f"Type exactly COMMIT {DIGEST}" in rendered,
        ]
    )
