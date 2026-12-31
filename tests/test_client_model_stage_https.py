"""Stage server-side model downloads through the real gateway-only CLI path."""

from __future__ import annotations

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult

_GATEWAY = "https://gateway.example/site"
_REPLY = {
    "job_id": "job-stage-123",
    "message": "Model staging started",
    "model_name": "team-model",
    "target_scope": "project",
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(202, _REPLY)

    def open(self, _transport, request):
        self.sent.append(request)
        return self.answer


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, req: fake.open(self, req),
    )
    return fake


@pytest.fixture
def umrs(monkeypatch, tmp_path):
    """Run a resolved gateway profile; any ZeroMQ connection is a failure."""
    for name in ("UMRS_SERVER_HOST", "UMRS_CONTROL_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path))
    monkeypatch.setenv("UMRS_PROFILE", "test")
    connections = tmp_path / "connections"
    connections.mkdir()
    (connections / "test.json").write_text(
        json.dumps(
            {
                "name": "test",
                "mode": "direct",
                "zmq": {"host": "127.0.0.1", "control_port": 5555},
                "gateway_url": _GATEWAY,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(client_umrs, "_resolve_session_jwt", lambda _connection: "test-token")
    for name in (
        "MessageQueue",
        "UMRSControlAPI",
        "_bootstrap_curve_session_or_exit",
        "_open_control_queue",
    ):
        monkeypatch.setattr(
            client_umrs,
            name,
            lambda *_args, **_kwargs: pytest.fail("ZeroMQ was opened"),
        )

    class Runner:
        def command(self, *argv):
            stdout, stderr = StringIO(), StringIO()
            with (
                patch("sys.argv", ["umrs", *argv]),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
                pytest.raises(SystemExit) as stopped,
            ):
                client_umrs.main()
            return stopped.value.code, stdout.getvalue(), stderr.getvalue()

    return Runner()


def test_gateway_server_side_download_stages_model(umrs, gateway):
    code, out, _err = umrs.command(
        "--output",
        "json",
        "model",
        "download",
        "org/example-model",
        "--name",
        "team-model",
        "--server-side",
        "--scope",
        "project",
        "--project-id",
        "proj-123",
    )

    assert code == 0, out
    assert json.loads(out) == {"status": "ok", **_REPLY}
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert (request.method, request.full_url) == (
        "POST",
        f"{_GATEWAY}/gw/models/stage",
    )
    assert json.loads(request.data) == {
        "huggingface_id": "org/example-model",
        "name": "team-model",
        "scope": "project",
        "model_type": "embedding",
        "project_id": "proj-123",
        "description": "Downloaded from org/example-model",
        "serving_profile": {},
    }
    assert request.get_header("Authorization") == "Bearer test-token"


def test_gateway_server_side_download_text_shows_the_staging_job(umrs, gateway):
    code, out, _err = umrs.command(
        "model", "download", "org/example-model", "--name", "team-model", "--server-side"
    )

    assert code == 0, out
    assert "job_id" in out and "job-stage-123" in out
    assert "model_name" in out and "team-model" in out


def test_gateway_server_side_download_keeps_http_errors(umrs, gateway, monkeypatch):
    gateway.answer = HTTPResult(
        409,
        {"detail": {"code": "models.conflict", "message": "Model already exists"}},
        "models.conflict",
        "req-stage-1",
    )
    monkeypatch.setattr(
        client_umrs,
        "_action_model",
        lambda _ctx: pytest.fail("an HTTPS failure must not fall back to ZeroMQ"),
    )

    code, out, _err = umrs.command(
        "--output", "json", "model", "download", "org/example-model", "--server-side"
    )

    assert code == 1
    assert json.loads(out) == {
        "status": "error",
        "message": "Model already exists",
        "code": "models.conflict",
        "http_status": 409,
        "request_id": "req-stage-1",
    }
    assert len(gateway.sent) == 1


def test_gateway_server_side_download_refuses_an_explicit_staging_dir(umrs, gateway):
    code, out, _err = umrs.command(
        "--output",
        "json",
        "model",
        "download",
        "org/example-model",
        "--server-side",
        "--staging-dir",
        "/client/chosen/staging",
    )

    assert code == 1
    reply = json.loads(out)
    assert reply["status"] == "error"
    assert reply["code"] == "staging_dir_unsupported"
    assert "--staging-dir" in reply["message"]
    assert "not supported" in reply["message"]
    assert gateway.sent == []


def test_explicit_server_keeps_zmq_download(umrs, gateway, monkeypatch):
    calls = []

    class Control:
        def __init__(self, *_args, **_kwargs):
            pass

        def download_model_server_side(self, **fields):
            calls.append(fields)
            return {"status": "ok", "message": "started"}

    monkeypatch.setattr(client_umrs, "UMRSControlAPI", Control)
    monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", lambda *_: None)
    monkeypatch.setattr(
        client_umrs,
        "_open_control_queue",
        lambda _connection: SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(
        client_umrs,
        "_ready_control_queue_or_exit",
        lambda _connection, queue, **_kwargs: queue,
    )

    code, _out, _err = umrs.command(
        "--server-ip",
        "127.0.0.2",
        "model",
        "download",
        "org/example-model",
        "--server-side",
        "--staging-dir",
        "/server/chosen/staging",
    )

    assert code == 0
    assert calls == [
        {
            "repo_id": "org/example-model",
            "name": "example-model",
            "scope": "user",
            "project_id": None,
            "staging_dir": "/server/chosen/staging",
        }
    ]
    assert gateway.sent == []
