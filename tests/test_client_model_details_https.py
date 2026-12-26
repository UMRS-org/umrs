"""Read one model through the real ``umrs model info`` CLI dispatch."""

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
_MODEL = {
    "model_id": "mdl-123",
    "name": "linear-demo",
    "model_type": "script",
    "scope": "project",
    "status": "available",
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, _MODEL)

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
def umrs(monkeypatch):
    """Run the CLI with a gateway profile; any ZeroMQ connection is a failure."""
    for name in ("UMRS_SERVER_HOST", "UMRS_CONTROL_PORT"):
        monkeypatch.delenv(name, raising=False)
    connection = SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="test",
        profile_path=None,
        server_host=None,
        control_port=None,
    )
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(client_umrs, "_resolve_session_jwt", lambda _connection: "test-token")
    for name in ("MessageQueue", "_bootstrap_curve_session_or_exit", "_open_control_queue"):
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

    runner = Runner()
    runner.connection = connection
    return runner


def test_model_info_reads_the_exact_model_over_https(umrs, gateway):
    code, out, _err = umrs.command("--output", "json", "model", "info", "mdl-123")

    assert code == 0
    assert json.loads(out) == {
        "status": "ok",
        "model_id": "mdl-123",
        "name": "linear-demo",
        "model_type": "script",
        "scope": "project",
        "model_status": "available",
    }
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert (request.method, request.full_url, request.data) == (
        "GET",
        f"{_GATEWAY}/gw/models/mdl-123",
        None,
    )
    assert request.get_header("Authorization") == "Bearer test-token"


def test_model_info_text_shows_the_selected_model(umrs, gateway):
    code, out, _err = umrs.command("model", "info", "mdl-123")

    assert code == 0
    for label, value in (
        ("model_id", "mdl-123"),
        ("name", "linear-demo"),
        ("type", "script"),
        ("scope", "project"),
        ("status", "available"),
    ):
        assert label in out
        assert value in out


@pytest.mark.parametrize(
    ("http_status", "message"),
    [(404, "Model not found: mdl-123"), (502, "Gateway unavailable")],
)
def test_model_info_reports_gateway_errors(umrs, gateway, http_status, message):
    gateway.answer = HTTPResult(
        http_status,
        {"detail": {"code": "models.read_failed", "message": message}},
        "models.read_failed",
        "req-model-1",
    )

    code, out, _err = umrs.command("--output", "json", "model", "info", "mdl-123")

    assert code == 1
    assert json.loads(out) == {
        "status": "error",
        "message": message,
        "code": "models.read_failed",
        "http_status": http_status,
        "request_id": "req-model-1",
    }
    assert len(gateway.sent) == 1
