"""Read the model collection through the real ``umrs model list`` dispatch."""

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
    "storage_ref": "/models/linear-demo",
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, {"models": [_MODEL], "total": 1, "limit": 100, "offset": 0})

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
    """Run with a gateway profile; any ZeroMQ connection is a failure."""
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
            lambda *_args, **_kwargs: pytest.fail("model list must not construct ZeroMQ"),
        )

    def command(*argv):
        stdout, stderr = StringIO(), StringIO()
        with (
            patch.object(client_umrs.sys, "argv", ["umrs", *argv]),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            pytest.raises(SystemExit) as stopped,
        ):
            client_umrs.main()
        return stopped.value.code, stdout.getvalue(), stderr.getvalue()

    return SimpleNamespace(command=command, connection=connection)


def test_model_list_uses_gateway_transport_without_zeromq(umrs, gateway, monkeypatch):
    monkeypatch.setattr(
        client_umrs,
        "_http_model_list",
        lambda *_args, **_kwargs: pytest.fail("model list used the legacy urllib helper"),
    )

    code, out, _err = umrs.command("--output", "json", "model", "list", "--scope", "project")

    assert code == 0
    assert json.loads(out) == {"status": "ok", "models": [_MODEL]}
    assert json.loads(out)["models"][0]["status"] == "available"
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert (request.method, request.full_url, request.data) == (
        "GET",
        f"{_GATEWAY}/gw/models?scope=project",
        None,
    )
    assert request.get_header("Authorization") == "Bearer test-token"


def test_model_list_text_keeps_the_model_rows(umrs, gateway):
    code, out, _err = umrs.command("model", "list", "--scope", "project")

    assert code == 0
    assert "Models" in out
    for value in ("linear-demo", "script", "project", "/models/linear-demo"):
        assert value in out
    assert len(gateway.sent) == 1


def test_model_list_http_failure_is_not_retried_over_zeromq(umrs, gateway, monkeypatch):
    gateway.answer = HTTPResult(
        502,
        {"detail": {"code": "models.read_failed", "message": "Gateway unavailable"}},
        "models.read_failed",
        "req-list-1",
    )
    monkeypatch.setattr(
        client_umrs,
        "_action_model",
        lambda _ctx: pytest.fail("an HTTPS failure must not fall back to ZeroMQ"),
    )

    code, out, _err = umrs.command("--output", "json", "model", "list")

    assert code == 1
    assert json.loads(out) == {
        "status": "error",
        "message": "Gateway unavailable",
        "code": "models.read_failed",
        "http_status": 502,
        "request_id": "req-list-1",
    }
    assert len(gateway.sent) == 1


@pytest.mark.parametrize(
    "server_args",
    [("--server-ip", "127.0.0.2"), ()],
    ids=["explicit-server", "direct-profile"],
)
def test_model_list_with_zeromq_uses_the_control_api(umrs, gateway, monkeypatch, server_args):
    calls = []
    if not server_args:
        umrs.connection.gateway_url = None
    monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", lambda _connection: None)

    class Queue:
        closed = False

        def close(self):
            self.closed = True

    queue = Queue()

    class ControlAPI:
        def __init__(self, control_mq, _client_id, admin_token=None):
            assert control_mq is queue
            assert admin_token is None

        def list_models(self, *, scope):
            calls.append(scope)
            return {"status": "ok", "models": [_MODEL]}

    monkeypatch.setattr(client_umrs, "_open_control_queue", lambda _connection: queue)
    monkeypatch.setattr(client_umrs, "UMRSControlAPI", ControlAPI)

    code, out, _err = umrs.command(
        "--no-check-server", *server_args, "model", "list", "--scope", "project"
    )

    assert code == 0
    assert calls == ["project"]
    assert queue.closed
    assert "linear-demo" in out
    assert gateway.sent == []
