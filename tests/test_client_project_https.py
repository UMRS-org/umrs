"""Project list and info use the caller's HTTPS gateway without ZeroMQ."""

from __future__ import annotations

from types import SimpleNamespace

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig

_GATEWAY = "https://gateway.example/site"
_PROJECT = {
    "project_id": "project-1",
    "name": "Research",
    "owner_id": "alice",
    "status": "active",
    "data_class": "sensitive",
}


class _Gateway:
    def __init__(self, body: dict):
        self.body = body
        self.sent = []

    def open(self, _transport, request):
        self.sent.append(request)
        return HTTPResult(200, self.body)


def _connection() -> SimpleNamespace:
    return SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="default",
        server_host="127.0.0.1",
        control_port=5555,
        tunnel_mode=False,
        health_check_timeout_ms=5000,
    )


def _config_state() -> SimpleNamespace:
    return SimpleNamespace(
        user=SimpleNamespace(path=None, valid=False),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )


def _common_main_mocks(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr(client_umrs.sys, "argv", argv)
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: _connection())
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kwargs: _config_state())
    monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", lambda _conn: None)
    monkeypatch.setattr(
        client_umrs,
        "_ready_control_queue_or_exit",
        lambda _connection, control_mq, **_kwargs: control_mq,
    )
    monkeypatch.setattr(client_umrs, "_resolve_session_jwt", lambda _connection: "caller-token")
    monkeypatch.delenv("UMRS_ADMIN_TOKEN", raising=False)


def _run_main() -> int:
    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()
    return stopped.value.code


def test_project_list_uses_https_without_opening_zmq(monkeypatch, capsys) -> None:
    gateway = _Gateway({"status": "ok", "projects": [_PROJECT]})
    _common_main_mocks(monkeypatch, ["umrs", "project", "list"])
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request: gateway.open(self, request),
    )

    def no_zmq(*_args, **_kwargs):
        raise AssertionError("project list must not open a ZeroMQ socket")

    monkeypatch.setattr(client_umrs, "MessageQueue", no_zmq)

    assert _run_main() == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.get_method() == "GET"
    assert request.full_url == f"{_GATEWAY}/gw/projects"
    assert request.headers["Authorization"] == "Bearer caller-token"
    output = capsys.readouterr().out
    assert "project-1" in output
    assert "Research" in output
    assert "active" in output


def test_project_info_uses_https_and_escapes_the_id(monkeypatch, capsys) -> None:
    gateway = _Gateway({"status": "ok", "project": _PROJECT})
    _common_main_mocks(monkeypatch, ["umrs", "project", "info", "project/1"])
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request: gateway.open(self, request),
    )
    monkeypatch.setattr(
        client_umrs,
        "MessageQueue",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("project info must not open a ZeroMQ socket")
        ),
    )

    assert _run_main() == 0
    assert gateway.sent[0].get_method() == "GET"
    assert gateway.sent[0].full_url == f"{_GATEWAY}/gw/projects/project%2F1"
    output = capsys.readouterr().out
    assert "project-1" in output
    assert "Research" in output
    assert "sensitive" in output


@pytest.mark.parametrize("token_source", ["option", "environment"])
def test_project_admin_token_keeps_the_zmq_path(monkeypatch, token_source) -> None:
    queue = SimpleNamespace()
    argv = ["umrs", "project", "list"]
    if token_source == "option":
        argv[1:1] = ["--admin-token", "test-admin-token"]
    _common_main_mocks(monkeypatch, argv)
    if token_source == "environment":
        monkeypatch.setenv("UMRS_ADMIN_TOKEN", "test-admin-token")
    opened = []
    admin_calls = []
    monkeypatch.setattr(
        client_umrs,
        "_open_control_queue",
        lambda _connection: opened.append(queue) or queue,
    )
    monkeypatch.setattr(
        client_umrs,
        "_action_project",
        lambda ctx: admin_calls.append(ctx) or 0,
    )

    def no_http(*_args, **_kwargs):
        raise AssertionError("admin project commands must not use HTTPS")

    monkeypatch.setattr(transport_module.GatewayTransport, "_open", no_http)

    assert _run_main() == 0
    assert opened == [queue]
    assert len(admin_calls) == 1
    assert admin_calls[0].control_mq is queue
    assert admin_calls[0].admin_token == "test-admin-token"


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
def test_project_list_needs_an_https_gateway(monkeypatch, capsys, gateway_url) -> None:
    gateway = _Gateway({"status": "ok", "projects": [_PROJECT]})
    connection = _connection()
    connection.gateway_url = gateway_url
    _common_main_mocks(monkeypatch, ["umrs", "project", "list"])
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request: gateway.open(self, request),
    )

    def no_zmq(*_args, **_kwargs):
        raise AssertionError("project list must not open a ZeroMQ socket")

    monkeypatch.setattr(client_umrs, "_open_control_queue", no_zmq)

    assert _run_main() == 1
    assert "needs an https gateway address" in capsys.readouterr().out
    assert gateway.sent == []


def test_project_list_does_not_fall_back_to_a_named_zmq_server(
    monkeypatch, capsys
) -> None:
    gateway = _Gateway({"status": "ok", "projects": [_PROJECT]})
    _common_main_mocks(
        monkeypatch,
        ["umrs", "--server-ip", "127.0.0.2", "project", "list"],
    )
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request: gateway.open(self, request),
    )

    def no_zmq(*_args, **_kwargs):
        raise AssertionError("project list must not open a ZeroMQ socket")

    monkeypatch.setattr(client_umrs, "_open_control_queue", no_zmq)

    assert _run_main() == 1
    assert "asks the gateway of the profile" in capsys.readouterr().out
    assert gateway.sent == []


def test_project_https_transport_uses_the_profile_gateway() -> None:
    config = TransportConfig(_GATEWAY, "caller-token")
    assert config.gateway_url == _GATEWAY
    assert config.api_key == "caller-token"
