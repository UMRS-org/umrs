"""A named ZeroMQ server is never replaced by the profile's gateway."""

from __future__ import annotations

from types import SimpleNamespace

import client_umrs
import pytest
from umrs.client import workflow_export

_GATEWAY = "https://gateway.example/site"
_NAMED_SERVERS = [
    (["--server-ip", "127.0.0.2"], {}),
    (["--control-port", "6555"], {}),
    ([], {"UMRS_SERVER_HOST": "127.0.0.2"}),
    ([], {"UMRS_CONTROL_PORT": "6555"}),
]
_ZMQ_COMMANDS = [
    (["model", "list"], "model"),
    (["workflow", "upload", "workflow-dir"], "workflow"),
    (["reload"], "reload"),
]
_GATEWAY_COMMANDS = [
    *_ZMQ_COMMANDS,
    (["bucket", "list"], "bucket"),
    (["workflow", "export", "example"], "workflow"),
]


@pytest.fixture(autouse=True)
def _clear_named_server_environment(monkeypatch):
    for name in ("UMRS_SERVER_HOST", "UMRS_CONTROL_PORT"):
        monkeypatch.delenv(name, raising=False)


def _config_state():
    return SimpleNamespace(
        user=SimpleNamespace(path="user.json", valid=True),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )


def _prepare_main(monkeypatch, argv, gateway_url=_GATEWAY):
    connection = SimpleNamespace(
        gateway_url=gateway_url,
        profile_name="test-profile",
        profile_path=None,
        server_host="127.0.0.2",
        control_port=6555,
        tunnel_mode=False,
        health_check_timeout_ms=5000,
    )
    queue = SimpleNamespace(close=lambda: None)
    opened = []
    monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", *argv])
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", lambda _conn: None)
    monkeypatch.setattr(
        client_umrs,
        "_open_control_queue",
        lambda conn: opened.append(conn) or queue,
    )
    monkeypatch.setattr(
        client_umrs,
        "_ready_control_queue_or_exit",
        lambda _conn, control_mq, **_kwargs: control_mq,
    )
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kwargs: _config_state())
    monkeypatch.setattr(client_umrs, "load_client_cfg_file", lambda _path: {"username": "tester"})
    monkeypatch.setattr(client_umrs, "build_buckets_cfg", lambda _user: {})
    monkeypatch.setattr(client_umrs, "_get_api_key_from_profile", lambda _ctx: None)
    return queue, opened


def _main_exit_code():
    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()
    return stopped.value.code


def _set_named_server(monkeypatch, environment):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize(("flags", "environment"), _NAMED_SERVERS)
@pytest.mark.parametrize(("command", "action"), _ZMQ_COMMANDS)
def test_zmq_commands_use_the_named_server(monkeypatch, flags, environment, command, action):
    _set_named_server(monkeypatch, environment)
    queue, opened = _prepare_main(monkeypatch, [*flags, *command])
    contexts = []
    monkeypatch.setitem(
        client_umrs._ACTION_HANDLERS,
        action,
        lambda ctx: contexts.append(ctx) or 0,
    )

    assert _main_exit_code() == 0
    assert opened
    assert contexts[0].control_mq is queue


@pytest.mark.parametrize(("flags", "environment"), _NAMED_SERVERS)
def test_bucket_list_refuses_a_named_server_before_http(monkeypatch, capsys, flags, environment):
    _set_named_server(monkeypatch, environment)
    _queue, opened = _prepare_main(monkeypatch, [*flags, "bucket", "list", "demo"])
    requests = []
    monkeypatch.setattr(
        client_umrs,
        "_probe_remote_buckets",
        lambda *_args, **_kwargs: requests.append("bucket") or {"remote_names": []},
    )

    assert _main_exit_code() == 1
    out = capsys.readouterr().out
    assert "bucket list asks the gateway of the profile, not a ZeroMQ server" in out
    assert requests == []
    assert opened == []


def test_bucket_list_refuses_before_opening_a_queue_without_a_gateway(monkeypatch, capsys):
    _queue, opened = _prepare_main(
        monkeypatch, ["--server-ip", "127.0.0.2", "bucket", "list"], gateway_url=None
    )

    assert _main_exit_code() == 1
    assert opened == []
    assert "not a ZeroMQ server" in capsys.readouterr().out


@pytest.mark.parametrize(("flags", "environment"), _NAMED_SERVERS)
def test_workflow_export_refuses_a_named_server_before_http(
    monkeypatch, capsys, tmp_path, flags, environment
):
    _set_named_server(monkeypatch, environment)
    dest = tmp_path / "export.zip"
    argv = [*flags, "workflow", "export", "example", "--dest", str(dest)]
    _queue, opened = _prepare_main(monkeypatch, argv)
    requests = []
    monkeypatch.setattr(
        workflow_export,
        "download_workflow_export",
        lambda *_args, **_kwargs: requests.append("export") or {"files": [], "excluded": []},
    )

    assert _main_exit_code() == 1
    out = capsys.readouterr().out
    assert "workflow export asks the gateway of the profile, not a ZeroMQ server" in out
    assert requests == []
    assert opened == []
    assert not dest.exists()


def test_workflow_export_refuses_before_opening_a_queue_without_a_gateway(monkeypatch, capsys):
    _queue, opened = _prepare_main(
        monkeypatch,
        ["--server-ip", "127.0.0.2", "workflow", "export", "example"],
        gateway_url=None,
    )

    assert _main_exit_code() == 1
    assert opened == []
    assert "not a ZeroMQ server" in capsys.readouterr().out


@pytest.mark.parametrize(("command", "action"), _GATEWAY_COMMANDS)
def test_commands_keep_gateway_dispatch_without_a_named_server(monkeypatch, command, action):
    _queue, opened = _prepare_main(monkeypatch, command)
    contexts = []
    monkeypatch.setitem(
        client_umrs._ACTION_HANDLERS,
        action,
        lambda ctx: contexts.append(ctx) or 0,
    )

    assert _main_exit_code() == 0
    assert opened == []
    assert contexts[0].control_mq is None


@pytest.mark.parametrize(("flags", "environment"), _NAMED_SERVERS)
def test_ping_keeps_gateway_dispatch_with_a_named_server(monkeypatch, flags, environment):
    _set_named_server(monkeypatch, environment)
    _queue, opened = _prepare_main(monkeypatch, [*flags, "ping"])
    contexts = []
    monkeypatch.setitem(
        client_umrs._ACTION_HANDLERS,
        "ping",
        lambda ctx: contexts.append(ctx) or 0,
    )

    assert _main_exit_code() == 0
    assert opened == []
    assert contexts[0].control_mq is None


@pytest.mark.parametrize("named", [False, True])
def test_workflow_upload_selects_zmq_only_for_a_named_server(monkeypatch, named):
    args = SimpleNamespace(
        server_ip="127.0.0.2" if named else None,
        control_port=None,
    )
    ctx = SimpleNamespace(args=args, control_mq=object())
    calls = []
    monkeypatch.setattr(client_umrs, "_get_gateway_url_from_ctx", lambda _ctx: _GATEWAY)
    monkeypatch.setattr(client_umrs, "_get_api_key_from_profile", lambda _ctx: "test-key")
    monkeypatch.setattr(
        client_umrs,
        "_upload_workflow_via_zmq",
        lambda *_args: calls.append("zmq") or 0,
    )
    monkeypatch.setattr(
        client_umrs,
        "_upload_workflow_via_gateway",
        lambda *_args: calls.append("gateway") or 0,
    )

    assert client_umrs._dispatch_workflow_upload(ctx, "workflow.zip", "client", "example") == 0
    assert calls == ["zmq" if named else "gateway"]


@pytest.mark.parametrize("named", [False, True])
def test_reload_selects_zmq_only_for_a_named_server(monkeypatch, named):
    args = SimpleNamespace(
        action="reload",
        server_ip="127.0.0.2" if named else None,
        control_port=None,
    )
    ctx = SimpleNamespace(args=args)
    calls = []
    monkeypatch.setattr(client_umrs, "_get_gateway_url_from_ctx", lambda _ctx: _GATEWAY)
    monkeypatch.setattr(client_umrs, "_zmq_maintenance", lambda _ctx: calls.append("zmq") or 0)
    monkeypatch.setattr(
        client_umrs,
        "_http_maintenance_reload",
        lambda *_args: calls.append("gateway") or 0,
    )

    assert client_umrs._action_maintenance(ctx) == 0
    assert calls == ["zmq" if named else "gateway"]
