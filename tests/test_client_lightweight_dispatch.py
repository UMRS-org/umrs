from __future__ import annotations

from types import SimpleNamespace

import client_umrs
import pytest


def _config_state():
    return SimpleNamespace(
        user=SimpleNamespace(path=None, valid=False),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )


def _connection(gateway_url="https://gateway.example/rccs"):
    return SimpleNamespace(
        gateway_url=gateway_url,
        profile_name="rccs",
        server_host="127.0.0.1",
        control_port=5555,
        tunnel_mode=False,
        health_check_timeout_ms=5000,
    )


@pytest.mark.parametrize(
    "argv,action,gateway_url",
    [
        (["umrs", "ping"], "ping", "https://gateway.example/rccs"),
        (["umrs", "bucket", "list"], "bucket", "https://gateway.example/rccs"),
        (["umrs", "model", "list"], "model", "https://gateway.example/rccs"),
        (
            ["umrs", "workflow", "upload", "/tmp/workflow"],
            "workflow",
            "https://gateway.example/rccs",
        ),
        (["umrs", "workflow", "export", "wf"], "workflow", "https://gateway.example/rccs"),
        (["umrs", "workflow", "validate-sandbox", "/tmp/workflow"], "workflow", None),
    ],
)
def test_lightweight_main_dispatch_never_constructs_zmq(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    action: str,
    gateway_url: str | None,
) -> None:
    contexts = []
    monkeypatch.setattr(client_umrs.sys, "argv", argv)
    monkeypatch.setattr(
        client_umrs, "resolve_connection", lambda **_kwargs: _connection(gateway_url)
    )
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kwargs: _config_state())
    monkeypatch.setattr(
        client_umrs,
        "MessageQueue",
        lambda *_args, **_kwargs: pytest.fail("unexpected ZMQ construction"),
    )
    monkeypatch.setattr(
        client_umrs,
        "_bootstrap_curve_session_or_exit",
        lambda *_: pytest.fail("unexpected CURVE bootstrap"),
    )

    def handler(ctx):
        contexts.append(ctx)
        return 0

    monkeypatch.setitem(client_umrs._ACTION_HANDLERS, action, handler)
    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()

    assert stopped.value.code == 0
    assert len(contexts) == 1
    assert contexts[0].control_mq is None


@pytest.mark.parametrize(
    "argv",
    [
        ["umrs", "experience", "list"],
        ["umrs", "experience", "add", "/tmp/experience.json"],
        ["umrs", "experience", "remove", "xp"],
        ["umrs", "experience", "recover", "xp"],
    ],
)
def test_local_experience_actions_never_construct_zmq(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    contexts = []
    monkeypatch.setattr(client_umrs.sys, "argv", argv)
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: _connection())
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kwargs: _config_state())
    monkeypatch.setattr(
        client_umrs,
        "MessageQueue",
        lambda *_args, **_kwargs: pytest.fail("unexpected ZMQ construction"),
    )
    monkeypatch.setattr(
        client_umrs, "_handle_experience_command", lambda ctx: contexts.append(ctx) or 0
    )

    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()

    assert stopped.value.code == 0
    assert contexts[0].control_mq is None


def test_direct_only_action_still_uses_zmq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", "job", "cancel", "job-1"])
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: _connection())
    monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", lambda *_: None)
    monkeypatch.setattr(client_umrs, "_force_refresh_curve_session", lambda *_: False)

    class Queue:
        def is_server_ready(self, **_kwargs):
            return False

    monkeypatch.setattr(client_umrs, "MessageQueue", lambda **_kwargs: Queue())

    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()

    assert stopped.value.code != 0
