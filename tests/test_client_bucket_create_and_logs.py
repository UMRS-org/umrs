"""Exercise bucket creation and workflow logs through the real ``umrs`` parser."""

from __future__ import annotations

import json
from types import SimpleNamespace

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult


def _connection() -> SimpleNamespace:
    return SimpleNamespace(
        gateway_url=None,
        profile_name=None,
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


def _run_main(monkeypatch: pytest.MonkeyPatch, argv: list[str], queue) -> None:
    monkeypatch.setattr(client_umrs.sys, "argv", argv)
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: _connection())
    monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", lambda _conn: None)
    monkeypatch.setattr(client_umrs, "_open_control_queue", lambda _conn: queue)
    monkeypatch.setattr(
        client_umrs,
        "resolve_loaded_config",
        lambda **_kwargs: _config_state(),
    )


class _BucketTransport:
    def __init__(self) -> None:
        self.created: list[str] = []

    def check_bucket_name(self, name: str) -> None:
        assert name

    def create_bucket(self, name: str) -> None:
        self.created.append(name)


class _WorkflowQueue:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str, str]] = []
        self.closed = False

    def is_server_ready(self, timeout_ms: int) -> bool:
        assert timeout_ms == 5000
        return True

    def request_model_command(
        self, client_id: str, command: str, payload: str, timeout_ms: int
    ) -> str:
        assert timeout_ms == 60_000
        self.requests.append((client_id, command, payload))
        return json.dumps(
            {"status": "ok", "logs": [], "execution": {"status": "succeeded"}}
        )

    def close(self) -> None:
        self.closed = True


def test_bucket_create_uses_name_from_main_parser(monkeypatch, capsys) -> None:
    transport = _BucketTransport()
    queue = _WorkflowQueue()
    _run_main(monkeypatch, ["umrs", "bucket", "create", "research-data"], queue)
    monkeypatch.setattr(client_umrs, "_s3", lambda: transport)

    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()

    assert stopped.value.code == 0
    assert transport.created == ["research-data"]
    assert "Bucket 'research-data' created" in capsys.readouterr().out


def _assert_logs_result(requests, capsys, follow: bool) -> None:
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "GET"
    assert request.full_url == (
        "https://gateway.example/site/gw/workflows/executions/execution-123/logs?tail=25"
    )
    output = capsys.readouterr().out
    if follow:
        assert "Workflow reached terminal state: succeeded" in output
    else:
        assert "No logs available" in output


@pytest.mark.parametrize("follow", [False, True])
def test_workflow_logs_reaches_handler_through_main_parser(
    monkeypatch, capsys, follow: bool
) -> None:
    argv = ["umrs", "workflow", "logs", "execution-123", "--tail", "25"]
    if follow:
        argv.append("--follow")
    _run_main(monkeypatch, argv, None)
    connection = _connection()
    connection.gateway_url = "https://gateway.example/site"
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(
        client_umrs,
        "_open_control_queue",
        lambda _conn: pytest.fail("workflow logs opened a ZeroMQ queue"),
    )
    monkeypatch.setattr(
        client_umrs,
        "_bootstrap_curve_session_or_exit",
        lambda _conn: pytest.fail("workflow logs bootstrapped ZeroMQ"),
    )
    monkeypatch.setattr(client_umrs, "_resolve_session_jwt", lambda _conn: "test-token")
    requests = []

    def open_gateway(_transport, request):
        requests.append(request)
        return HTTPResult(
            200,
            {
                "execution": {"execution_id": "execution-123", "status": "succeeded"},
                "logs": [],
            },
        )

    monkeypatch.setattr(transport_module.GatewayTransport, "_open", open_gateway)
    monkeypatch.setattr(client_umrs.time, "sleep", lambda _seconds: None)

    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()

    assert stopped.value.code == 0
    _assert_logs_result(requests, capsys, follow)
