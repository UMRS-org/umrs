"""Source catalogue reads use the canonical client's HTTPS transport."""

from __future__ import annotations

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig

_GATEWAY = "https://gateway.example/site"
_SOURCE = {
    "id": "src-1",
    "kind": "webdav",
    "scope": "user",
    "owner": "alice",
    "project_id": "",
    "name": "Research files",
    "base_url": "https://files.example/remote",
    "root_path": "/data",
    "host": "files.example:443",
    "lane": "server",
    "has_credential": True,
}
_DIRECTORY = {"name": "images", "path": "images", "is_dir": True}
_FILE = {"name": "a.txt", "path": "images/a.txt", "is_dir": False, "size": 12}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, {"status": "ok", "sources": []})

    def open(self, _transport, request):
        self.sent.append(request)
        return self.answer


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request: fake.open(self, request),
    )
    return fake


@pytest.fixture
def umrs(monkeypatch, capsys):
    connection = SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="test",
        profile_path=None,
        server_host=None,
        control_port=None,
    )
    config_state = SimpleNamespace(
        user=SimpleNamespace(path=None, valid=False),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kwargs: config_state)
    monkeypatch.setattr(
        client_umrs,
        "_https_transport",
        lambda ctx: transport_module.GatewayTransport(
            TransportConfig(ctx.connection.gateway_url, "token")
        ),
    )

    def no_zmq(*_args, **_kwargs):
        raise AssertionError("source reads must not open a ZeroMQ socket")

    monkeypatch.setattr(client_umrs, "_open_control_queue", no_zmq)
    monkeypatch.setattr(client_umrs, "MessageQueue", no_zmq)

    class Runner:
        def command(self, *args):
            monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", *args])
            with pytest.raises(SystemExit) as exc:
                client_umrs.main()
            captured = capsys.readouterr()
            return exc.value.code, captured.out + captured.err

    runner = Runner()
    runner.connection = connection
    return runner


def _run_success(umrs, *command):
    code, out = umrs.command(*command)
    assert code == 0
    return out


def test_source_list_and_tree_commands_use_the_https_api(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "sources": [_SOURCE]})
    out = _run_success(umrs, "source", "list", "--json")

    assert json.loads(out)["sources"] == [_SOURCE]
    assert gateway.sent[-1].get_method() == "GET"
    assert gateway.sent[-1].full_url == f"{_GATEWAY}/gw/sources"

    gateway.answer = HTTPResult(
        200,
        {
            "status": "ok",
            "source_id": "src-1",
            "path": "images/2026",
            "entries": [_DIRECTORY, _FILE],
        },
    )
    out = _run_success(umrs, "source", "tree", "src-1", "--path", "images/2026", "--json")

    assert json.loads(out)["entries"] == [_DIRECTORY, _FILE]
    request = gateway.sent[-1]
    assert request.get_method() == "GET"
    parsed = urlsplit(request.full_url)
    assert parsed.path == "/site/gw/sources/src-1/tree"
    assert parse_qs(parsed.query) == {"path": ["images/2026"]}


def test_source_text_output_labels_entries_and_empty_results(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "sources": [_SOURCE]})
    out = _run_success(umrs, "source", "list")
    assert "src-1" in out
    assert "Research files" in out

    gateway.answer = HTTPResult(
        200, {"status": "ok", "source_id": "src-1", "path": "", "entries": [_DIRECTORY, _FILE]}
    )
    out = _run_success(umrs, "source", "tree", "src-1")
    assert "dir" in out
    assert "file" in out
    assert "images/a.txt" in out

    gateway.answer = HTTPResult(200, {"status": "ok", "sources": []})
    out = _run_success(umrs, "source", "list")
    assert "no sources" in out

    gateway.answer = HTTPResult(
        200, {"status": "ok", "source_id": "src-1", "path": "", "entries": []}
    )
    out = _run_success(umrs, "source", "tree", "src-1")
    assert "no entries" in out


def test_source_reads_do_not_fall_back_to_a_named_zmq_server(umrs, gateway):
    code, out = umrs.command("--server-ip", "127.0.0.2", "source", "list")

    assert code == 1
    assert "not a ZeroMQ server" in out
    assert gateway.sent == []
