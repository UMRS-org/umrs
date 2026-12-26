"""Scientific catalog reads use the canonical client's HTTPS transport."""

from __future__ import annotations

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig

_GATEWAY = "https://gateway.example/site"
_CATALOG = {
    "catalog_id": "scat-1",
    "project_id": "proj-a",
    "name": "mof-defects",
    "version": "0.1.0",
    "description": "MOF defect analysis catalog",
    "member_graph_ids": ["kg-1"],
    "skill_ids": ["skl-1"],
    "status": "active",
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, {"catalogs": []})

    def open(self, _transport, request, **_kwargs):
        self.sent.append(request)
        return self.answer


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request, **kwargs: fake.open(self, request, **kwargs),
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
        raise AssertionError("catalog reads must not open a ZeroMQ socket")

    monkeypatch.setattr(client_umrs, "_open_control_queue", no_zmq)
    monkeypatch.setattr(client_umrs, "MessageQueue", no_zmq)

    class Runner:
        def command(self, *args):
            monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", *args])
            with pytest.raises(SystemExit) as exc:
                client_umrs.main()
            captured = capsys.readouterr()
            return exc.value.code, captured.out + captured.err

    return Runner()


def _run_success(umrs, *command):
    code, out = umrs.command(*command)
    assert code == 0
    return out


def _assert_catalog_read(gateway, index, path, query, out):
    assert len(gateway.sent) == index + 1
    request = gateway.sent[index]
    assert request.get_method() == "GET"
    parsed = urlsplit(request.full_url)
    assert parsed.path == path
    assert parse_qs(parsed.query) == query
    assert request.data is None
    for key in ("catalog_id", "name", "version"):
        assert str(_CATALOG[key]) in out


def test_catalog_list_and_show_read_https(umrs, gateway):
    gateway.answer = HTTPResult(200, {"catalogs": [_CATALOG]})
    out = _run_success(umrs, "catalog", "list", "--project-id", "proj a")

    _assert_catalog_read(
        gateway,
        0,
        "/site/gw/scientific-catalogs",
        {"project_id": ["proj a"]},
        out,
    )

    gateway.answer = HTTPResult(200, _CATALOG)
    out = _run_success(umrs, "catalog", "show", "scat/1")

    _assert_catalog_read(
        gateway,
        1,
        "/site/gw/scientific-catalogs/scat%2F1",
        {},
        out,
    )
    assert "active" in out


def test_catalog_list_and_show_json_preserve_the_replies(umrs, gateway):
    list_reply = {"catalogs": [_CATALOG], "request_id": "req-list"}
    gateway.answer = HTTPResult(200, list_reply)
    out = _run_success(umrs, "catalog", "list", "--json")
    assert json.loads(out) == {"status": "ok", **list_reply}

    show_reply = {**_CATALOG, "request_id": "req-show"}
    gateway.answer = HTTPResult(200, show_reply)
    out = _run_success(umrs, "catalog", "show", "scat-1", "--json")
    expected_show = dict(show_reply)
    expected_show["catalog_status"] = expected_show.pop("status")
    assert json.loads(out) == {"status": "ok", **expected_show}


def test_catalog_http_errors_return_nonzero_without_success(umrs, gateway):
    gateway.answer = HTTPResult(503, {"detail": "catalog service unavailable"})
    code, out = umrs.command("catalog", "list")

    assert code == 1
    assert "catalog service unavailable" in out
    assert "CATALOG ID" not in out
    assert "(no catalogs)" not in out

    gateway.answer = HTTPResult(404, {"detail": "scientific catalog not found"})
    code, out = umrs.command("catalog", "show", "scat-missing")

    assert code == 1
    assert "scientific catalog not found" in out
    assert "Scientific catalog" not in out.replace("scientific catalog not found", "")
    assert "scat-missing" not in out.replace("scientific catalog not found", "")


def test_catalog_reads_do_not_fall_back_to_a_named_zmq_server(umrs, gateway):
    for command in (("catalog", "list"), ("catalog", "show", "scat-1")):
        code, out = umrs.command("--server-ip", "127.0.0.2", *command)

        assert code == 1
        assert "not a ZeroMQ server" in out
    assert gateway.sent == []
