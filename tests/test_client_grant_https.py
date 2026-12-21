"""Asset grants are created, listed, read and revoked over HTTPS only."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig

_GATEWAY = "https://gateway.example/site"
_GRANT = {
    "grant_id": "grant-1",
    "asset_kind": "model",
    "asset_id": "model-1",
    "grantee_kind": "user",
    "grantee_id": "bob",
    "version_pin": "v3",
    "expires_at": "2027-01-02T03:04:05Z",
    "created_by": "alice",
    "created_at": "2026-12-21T00:00:00Z",
}
_REPLY = {"status": "ok", "grants": [_GRANT]}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, _REPLY)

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
    """Run a command while making any ZeroMQ connection a test failure."""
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
    monkeypatch.setattr(
        client_umrs,
        "_https_transport",
        lambda ctx: transport_module.GatewayTransport(
            TransportConfig(ctx.connection.gateway_url, "token")
        ),
    )
    for name in ("MessageQueue", "_bootstrap_curve_session_or_exit"):
        monkeypatch.setattr(
            client_umrs,
            name,
            lambda *_args, **_kwargs: pytest.fail("ZeroMQ was opened"),
        )

    class Runner:
        @staticmethod
        def command(*args):
            monkeypatch.setattr(sys, "argv", ["umrs", *args])
            with pytest.raises(SystemExit) as exited:
                client_umrs.main()
            return exited.value.code, capsys.readouterr().out

    runner = Runner()
    runner.connection = connection
    return runner


def test_grant_create_sends_the_grant_body_and_prints_the_reply(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "grant": _GRANT})

    code, out = umrs.command(
        "grant",
        "create",
        "model",
        "model-1",
        "user",
        "bob",
        "--version-pin",
        "v3",
        "--expires-at",
        "2027-01-02T03:04:05Z",
    )

    assert code == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.get_method() == "POST"
    assert urlsplit(request.full_url).path == "/site/gw/grants"
    assert json.loads(request.data) == {
        "asset_kind": "model",
        "asset_id": "model-1",
        "grantee_kind": "user",
        "grantee_id": "bob",
        "version_pin": "v3",
        "expires_at": "2027-01-02T03:04:05Z",
    }
    assert "grant-1" in out
    assert "model-1" in out


def test_grant_create_omits_optional_fields(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "grant": _GRANT})

    code, _ = umrs.command("grant", "create", "workflow", "wf-1", "project", "research")

    assert code == 0
    assert json.loads(gateway.sent[0].data) == {
        "asset_kind": "workflow",
        "asset_id": "wf-1",
        "grantee_kind": "project",
        "grantee_id": "research",
    }


def test_grant_list_sends_asset_filters(umrs, gateway):
    code, out = umrs.command("grant", "list", "model", "model-1")

    assert code == 0
    request = gateway.sent[0]
    assert request.get_method() == "GET"
    assert urlsplit(request.full_url).path == "/site/gw/grants"
    assert parse_qs(urlsplit(request.full_url).query) == {
        "asset_kind": ["model"],
        "asset_id": ["model-1"],
    }
    assert "grant-1" in out


def test_grant_mine_reads_the_callers_grants(umrs, gateway):
    code, out = umrs.command("grant", "mine")

    assert code == 0
    request = gateway.sent[0]
    assert request.get_method() == "GET"
    assert urlsplit(request.full_url).path == "/site/gw/grants/mine"
    assert urlsplit(request.full_url).query == ""
    assert "grant-1" in out


def test_grant_revoke_posts_to_the_grant_and_prints_the_reply(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "revoked": True})

    code, out = umrs.command("grant", "revoke", "grant-1")

    assert code == 0
    request = gateway.sent[0]
    assert request.get_method() == "POST"
    assert urlsplit(request.full_url).path == "/site/gw/grants/grant-1/revoke"
    assert request.data is None
    assert "revoked" in out


def test_grant_json_output_is_the_server_reply(umrs, gateway):
    code, out = umrs.command("--output", "json", "grant", "mine")

    assert code == 0
    assert json.loads(out) == _REPLY


@pytest.mark.parametrize("asset_kind", ["model", "knowledge_graph", "endpoint", "workflow"])
def test_grant_parser_accepts_every_server_asset_kind(umrs, gateway, asset_kind):
    code, _ = umrs.command("grant", "list", asset_kind, "asset-1")

    assert code == 0
    assert parse_qs(urlsplit(gateway.sent[-1].full_url).query)["asset_kind"] == [asset_kind]


@pytest.mark.parametrize("asset_kind", ["bucket", "bundle", "circle"])
def test_grant_parser_refuses_an_unknown_asset_kind(monkeypatch, capsys, asset_kind):
    monkeypatch.setattr(
        sys,
        "argv",
        ["umrs", "grant", "create", asset_kind, "asset-1", "user", "bob"],
    )

    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()

    assert stopped.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_grant_parser_refuses_an_unknown_grantee_kind(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["umrs", "grant", "create", "model", "model-1", "group", "bob"],
    )

    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()

    assert stopped.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_grant_server_refusal_is_printed_and_fails(umrs, gateway):
    gateway.answer = HTTPResult(
        403,
        {"detail": {"code": "grants.forbidden", "message": "not an asset writer"}},
        platform_error_code="grants.forbidden",
    )

    code, out = umrs.command("grant", "revoke", "grant-1")

    assert code == 1
    assert "not an asset writer" in out
    assert "grants.forbidden" in out


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
def test_grant_commands_need_an_https_gateway(umrs, gateway, gateway_url):
    umrs.connection.gateway_url = gateway_url

    code, out = umrs.command("grant", "mine")

    assert code == 1
    assert "needs an https gateway address" in out
    assert gateway.sent == []


def test_grant_does_not_fall_back_to_a_named_zeromq_server(umrs, gateway):
    code, out = umrs.command("--server-ip", "127.0.0.2", "grant", "mine")

    assert code == 1
    assert "not a ZeroMQ server" in out
    assert gateway.sent == []
