"""``umrs bucket access`` shows and changes sharing over HTTPS only."""

from __future__ import annotations

import json
from types import SimpleNamespace

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig

_GATEWAY = "https://gateway.example/site"
_BUCKET = "alice.research.images"
_ACCESS = {
    "bucket": _BUCKET,
    "owner": "alice",
    "access": ["user:bob", "project:research"],
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, _ACCESS)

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
            monkeypatch.setattr("sys.argv", ["umrs", *args])
            with pytest.raises(SystemExit) as exited:
                client_umrs.main()
            return exited.value.code, capsys.readouterr().out

    runner = Runner()
    runner.connection = connection
    return runner


def test_bucket_access_show_reads_and_prints_the_access_list(umrs, gateway):
    code, out = umrs.command("bucket", "access", _BUCKET)

    assert code == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.get_method() == "GET"
    assert request.full_url == f"{_GATEWAY}/gw/buckets/{_BUCKET}/access"
    assert request.data is None
    assert f"{_BUCKET}  owner: alice" in out
    assert "access: user:bob, project:research" in out


def test_bucket_access_set_replaces_the_access_list(umrs, gateway):
    scopes = ["user:bob", "circle:research/lab"]
    gateway.answer = HTTPResult(200, {**_ACCESS, "access": scopes})

    code, out = umrs.command("bucket", "access", _BUCKET, "--set", scopes[0], "--set", scopes[1])

    assert code == 0
    request = gateway.sent[0]
    assert request.get_method() == "PUT"
    assert request.full_url == f"{_GATEWAY}/gw/buckets/{_BUCKET}/access"
    assert json.loads(request.data) == {"access": scopes}
    assert "access: user:bob, circle:research/lab" in out


def test_bucket_access_private_sends_an_empty_access_list(umrs, gateway):
    gateway.answer = HTTPResult(200, {**_ACCESS, "access": []})

    code, out = umrs.command("bucket", "access", _BUCKET, "--private")

    assert code == 0
    request = gateway.sent[0]
    assert request.get_method() == "PUT"
    assert json.loads(request.data) == {"access": []}
    assert "access: owner only" in out


def test_bucket_access_prints_a_server_refusal_and_fails(umrs, gateway):
    gateway.answer = HTTPResult(
        403,
        {
            "detail": {
                "code": "bucket_denied",
                "message": "Only the owner may change its access",
            }
        },
        platform_error_code="bucket_denied",
    )

    code, out = umrs.command("bucket", "access", _BUCKET, "--private")

    assert code == 1
    assert "Only the owner may change its access" in out
    assert "bucket_denied" in out


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
def test_bucket_access_needs_an_https_gateway(umrs, gateway, gateway_url):
    umrs.connection.gateway_url = gateway_url

    code, out = umrs.command("bucket", "access", _BUCKET)

    assert code == 1
    assert "needs an https gateway address" in out
    assert gateway.sent == []


def test_bucket_access_does_not_fall_back_to_a_named_zeromq_server(umrs, gateway):
    code, out = umrs.command("--server-ip", "127.0.0.2", "bucket", "access", _BUCKET)

    assert code == 1
    assert "not a ZeroMQ server" in out
    assert gateway.sent == []
