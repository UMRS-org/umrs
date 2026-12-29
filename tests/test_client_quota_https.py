"""``umrs quota show`` reads the caller's units without opening ZeroMQ."""

from __future__ import annotations

from types import SimpleNamespace

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig

_GATEWAY = "https://gateway.example/site"
_UNITS = {
    "user_id": "alice",
    "cpu_process": {"current": 2, "limit": 4},
    "disk_bytes": {"current": 1234, "limit": 5000},
    "disk_reserved_bytes": 77,
    "sessions": {"current": 1, "limit": 3},
    "tokens_today": {"current": 99, "limit": None},
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, _UNITS)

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
def umrs(monkeypatch, capsys):
    connection = SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="test",
        profile_path=None,
        server_host=None,
        control_port=None,
    )
    monkeypatch.setattr(
        client_umrs, "resolve_connection", lambda **_kwargs: connection
    )
    monkeypatch.setattr(client_umrs, "_try_read_r4_token", lambda _name: "token")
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


def test_quota_show_prints_the_callers_units_over_https(umrs, gateway):
    code, out = umrs.command("quota", "show")

    assert code == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.get_method() == "GET"
    assert request.full_url == f"{_GATEWAY}/gw/quota/units"
    assert "alice" in out
    for name, units in (
        ("cpu_process", "current=2 limit=4"),
        ("disk_bytes", "current=1234 limit=5000"),
        ("sessions", "current=1 limit=3"),
        ("tokens_today", "current=99 limit=None"),
        ("disk_reserved_bytes", "77"),
    ):
        assert name in out
        assert units in out


def test_quota_show_prints_estimated_daily_usd(umrs, gateway):
    gateway.answer = HTTPResult(
        200,
        {**_UNITS, "estimated_usd_today": {"current": 12.5, "limit": 20}},
    )

    code, out = umrs.command("quota", "show")

    assert code == 0
    assert any(
        "estimated_usd_today" in line and "current=12.5 limit=20 USD" in line
        for line in out.splitlines()
    )


def test_quota_show_reads_a_server_without_the_reserved_field(umrs, gateway):
    older = {k: v for k, v in _UNITS.items() if k != "disk_reserved_bytes"}
    gateway.answer = HTTPResult(200, older)

    code, out = umrs.command("quota", "show")

    assert code == 0
    assert "disk_reserved_bytes" not in out


def test_quota_show_returns_the_servers_error_message(umrs, gateway):
    gateway.answer = HTTPResult(
        503,
        {"error": "quota.unavailable", "message": "quota database is offline"},
        platform_error_code="quota.unavailable",
    )

    code, out = umrs.command("quota", "show")

    assert code == 1
    assert "quota database is offline" in out
    assert "quota.unavailable" in out


def test_quota_show_reports_an_unreadable_pole(umrs, gateway):
    gateway.answer = HTTPResult(200, {**_UNITS, "sessions": None})

    code, out = umrs.command("quota", "show")

    assert code == 0
    assert "sessions" in out
    assert "not known" in out


def test_top_level_help_lists_quota(umrs):
    code, out = umrs.command("--help")

    assert code == 0
    assert "quota" in out


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
def test_quota_show_needs_an_https_gateway(umrs, gateway, gateway_url):
    umrs.connection.gateway_url = gateway_url

    code, out = umrs.command("quota", "show")

    assert code == 1
    assert "needs an https gateway address" in out
    assert gateway.sent == []


def test_quota_show_does_not_fall_back_to_a_named_zeromq_server(umrs, gateway):
    code, out = umrs.command("--server-ip", "127.0.0.2", "quota", "show")

    assert code == 1
    assert "asks the gateway of the profile" in out
    assert gateway.sent == []
