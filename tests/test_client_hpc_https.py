"""``umrs hpc`` reads and links the caller's HPC account without ZeroMQ."""

from __future__ import annotations

import json
from types import SimpleNamespace

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig
from umrs.shared.compat_names import is_agent_request, is_scoped_request

_GATEWAY = "https://gateway.example/site"
_LINK = {"project_id": "team/a", "slurm_account": "alloc1"}
_ACCOUNT = {
    "account": {"login": "alice1", "status": "active"},
    "links": [_LINK],
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, _ACCOUNT)

    def open(self, _transport, request):
        self.sent.append(request)
        return self.answer


@pytest.fixture(autouse=True)
def _own_terminal(monkeypatch):
    monkeypatch.delenv("R4_COMPANION_SESSION", raising=False)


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
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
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


def test_show_prints_the_account_and_its_links(umrs, gateway):
    code, out = umrs.command("hpc", "show")

    assert (code, json.loads(out)) == (0, _ACCOUNT)
    [request] = gateway.sent
    assert (request.get_method(), request.full_url) == ("GET", f"{_GATEWAY}/gw/sites/me/hpc")


def test_show_without_an_account_is_not_an_error(umrs, gateway):
    gateway.answer = HTTPResult(200, {"account": None, "links": []})

    code, out = umrs.command("hpc", "show")

    assert (code, json.loads(out)) == (0, {"account": None, "links": []})


def test_link_sends_the_project_and_the_allocation(umrs, gateway):
    gateway.answer = HTTPResult(200, {"link": _LINK})

    code, out = umrs.command("hpc", "link", "team/a", "--account", "alloc1")

    assert (code, json.loads(out)) == (0, {"link": _LINK})
    [request] = gateway.sent
    assert request.get_method() == "POST"
    assert request.full_url == f"{_GATEWAY}/gw/sites/me/hpc/links"
    assert json.loads(request.data) == _LINK


def test_unlink_escapes_the_project(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "deleted"})

    code, out = umrs.command("hpc", "unlink", "team/a")

    assert (code, json.loads(out)) == (0, {"unlinked": "team/a"})
    [request] = gateway.sent
    assert request.get_method() == "DELETE"
    assert request.full_url == f"{_GATEWAY}/gw/sites/me/hpc/links/team%2Fa"


_CHANGES = [("link", "team", "--account", "alloc1"), ("unlink", "team")]


@pytest.mark.parametrize("change", _CHANGES, ids=lambda change: change[0])
@pytest.mark.parametrize(("session", "agent"), [(None, False), ("0", False), ("s1", True)])
def test_only_a_change_an_assistant_runs_is_marked(
    umrs, gateway, monkeypatch, change, session, agent
):
    """The route's own person check reads these headers."""
    if session is not None:
        monkeypatch.setenv("R4_COMPANION_SESSION", session)

    umrs.command("hpc", *change)

    headers = gateway.sent[0].headers
    assert is_agent_request(headers) is agent
    assert not is_scoped_request(headers)


@pytest.mark.parametrize("command", [("show",), *_CHANGES], ids=lambda command: command[0])
def test_a_refusal_is_printed_and_fails(umrs, gateway, command):
    gateway.answer = HTTPResult(
        403, {"message": "not a live member"}, platform_error_code="projects.forbidden"
    )

    code, out = umrs.command("hpc", *command)

    assert code == 1
    assert "not a live member" in out
    assert "projects.forbidden" in out


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
def test_it_needs_an_https_gateway(umrs, gateway, gateway_url):
    umrs.connection.gateway_url = gateway_url

    code, out = umrs.command("hpc", "unlink", "team")

    assert (code, gateway.sent) == (1, [])
    assert "hpc unlink needs an https gateway address" in out


def test_it_does_not_ask_a_named_zmq_server(umrs, gateway):
    code, out = umrs.command("--server-ip", "127.0.0.2", "hpc", "show")

    assert (code, gateway.sent) == (1, [])
    assert "asks the gateway of the profile" in out
