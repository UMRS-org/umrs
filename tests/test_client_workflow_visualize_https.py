"""HTTPS workflow visualization through the command-line entry point."""

from __future__ import annotations

from types import SimpleNamespace

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult

_GATEWAY = "https://gateway.example/site"
_WORKFLOW = {
    "name": "demo",
    "steps": [
        {"name": "extract", "entrypoint": "steps:Extract", "depends_on": []},
        {
            "name": "transform",
            "entrypoint": "steps:Transform",
            "depends_on": ["extract"],
        },
    ],
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.reply = HTTPResult(200, {"workflows": [_WORKFLOW], "count": 1})

    def open(self, _transport, request):
        self.sent.append(request)
        return self.reply


@pytest.fixture
def umrs(monkeypatch, tmp_path, capsys):
    """Run ``main()`` with an HTTPS profile and forbid every ZeroMQ opening."""
    for name in ("UMRS_JWT_TOKEN", "UMRS_API_KEY", "UMRS_SERVER_HOST", "UMRS_CONTROL_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    profile = tmp_path / "site.json"
    profile.with_suffix(".token").write_text("file-token\n", encoding="utf-8")
    connection = SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="site",
        profile_path=str(profile),
        server_host="127.0.0.1",
        control_port=5555,
        tunnel_mode=False,
        health_check_timeout_ms=10,
    )
    config = SimpleNamespace(
        user=SimpleNamespace(path=None, valid=False),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kw: connection)
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kw: config)
    for name in ("MessageQueue", "UMRSControlAPI", "_bootstrap_curve_session_or_exit"):
        monkeypatch.setattr(client_umrs, name, lambda *_a, **_kw: pytest.fail("ZeroMQ was opened"))

    def command(*argv):
        monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", *argv])
        with pytest.raises(SystemExit) as stopped:
            client_umrs.main()
        return stopped.value.code, capsys.readouterr().out

    return SimpleNamespace(command=command)


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request: fake.open(self, request),
    )
    return fake


def test_visualize_uses_https_workflow_list(umrs, gateway):
    code, out = umrs.command("workflow", "visualize", "demo")

    assert code == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert (request.method, request.full_url) == (
        "GET",
        f"{_GATEWAY}/gw/workflows?name=demo",
    )
    assert out == (
        "\nWorkflow DAG: demo\n"
        + "─" * 60
        + "\n"
        + "  Level 0      │ extract\n"
        + "               │\n"
        + "  Level 1      │ transform ← extract\n"
        + "─" * 60
        + "\n"
        + "  Total steps: 2, Levels: 2\n"
    )


def test_visualize_dot_uses_https_workflow_list(umrs, gateway):
    code, out = umrs.command("workflow", "visualize", "demo", "--format", "dot")

    assert code == 0
    assert len(gateway.sent) == 1
    assert gateway.sent[0].full_url == f"{_GATEWAY}/gw/workflows?name=demo"
    assert out == (
        "digraph demo {\n"
        "  rankdir=TB;\n"
        "  node [shape=box, style=filled, fillcolor=lightblue];\n"
        '  "extract";\n'
        '  "transform";\n'
        '  "extract" -> "transform";\n'
        "}\n"
    )


def test_visualize_json_output_still_renders_dag(umrs, gateway):
    code, out = umrs.command("--output", "json", "workflow", "visualize", "demo")

    assert code == 0
    assert "Workflow DAG: demo" in out
    assert '"workflows"' not in out


@pytest.mark.parametrize(
    ("workflows", "message"),
    [
        ([], "Workflow 'demo' not found"),
        ([{"name": "demo", "steps": []}], "Workflow 'demo' has no steps"),
    ],
)
def test_visualize_definition_failures_return_nonzero(umrs, gateway, workflows, message):
    gateway.reply = HTTPResult(200, {"workflows": workflows, "count": len(workflows)})

    code, out = umrs.command("workflow", "visualize", "demo")

    assert code == 1
    assert out == f"✗ {message}\n"


@pytest.mark.parametrize("output_format", ["ascii", "dot"])
def test_visualize_cycle_returns_clean_error(umrs, gateway, output_format):
    gateway.reply = HTTPResult(
        200,
        {
            "workflows": [
                {
                    "name": "demo",
                    "steps": [
                        {"name": "one", "depends_on": ["two"]},
                        {"name": "two", "depends_on": ["one"]},
                    ],
                }
            ],
            "count": 1,
        },
    )

    code, out = umrs.command("workflow", "visualize", "demo", "--format", output_format)

    assert code == 1
    assert "status=error" in out
    assert "action=workflow visualize" in out
    assert "Cycle detected" in out
    assert "Traceback" not in out


def test_visualize_malformed_definition_returns_clean_error(umrs, gateway):
    gateway.reply = HTTPResult(200, {"workflows": [{"name": "demo", "steps": [None]}]})

    code, out = umrs.command("workflow", "visualize", "demo")

    assert code == 1
    assert "status=error" in out
    assert "action=workflow visualize" in out
    assert "Traceback" not in out
