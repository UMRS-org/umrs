"""The agent MCP must not send a saved token to a different gateway."""

from __future__ import annotations

import json

import pytest
from umrs.agent_mcp import cli
from umrs.agent_mcp.config import resolve_config

_PROFILE_URL = "https://gateway.example/saved"
_OTHER_URL = "https://gateway.example/other"
_SAVED_TOKEN = "synthetic-saved-token"


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "UMRS_GATEWAY_URL",
        "UMRS_API_KEY",
        "UMRS_JWT",
        "UMRS_PROFILE",
        "UMRS_API_PREFIX",
        "UMRS_MCP_TIMEOUT",
        "UMRS_MCP_MAX_RISK",
        "UMRS_MCP_OUTPUT_CHAR_BUDGET",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def saved_profile(tmp_path, monkeypatch: pytest.MonkeyPatch):
    config_home = tmp_path / "umrs"
    connections = config_home / "connections"
    connections.mkdir(parents=True)
    profile = connections / "saved.json"
    profile.write_text(
        json.dumps(
            {
                "name": "saved",
                "mode": "direct",
                "gateway_url": _PROFILE_URL,
                "zmq": {"host": "127.0.0.1"},
            }
        ),
        encoding="utf-8",
    )
    profile.with_suffix(".token").write_text(f"{_SAVED_TOKEN}\n", encoding="utf-8")
    (config_home / "current_connection_profile").write_text("saved\n", encoding="utf-8")
    monkeypatch.setenv("UMRS_CONFIG", str(config_home))


def test_cli_refuses_a_saved_token_for_another_address_before_starting(
    saved_profile, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    started = []

    class RecordingServer:
        def __init__(self, config):
            started.append(config)

        def run_stdio(self):
            pass

    monkeypatch.setenv("UMRS_GATEWAY_URL", _OTHER_URL)
    monkeypatch.setattr(cli, "UMRSAgentMCPServer", RecordingServer)

    assert cli.main([]) == 2

    assert started == []
    error = capsys.readouterr().err
    assert _OTHER_URL in error
    assert "umrs login" in error
    assert _SAVED_TOKEN not in error


@pytest.mark.parametrize("token_variable", ["UMRS_API_KEY", "UMRS_JWT"])
def test_direct_environment_token_still_works_with_another_saved_profile(
    saved_profile,
    monkeypatch: pytest.MonkeyPatch,
    token_variable: str,
):
    monkeypatch.setenv("UMRS_GATEWAY_URL", _OTHER_URL)
    monkeypatch.setenv(token_variable, "synthetic-direct-token")

    resolved = resolve_config()

    assert resolved.gateway_url == _OTHER_URL
    assert resolved.api_key == "synthetic-direct-token"


def test_saved_token_accepts_equivalent_trailing_slash_address(
    saved_profile, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("UMRS_GATEWAY_URL", f"{_PROFILE_URL}/")

    resolved = resolve_config()

    assert resolved.gateway_url == _PROFILE_URL
    assert resolved.api_key == _SAVED_TOKEN
