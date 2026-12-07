"""Configuration is per-user, bounded and safe by default."""

import pytest

from umrs_mcp.config import MCPConfig, validate_gateway_url


def _env(**changes):
    values = {
        "UMRS_GATEWAY_URL": "https://edge.example.test/rccs",
        "UMRS_GATEWAY_TOKEN": "secret-test-token",
    }
    values.update(changes)
    return values


def test_defaults_are_safe_and_token_is_not_in_repr():
    config = MCPConfig.from_env(_env())
    assert config.max_risk == "safe"
    assert config.output_char_budget == 32_000
    assert "secret-test-token" not in repr(config)


def test_elevated_mode_is_explicit():
    assert MCPConfig.from_env(_env(UMRS_MCP_MAX_RISK="elevated")).max_risk == "elevated"


@pytest.mark.parametrize("risk", ["privileged", "everything", ""])
def test_unbounded_or_unknown_risk_is_refused(risk):
    with pytest.raises(ValueError, match="safe or elevated"):
        MCPConfig.from_env(_env(UMRS_MCP_MAX_RISK=risk))


def test_token_is_required():
    with pytest.raises(ValueError, match="TOKEN is required"):
        MCPConfig.from_env(_env(UMRS_GATEWAY_TOKEN=""))


@pytest.mark.parametrize(
    "url",
    ["http://edge.example.test", "file:///tmp/umrs", "https://user:pass@edge.example.test"],
)
def test_unsafe_gateway_urls_are_refused(url):
    with pytest.raises(ValueError):
        validate_gateway_url(url)


def test_loopback_http_is_allowed_for_development():
    assert validate_gateway_url("http://localhost:8000/") == "http://localhost:8000"


def test_non_numeric_limits_are_refused():
    with pytest.raises(ValueError, match="TIMEOUT_SECONDS must be an integer"):
        MCPConfig.from_env(_env(UMRS_MCP_TIMEOUT_SECONDS="soon"))
