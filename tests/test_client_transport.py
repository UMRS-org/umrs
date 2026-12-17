"""The HTTPS transport shared by the umrs command, the Python client and MCP."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from umrs.agent_mcp import http as mcp_http
from umrs.agent_mcp.config import MCPConfig
from umrs.client import transport
from umrs.client.transport import GatewayTransport, TransportConfig

_GATEWAY = "https://gateway.example/site"


class _Response:
    status = 200
    headers: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return b'{"ok": true}'


def _sent_request(client):
    sent = []

    def opened(request, timeout):
        sent.append((request, timeout))
        return _Response()

    client._opener.open = opened
    assert client.request("GET", "/umrs/jobs").ok is True
    return sent[0]


def test_http_transport_sends_no_actor_header_by_default():
    request, timeout = _sent_request(
        GatewayTransport(TransportConfig(_GATEWAY, "secret", timeout=7))
    )

    assert request.full_url == f"{_GATEWAY}/gw/jobs"
    assert request.get_header("Authorization") == "Bearer secret"
    assert request.get_header("X-r4-actor") is None
    assert timeout == 7


def test_http_transport_actor_is_explicit():
    request, _ = _sent_request(GatewayTransport(TransportConfig(_GATEWAY), actor="agent"))

    assert request.get_header("X-r4-actor") == "agent"
    assert request.get_header("Authorization") is None


def test_mcp_http_transport_is_the_shared_one_and_keeps_the_agent_actor():
    client = mcp_http.GatewayTransport(MCPConfig(_GATEWAY, "secret"))
    request, _ = _sent_request(client)

    assert isinstance(client, GatewayTransport)
    assert mcp_http.HTTPResult is transport.HTTPResult
    assert mcp_http.gateway_path is transport.gateway_path
    assert request.get_header("X-r4-actor") == "agent"


@pytest.mark.parametrize(
    "url",
    [
        "http://gateway.example",
        "gateway.example",
        "https://user:word@gateway.example",
        "https://gateway.example/?token=x",
    ],
)
def test_transport_config_refuses_an_address_that_exposes_the_token(url):
    with pytest.raises(ValueError, match="UMRS gateway URL"):
        TransportConfig(url, "secret")


@pytest.mark.parametrize("values", [{"api_prefix": "/other"}, {"timeout": 0}])
def test_transport_config_refuses_bad_settings(values):
    with pytest.raises(ValueError):
        TransportConfig(_GATEWAY, **values)


def test_transport_config_does_not_print_the_token():
    assert "secret" not in repr(TransportConfig(_GATEWAY, "secret"))


def test_http_transport_import_loads_no_server_mcp_or_storage_code():
    code = "import json, sys; import umrs.client.transport; print(json.dumps(sorted(sys.modules)))"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    loaded = json.loads(result.stdout)

    forbidden = {"r4", "mcp", "zmq", "boto3", "botocore", "fastapi", "torch", "jsonschema"}
    assert forbidden.isdisjoint(name.split(".")[0] for name in loaded)
    assert {name for name in loaded if name.split(".")[0] == "umrs"} == {
        "umrs",
        "umrs.client",
        "umrs.client.cli",
        "umrs.client.client",
        "umrs.client.transport",
    }
