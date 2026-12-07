"""Gateway requests preserve errors and never retry transport failures."""

import httpx
import pytest

from umrs_mcp.config import MCPConfig
from umrs_mcp.gateway import GatewayClient


def _config():
    return MCPConfig(gateway_url="https://edge.example.test", gateway_token="token-for-test")


@pytest.mark.asyncio
async def test_request_sends_bearer_and_preserves_typed_error():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            403,
            json={"detail": "plan required"},
            headers={"x-platform-error-code": "workflows.plan_required", "x-request-id": "r-1"},
        )

    client = GatewayClient(_config(), httpx.MockTransport(handler))
    result = await client.request("POST", "/gw/workflows/w/trigger", json_body={})
    assert result.status == 403
    assert result.platform_error_code == "workflows.plan_required"
    assert result.request_id == "r-1"
    assert seen[0].headers["authorization"] == "Bearer token-for-test"
    assert result.payload()["error"] == {"detail": "plan required"}


@pytest.mark.asyncio
async def test_transport_failure_makes_one_attempt():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectError("offline", request=request)

    client = GatewayClient(_config(), httpx.MockTransport(handler))
    result = await client.request("POST", "/gw/workflows/w/trigger", json_body={})
    assert result.status == 0
    assert result.body["kind"] == "transport_error"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_redirect_is_not_a_successful_api_response():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(307, json={"detail": "redirect"})
    )
    result = await GatewayClient(_config(), transport).request("GET", "/gw/workflows")
    assert result.ok is False
    assert result.payload()["ok"] is False
    assert result.payload()["error"] == {"detail": "redirect"}
