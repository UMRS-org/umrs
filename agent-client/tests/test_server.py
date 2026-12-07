"""MCP results are bounded and failed validation sends no HTTP request."""

import json

import httpx
import pytest

from umrs_mcp.config import MCPConfig
from umrs_mcp.server import UMRSApplication


def _config(budget=32_000, max_risk="safe"):
    return MCPConfig(
        gateway_url="https://edge.example.test",
        gateway_token="token-for-test",
        output_char_budget=budget,
        max_risk=max_risk,
    )


@pytest.mark.asyncio
async def test_invalid_arguments_do_not_reach_the_gateway():
    calls = []
    transport = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200))
    app = UMRSApplication(_config(), transport)
    result = await app.invoke(app.operations["workflow_describe"], {})
    assert result.is_error is True
    assert result.structured_content["error"] == "invalid_arguments"
    assert calls == []


@pytest.mark.asyncio
async def test_success_returns_json_content_and_structured_data():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"workflows": []}))
    app = UMRSApplication(_config(), transport)
    result = await app.invoke(app.operations["workflow_list"], {})
    assert result.is_error is False
    assert result.structured_content["result"] == {"workflows": []}
    assert result.content[0].type == "text"


@pytest.mark.asyncio
async def test_large_results_become_an_explicit_bounded_error():
    response = httpx.Response(
        403,
        json={"data": "x" * 2000},
        headers={"x-platform-error-code": "workflows.plan_required", "x-request-id": "r-large"},
    )
    app = UMRSApplication(_config(budget=1000), httpx.MockTransport(lambda request: response))
    result = await app.invoke(app.operations["workflow_list"], {})
    assert result.is_error is True
    assert result.structured_content["error"] == "response_too_large"
    assert result.structured_content["platform_error_code"] == "workflows.plan_required"
    assert result.structured_content["request_id"] == "r-large"
    assert len(result.content[0].text) <= 1000


@pytest.mark.asyncio
async def test_large_mutation_response_preserves_reconciliation_handles():
    payload = {"execution_id": "exec-1", "durable_job_id": "job-1", "data": "x" * 2000}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    app = UMRSApplication(_config(budget=1000, max_risk="elevated"), transport)
    result = await app.invoke(
        app.operations["workflow_run"], {"workflow_name": "relax", "parameters": {}}
    )
    assert result.structured_content["reconciliation"] == {
        "execution_id": "exec-1",
        "durable_job_id": "job-1",
    }
    assert result.structured_content["gateway_ok"] is True


@pytest.mark.asyncio
async def test_nested_schema_violation_sends_no_http_request():
    calls = []
    transport = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200))
    app = UMRSApplication(_config(max_risk="elevated"), transport)
    result = await app.invoke(
        app.operations["workflow_run"], {"workflow_name": "relax", "parameters": []}
    )
    assert result.structured_content["error"] == "invalid_arguments"
    assert calls == []


@pytest.mark.asyncio
async def test_redirect_is_an_mcp_error():
    app = UMRSApplication(
        _config(), httpx.MockTransport(lambda request: httpx.Response(302, json={"url": "other"}))
    )
    result = await app.invoke(app.operations["workflow_list"], {})
    assert result.is_error is True
    assert result.structured_content["http_status"] == 302


@pytest.mark.asyncio
async def test_bounded_fallback_itself_never_exceeds_the_budget():
    payload = {
        "execution_id": "e" * 256,
        "durable_job_id": "d" * 256,
        "job_id": "j" * 256,
        "plan_id": "p" * 256,
        "data": "x" * 4000,
    }
    response = httpx.Response(
        200,
        json=payload,
        headers={"x-platform-error-code": "c" * 2000, "x-request-id": "r" * 2000},
    )
    app = UMRSApplication(
        _config(budget=1000, max_risk="elevated"), httpx.MockTransport(lambda _: response)
    )
    result = await app.invoke(
        app.operations["workflow_run"], {"workflow_name": "relax", "parameters": {}}
    )
    assert len(result.content[0].text) <= 1000
    assert len(json.dumps(result.structured_content, indent=2)) <= 1000
    assert result.structured_content["reconciliation"] == {}
