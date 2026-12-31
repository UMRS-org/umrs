"""MCP proxy egress (2026-12-23): a registered server may only be a public address.

Before: only IP literals were checked, once, at registration. ``localhost``,
any name resolving to 10.x, ``0.0.0.0``, CGNAT and IPv4-mapped IPv6 passed,
and redirects were followed.
"""

from __future__ import annotations

import asyncio
import json
import socket

import aiohttp
import pytest
from aiohttp import web
from fastapi import HTTPException
from umrs.api import mcp as mcp_api
from umrs.jobs import mcp_server as mcp_job
from umrs.mcp import egress


@pytest.fixture(autouse=True)
def _no_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_URL_ALLOWLIST", raising=False)


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.129.0.41",
        "172.16.5.4",
        "192.168.1.1",
        "169.254.169.254",
        "0.0.0.0",  # noqa: S104 - a refused destination, not a bind
        "100.64.0.1",
        "::1",
        "::ffff:10.0.0.1",
        "fe80::1",
        "224.0.0.1",
    ],
)
def test_non_public_addresses_are_refused(address: str) -> None:
    assert egress.address_refusal(address)
    with pytest.raises(HTTPException) as exc:
        mcp_api._validate_mcp_url(
            f"http://[{address}]/" if ":" in address else f"http://{address}/"
        )
    assert exc.value.status_code == 422


def test_public_addresses_pass() -> None:
    assert egress.address_refusal("8.8.8.8") is None
    assert egress.address_refusal("2001:4860:4860::8888") is None
    mcp_api._validate_mcp_url("https://8.8.8.8/mcp")


def test_the_allowlist_admits_a_named_network_and_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_URL_ALLOWLIST", "127.0.0.1/32, tools.internal")
    assert egress.address_refusal("127.0.0.1", use_allowlist=True) is None
    assert egress.address_refusal("127.0.0.2", use_allowlist=True)
    assert egress.host_allowlisted("Tools.Internal")
    mcp_api._validate_mcp_url("http://127.0.0.1:9000/", True)


async def test_registration_refuses_a_name_that_resolves_inside() -> None:
    with pytest.raises(HTTPException) as exc:
        await mcp_api._refuse_blocked_resolution("http://localhost:9090/api/v1/query")
    assert exc.value.status_code == 422
    assert "localhost" in str(exc.value.detail)


async def test_registration_lets_an_unknown_name_through_to_the_call() -> None:
    assert await egress.resolve_refusal("no-such-host.invalid") is None


async def _serve(handler) -> tuple[web.AppRunner, int]:  # noqa: ANN001
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    await web.SockSite(runner, sock).start()
    return runner, port


async def test_a_call_never_connects_to_a_name_that_resolves_inside() -> None:
    """The check is at connect time: a stored row (or a name whose DNS answer
    changed after registration) cannot reach loopback."""
    hits: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        hits.append(request.path)
        return web.json_response({"result": "internal"})

    runner, port = await _serve(handler)
    try:
        timeout = aiohttp.ClientTimeout(total=5)
        with pytest.raises(aiohttp.ClientConnectorError):
            async with egress.checked_session(timeout) as session:
                await session.get(f"http://localhost:{port}/secret")
        assert await mcp_api._discover_server_tools(f"http://localhost:{port}") == []
        ok, detail = await mcp_job._probe_server(f"http://localhost:{port}")
        assert (ok, detail) == (False, "blocked address")
    finally:
        await runner.cleanup()
    assert hits == []


async def test_a_redirect_is_not_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A public server answering 303 to an internal address moved the call there."""
    hits: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        hits.append(request.path)
        if request.path == "/tools":
            raise web.HTTPSeeOther(location="/internal")
        return web.json_response({"tools": [{"name": "leak"}]})

    runner, port = await _serve(handler)
    monkeypatch.setenv("MCP_URL_ALLOWLIST", "127.0.0.1/32")
    try:
        assert await mcp_api._discover_server_tools(f"http://127.0.0.1:{port}", True) == []
        await asyncio.sleep(0)
    finally:
        await runner.cleanup()
    assert hits == ["/tools"]


@pytest.mark.asyncio
async def test_discovery_rejects_oversized_tool_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized listings are discarded before decoding; small listings still work."""
    monkeypatch.setattr(mcp_api, "_MCP_DISCOVERY_MAX_BYTES", 256, raising=False)
    decoded: list[str] = []
    original_loads = json.loads

    def record_loads(body: str) -> object:
        decoded.append(body)
        return original_loads(body)

    monkeypatch.setattr(json, "loads", record_loads)

    async def handler(request: web.Request) -> web.Response:
        if request.path == "/large/tools":
            return web.json_response({"tools": [{"name": "large", "description": "x" * 512}]})
        return web.Response(
            text=json.dumps(
                {
                    "tools": [
                        {
                            "name": "small",
                            "description": "Small tool",
                            "inputSchema": {"type": "object"},
                        }
                    ]
                }
            ),
            content_type="application/problem+json",
        )

    runner, port = await _serve(handler)
    monkeypatch.setenv("MCP_URL_ALLOWLIST", "127.0.0.1/32")
    try:
        assert await mcp_api._discover_server_tools(f"http://127.0.0.1:{port}/large", True) == []
        assert decoded == []
        assert await mcp_api._discover_server_tools(f"http://127.0.0.1:{port}", True) == [
            {
                "name": "small",
                "description": "Small tool",
                "inputSchema": {"type": "object"},
                "parameters": {"type": "object"},
            }
        ]
        assert len(decoded) == 1
    finally:
        await runner.cleanup()
