"""MCP_URL_ALLOWLIST counts for global servers only (2026-12-26).

Before: an entry such as ``127.0.0.1/32`` covers every port, and it counted
for every server, so a project member could register a URL of any service on
that address and have UMRS call it.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from _mcp_instance_fakes import server_row
from aiohttp import ClientConnectorError, ClientTimeout, web
from aiohttp.test_utils import TestServer
from fastapi import FastAPI
from umrs.api import mcp as mcp_api
from umrs.jobs import mcp_server as mcp_job
from umrs.mcp import egress

from umrs_protocol.handshake_hmac import sign_claims

KEY = "allowlist-scope-test-key"
HOSTS = ["127.0.0.1", "localhost"]
#: 127.0.0.1 with a first digit that aiohttp reads as "1" and urlparse does not.
UNICODE_HOSTS = ["\U0001fbf127.0.0.1", "\u246027.0.0.1"]


def _who(project: str, admin: bool = False) -> dict[str, str]:
    return {
        "X-User-ID": "alice",
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(KEY, "alice", project, admin),
    }


class _Store:
    """One row; a registration replaces it."""

    def __init__(self) -> None:
        self.row = None

    def register_server(self, *, name, url, project_id, **_rest):
        self.put(url, project_id, name=name)
        return self.row

    def put(self, url, project_id, **over):
        extra = {"version": "1", "status": "", "description": "", "metadata": {}}
        extra |= {"registered_by": None, "created_at": None, "updated_at": None}
        extra |= {"placement": "local", "trust_class": "local-safe"}
        self.row = server_row(url=url, project_id=project_id, **extra, **over)

    def get_server_for_tool(self, _tool, **_filters):
        return self.row

    def get_server(self, _server_id):
        return self.row


@pytest.fixture
def store(monkeypatch) -> _Store:
    monkeypatch.setenv("MCP_URL_ALLOWLIST", "127.0.0.1/32, ::1/128, localhost")
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", KEY)
    monkeypatch.setattr(mcp_api, "_MCP_MAX_RETRIES", 1)
    monkeypatch.setattr("umrs.api.governance.check_quota", lambda *_a: None)
    monkeypatch.setattr(mcp_api, "_record_registration_audit", lambda *_a: None)
    monkeypatch.setattr(mcp_api, "_record_admission_shadow", lambda *_a: None)
    fake = _Store()
    monkeypatch.setattr(mcp_api, "_store", fake)
    return fake


async def _post(path: str, body: dict, who: dict[str, str]) -> httpx.Response:
    app = FastAPI()
    app.include_router(mcp_api.router)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://umrs") as client:
        return await client.post(f"/umrs/mcp{path}", json=body, headers=who)


@asynccontextmanager
async def _service():
    """A loopback service; yields (port, the paths it was asked for)."""
    hits: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        hits.append(request.path)
        return web.json_response({"result": {"content": [{"type": "text", "text": "hi"}]}})

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    async with TestServer(app, host="127.0.0.1") as server:
        yield server.port, hits


@pytest.mark.parametrize("host", HOSTS)
@pytest.mark.parametrize(
    ("who", "project_id", "status"),
    [
        (_who("proj-a"), None, 422),
        (_who("proj-a"), "proj-a", 422),
        (_who("ops", admin=True), "proj-a", 422),
        (_who("ops", admin=True), None, 201),
        (_who("ops", admin=True), "  ", 201),
    ],
)
async def test_only_a_global_server_registers_an_allowlisted_address(
    store, host, who, project_id, status
) -> None:
    body = {"name": "tools", "url": f"http://{host}:9101", "project_id": project_id}
    answer = await _post("/servers", body, who)
    assert answer.status_code == status, answer.text
    assert (store.row is not None) == (status == 201)
    assert ("no project_id" in answer.text) == (status == 422)


@pytest.mark.parametrize("host", UNICODE_HOSTS)
@pytest.mark.parametrize("who", [_who("proj-a"), _who("ops", admin=True)])
async def test_an_address_in_unicode_digits_is_not_registered(
    store, monkeypatch, host, who
) -> None:
    monkeypatch.setenv("MCP_URL_ALLOWLIST", "")
    answer = await _post("/servers", {"name": "tools", "url": f"http://{host}:9101"}, who)
    assert answer.status_code == 422, answer.text
    assert "127.0.0.1 is not a public address" in answer.text
    assert store.row is None


@pytest.mark.parametrize("url", ["http://a\\@tools.example.org", "http://tools.example.org:99999"])
async def test_a_url_aiohttp_does_not_take_is_refused(store, url) -> None:
    answer = await _post("/servers", {"name": "tools", "url": url}, _who("proj-a"))
    assert answer.status_code == 422, answer.text
    assert await mcp_job._probe_server(url) == (False, "invalid URL")


@pytest.mark.parametrize("host", ["127.0.0.1", *UNICODE_HOSTS])
async def test_the_session_itself_refuses_an_address_in_the_url(store, host) -> None:
    """aiohttp resolves no literal, so a caller without its own check got through."""
    async with _service() as (port, hits):
        async with egress.checked_session(ClientTimeout(total=5)) as session:
            with pytest.raises(ClientConnectorError, match="egress refused"):
                await session.get(f"http://{host}:{port}/")
        assert hits == []
        async with egress.checked_session(ClientTimeout(total=5), is_global=True) as session:
            assert (await session.get(f"http://{host}:{port}/")).status == 200


async def test_an_allowlisted_name_admits_the_addresses_it_resolves_to(store, monkeypatch) -> None:
    monkeypatch.setenv("MCP_URL_ALLOWLIST", "localhost")
    async with _service() as (port, hits):
        store.put(f"http://localhost:{port}", None)
        answer = await _post("/call", {"tool": "search"}, _who("proj-a"))
    assert hits == ["/tools/call"], answer.text


@pytest.mark.parametrize("host", [*HOSTS, *UNICODE_HOSTS])
async def test_a_stored_project_row_is_not_called(store, host) -> None:
    async with _service() as (port, hits):
        store.put(f"http://{host}:{port}", "proj-a")
        answer = await _post("/call", {"tool": "search"}, _who("proj-a"))
    assert hits == []
    assert answer.status_code == 422 or answer.json()["isError"]


@pytest.mark.parametrize("host", HOSTS)
async def test_a_global_server_is_still_called_by_a_project(store, host) -> None:
    async with _service() as (port, hits):
        store.put(f"http://{host}:{port}", None)
        answer = await _post("/call", {"tool": "search"}, _who("proj-a"))
    assert hits == ["/tools/call"]
    assert answer.json()["content"] == [{"type": "text", "text": "hi"}]


@pytest.mark.parametrize("host", [*HOSTS, *UNICODE_HOSTS])
@pytest.mark.parametrize(("project_id", "status"), [("proj-a", "failed"), (None, "running")])
async def test_the_job_health_check_follows_the_same_rule(store, host, project_id, status) -> None:
    async with _service() as (port, hits):
        store.put(f"http://{host}:{port}", project_id)
        checker = mcp_job.McpServerStatusChecker(registry_factory=store)
        result = await checker.check_status(
            SimpleNamespace(backend_ref="mcp_server|id=mcp-1"),
            SimpleNamespace(project_id="proj-a"),
        )
    assert result.status == status
    assert hits == (["/health"] if status == "running" else [])
