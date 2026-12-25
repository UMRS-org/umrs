"""MCP_URL_ALLOWLIST counts only for servers an administrator registered (2026-12-26).

Before: an entry such as ``127.0.0.1/32`` covers every port, and it counted
for every server, so a project member could register a URL of any service on
that address and have UMRS call it. UMRS keeps who registered a row in
``registered_by``, written from the verified identity at every registration.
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

    def register_server(self, *, name, url, project_id, registered_by=None, **_rest):
        self.put(url, project_id, name=name, registered_by=registered_by)
        return self.row

    def put(self, url, project_id, **over):
        extra = {"version": "1", "status": "", "description": "", "metadata": {}}
        extra |= {"registered_by": None, "created_at": None, "updated_at": None}
        extra |= {"placement": "local", "trust_class": "local-safe"}
        self.row = server_row(url=url, project_id=project_id, **(extra | over))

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
        (_who("ops", admin=True), "proj-a", 201),
        (_who("ops", admin=True), None, 201),
        (_who("ops", admin=True), "  ", 201),
    ],
)
async def test_only_an_administrator_registers_an_allowlisted_address(
    store, host, who, project_id, status
) -> None:
    body = {"name": "tools", "url": f"http://{host}:9101", "project_id": project_id}
    answer = await _post("/servers", body, who)
    assert answer.status_code == status, answer.text
    assert (store.row is not None) == (status == 201)
    assert ("Ask an administrator" in answer.text) == (status == 422)


def _hatch_body(port: int = 9101) -> dict:
    """What `r4 mcp hatch connect notes` sends: no project_id."""
    body = {"name": "hatch-notes", "url": f"http://127.0.0.1:{port}", "tools": []}
    body |= {"auth_type": "none", "auth_config": {}, "description": "Hatch! package: notes"}
    return body | {"metadata": {"source": "hatch", "package": "notes"}}


async def test_hatch_connect_tells_a_member_what_works(store) -> None:
    answer = await _post("/servers", _hatch_body(), _who("proj-a"))
    assert answer.status_code == 422
    message = answer.json()["detail"]
    assert "Hatch" in message and "ask the operator" in message
    assert "placement: frontend, with a URL that is not private" in message
    assert len(message) <= 400  # r4 prints no more of it


@pytest.mark.parametrize(
    ("url", "status"), [("http://127.0.0.1:9101", 422), ("http://instance.invalid", 201)]
)
async def test_a_front_end_server_needs_a_url_that_is_not_private(store, url, status) -> None:
    """The refusal and the document say so; UMRS never calls this URL."""
    body = _hatch_body() | {"url": url, "placement": "frontend"}
    assert (await _post("/servers", body, _who("proj-a"))).status_code == status


@pytest.mark.parametrize("host", HOSTS)
async def test_a_refused_call_says_how_to_get_past_the_projects_row(store, host) -> None:
    """It hides the global server that an administrator's `hatch connect` made."""
    server_id = "mcp-0123456789ab"
    store.put(f"http://{host}:9101", "proj-a", server_id=server_id)
    answer = await _post("/call", {"tool": "search"}, _who("proj-a"))
    body = answer.json()
    message = body["detail"] if "detail" in body else body["content"][0]["text"]
    assert "goes before a global one" in message
    assert f"r4 mcp unregister {server_id}" in message
    assert "127.0.0.1 is not a public address" in message or "::1 is not" in message
    assert message.index(server_id) < 400  # r4 prints no more of a refusal


async def test_a_refused_call_of_a_global_server_names_no_project_row(store, monkeypatch) -> None:
    monkeypatch.setenv("MCP_URL_ALLOWLIST", "")
    store.put("http://127.0.0.1:9101", None)
    answer = await _post("/call", {"tool": "search"}, _who("proj-a"))
    assert answer.status_code == 422
    assert "unregister" not in answer.text and "MCP_URL_ALLOWLIST" in answer.text


async def test_hatch_connect_of_an_administrator_is_registered_and_called(store) -> None:
    async with _service() as (port, hits):
        answer = await _post("/servers", _hatch_body(port), _who("ops", admin=True))
        assert (answer.status_code, answer.json()["project_id"]) == (201, None)
        await _post("/call", {"tool": "search"}, _who("proj-a"))
    assert hits == ["/tools/call"]


async def test_a_project_server_of_an_administrator_works_until_a_member_updates_it(store) -> None:
    async with _service() as (port, hits):
        body = {"name": "tools", "url": f"http://127.0.0.1:{port}", "project_id": "proj-a"}
        await _post("/servers", body, _who("ops", admin=True))
        assert store.row.registered_by == "administrator"
        await _post("/call", {"tool": "search"}, _who("proj-a"))
        assert hits == ["/tools/call"]

        assert (await _post("/servers", body, _who("proj-a"))).status_code == 422
        assert store.row.registered_by == "administrator"  # refused: nothing written
        body["url"] = "http://8.8.8.8:9101"
        assert (await _post("/servers", body, _who("proj-a"))).status_code == 201
    assert store.row.registered_by is None


async def test_a_request_cannot_say_who_registered_the_server(store) -> None:
    claim = {"registered_by": "administrator"}
    body = {"name": "tools", "url": "http://8.8.8.8:9101", "metadata": claim, **claim}
    assert (await _post("/servers", body, _who("proj-a"))).status_code == 201
    assert store.row.registered_by is None
    body["url"] = "http://127.0.0.1:9101"
    assert (await _post("/servers", body, _who("proj-a"))).status_code == 422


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
        async with egress.checked_session(ClientTimeout(total=5), use_allowlist=True) as session:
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
@pytest.mark.parametrize(
    ("project_id", "by", "status"),
    [
        ("proj-a", None, "failed"),
        ("proj-a", "alice", "failed"),
        ("proj-a", "administrator", "running"),
        (None, None, "running"),
    ],
)
async def test_the_job_health_check_follows_the_same_rule(
    store, host, project_id, by, status
) -> None:
    async with _service() as (port, hits):
        store.put(f"http://{host}:{port}", project_id, registered_by=by)
        checker = mcp_job.McpServerStatusChecker(registry_factory=store)
        result = await checker.check_status(
            SimpleNamespace(backend_ref="mcp_server|id=mcp-1"),
            SimpleNamespace(project_id="proj-a"),
        )
    assert result.status == status
    assert hits == (["/health"] if status == "running" else [])
