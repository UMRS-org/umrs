"""SH-M2, second half: a tool call to a server placed on ``frontend``.

It goes to the address recorded for the live attempt of an instance of the
caller's project, and nowhere else: never to the registry row's ``url``
(project members write that row). The instance and the "wrong place" are real
HTTP servers on loopback, so what is asserted is which one was connected to.
Podman is a fake that only answers ``inspect``.
"""

from __future__ import annotations

import asyncio
import logging
import socket
from contextlib import asynccontextmanager

import httpx
import pytest
from _mcp_instance_fakes import (
    SECRET,
    FakeJobStore,
    FakeRegistry,
    InspectOnlyPodman,
    code,
    headers,
    server_row,
)
from aiohttp import web
from fastapi import FastAPI
from umrs.api import jobs as jobs_api
from umrs.api import mcp as mcp_api
from umrs.hosts.mcp_launch import InlineMcpRuntime
from umrs.jobs.models import AttemptStatus, JobStatus
from umrs.mcp import instances

ALICE = headers("alice", "proj-a")
BOB = headers("bob", "proj-b")
CALL = {"tool": "search", "arguments": {"q": "x"}}


@asynccontextmanager
async def _listener(status: int = 200, location: str = ""):
    """An HTTP server on loopback; yields (port, the paths it was asked for)."""
    hits: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        hits.append(request.path)
        if location and request.path == "/tools/call":
            raise web.HTTPFound(location=location)
        body = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "hi"}]}}
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    await web.SockSite(runner, sock).start()
    try:
        yield sock.getsockname()[1], hits
    finally:
        await runner.cleanup()


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Front:
    """The API over a fake job store, registry and podman."""

    def __init__(self, monkeypatch, tmp_path, row) -> None:
        self.store = FakeJobStore()
        self.podman = InspectOnlyPodman()
        self.row = row
        self.row_url_calls: list[str] = []
        runtime = InlineMcpRuntime(self.podman, tmp_path / "run")
        monkeypatch.setattr(jobs_api, "_job_store", self.store)
        monkeypatch.setattr(mcp_api, "_store", FakeRegistry(row))
        monkeypatch.setattr(instances, "instance_runtime", lambda: runtime)
        monkeypatch.setattr(mcp_api, "_post_tool_call_once", self._row_url_called)
        app = FastAPI()
        app.include_router(mcp_api.router)
        self._app = app

    async def _row_url_called(self, _timeout, url, *_rest, **_options):
        """Stands for the egress-checked path every registered URL takes."""
        self.row_url_calls.append(url)
        return ("ok", {"content": [{"type": "text", "text": "from the row URL"}]})

    def start(self, port: int, project: str = "proj-a", **over):
        """A running instance of the project, as store and podman both see it."""
        job = self.store.add(project, port=port, server_id=self.row.server_id, **over)
        self.podman.runs(job, port)
        return job

    async def call(self, who=ALICE, body=CALL):
        transport = httpx.ASGITransport(app=self._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://umrs") as client:
            return await client.post("/umrs/mcp/call", json=body, headers=who)


@pytest.fixture(autouse=True)
def _strict(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setattr(mcp_api, "_MCP_MAX_RETRIES", 1)


@pytest.fixture
def front(monkeypatch, tmp_path) -> Front:
    return Front(monkeypatch, tmp_path, server_row())


def _refused(front: Front, answer, hits: list[str] = ()) -> None:
    assert code(answer) == (409, "mcp.instance_not_running")
    assert list(hits) == [] and front.row_url_calls == []


# ── the call reaches the instance, and only the instance ───────────────────


@pytest.mark.parametrize(
    "row_url",
    [
        "https://docs.example.org",
        "http://127.0.0.1:{evil}",
        "http://169.254.169.254/latest/meta-data",
        "http://localhost:{evil}",
    ],
)
async def test_the_call_goes_to_the_recorded_address_not_to_the_row_url(
    monkeypatch, tmp_path, row_url
) -> None:
    """A member rewrites the row's URL (loopback, metadata): it is not read."""
    async with _listener() as (port, hits), _listener() as (evil, evil_hits):
        front = Front(monkeypatch, tmp_path, server_row(url=row_url.format(evil=evil)))
        front.start(port)
        answer = await front.call()
    assert answer.status_code == 200
    assert answer.json() == {
        "content": [{"type": "text", "text": "hi"}],
        "isError": False,
        "server": "docs",
    }
    assert hits == ["/tools/call"]
    assert evil_hits == [] and front.row_url_calls == []


async def test_without_an_instance_the_call_is_refused_and_names_the_start(front) -> None:
    answer = await front.call()
    _refused(front, answer)
    message = answer.json()["detail"]
    assert "r4 mcp hatch start docs --placement frontend" in message
    assert "never called" in message


async def test_a_server_placed_elsewhere_is_still_called_at_its_url(monkeypatch, tmp_path) -> None:
    front = Front(monkeypatch, tmp_path, server_row(placement="local"))
    answer = await front.call()
    assert answer.json()["content"] == [{"type": "text", "text": "from the row URL"}]
    assert front.row_url_calls == ["https://docs.example.org/tools/call"]
    assert front.podman.calls == []


# ── whose instance ─────────────────────────────────────────────────────────


async def test_another_projects_instance_of_the_same_server_is_not_reachable(front) -> None:
    async with _listener() as (port, hits):
        front.start(port, project="proj-a")
        _refused(front, await front.call(BOB), hits)
        assert (await front.call(ALICE)).status_code == 200


async def test_each_project_reaches_its_own_instance(front) -> None:
    async with _listener() as (port_a, hits_a), _listener() as (port_b, hits_b):
        front.start(port_a, project="proj-a")
        front.start(port_b, project="proj-b")
        assert (await front.call(BOB)).status_code == 200
    assert (hits_a, hits_b) == ([], ["/tools/call"])


async def test_an_instance_of_another_server_or_site_does_not_answer(front) -> None:
    async with _listener() as (port, hits):
        other = front.store.add("proj-a", port=port, server_id="mcp-other")
        front.podman.runs(other, port)
        front.start(port, venue="site-b")
        _refused(front, await front.call(), hits)


# ── which attempt ──────────────────────────────────────────────────────────


async def test_an_older_attempts_port_is_never_called(front) -> None:
    """Attempt 1 ended; its port now belongs to another project's container.
    Attempt 2 is live elsewhere: only that address is called."""
    async with _listener() as (old_port, old_hits), _listener() as (port, hits):
        job = front.store.add("proj-a", port=old_port, attempt_status=AttemptStatus.FAILED)
        front.store.attempt(job, port, "mcp-1", AttemptStatus.RUNNING, 2)
        front.podman.runs(job, port)
        front.start(old_port, project="proj-b")  # the port's new owner
        assert (await front.call()).status_code == 200
    assert (old_hits, hits) == ([], ["/tools/call"])


async def test_a_port_whose_container_is_another_attempts_is_refused(front) -> None:
    """The store still calls the attempt live, but podman's container of that
    job carries another attempt's label (or is gone, and the port is someone
    else's): the recorded address is not called."""
    async with _listener() as (port, hits):
        job = front.start(port)
        front.podman.runs(job, port, attempt_id="att-of-a-later-start")
        _refused(front, await front.call(), hits)
        front.podman.containers.clear()
        _refused(front, await front.call(), hits)


async def test_an_address_podman_no_longer_publishes_is_refused(front) -> None:
    async with _listener() as (port, hits):
        job = front.start(port)
        front.podman.runs(job, port + 1)
        _refused(front, await front.call(), hits)


@pytest.mark.parametrize(
    ("job_status", "attempt_status"),
    [
        (JobStatus.CANCELLED, AttemptStatus.RUNNING),
        (JobStatus.RUNNING, AttemptStatus.FAILED),
        (JobStatus.RUNNING, AttemptStatus.CREATED),
        (JobStatus.QUEUED, AttemptStatus.RUNNING),
    ],
)
async def test_an_attempt_that_is_not_live_is_refused(front, job_status, attempt_status) -> None:
    async with _listener() as (port, hits):
        front.start(port, job_status=job_status, attempt_status=attempt_status)
        _refused(front, await front.call(), hits)


@pytest.mark.asyncio
async def test_a_job_store_read_failure_is_unavailable_not_an_ended_attempt(
    front, monkeypatch
) -> None:
    front.row.auth_type = "api_key"
    front.row.auth_config = {"token": "test-credential"}
    async with _listener() as (port, hits):
        front.start(port)

        def fail_read(_job_id):
            raise RuntimeError("job store read failed")

        monkeypatch.setattr(front.store, "get_job", fail_read)
        answer = await front.call()

    assert code(answer) == (503, "mcp.unavailable")
    assert hits == [] and front.row_url_calls == []
    assert front.podman.calls == []


async def test_the_attempt_is_compared_again_before_every_connection(front, monkeypatch) -> None:
    """The instance answers 500 once; before the retry the job is cancelled
    and requeued on another attempt: the old address gets no second call."""
    monkeypatch.setattr(mcp_api, "_MCP_MAX_RETRIES", 3)
    real_sleep = asyncio.sleep

    async with _listener(status=500) as (port, hits):
        job = front.start(port)

        async def restart(_seconds):
            front.store.attempt(job, port + 1, "mcp-1", AttemptStatus.RUNNING, 2)
            await real_sleep(0)

        monkeypatch.setattr(mcp_api.asyncio, "sleep", restart)
        answer = await front.call()
        monkeypatch.setattr(mcp_api.asyncio, "sleep", real_sleep)
    assert code(answer) == (409, "mcp.instance_not_running")
    assert hits == ["/tools/call"]


# ── what the recorded address may be ───────────────────────────────────────


@pytest.mark.parametrize(
    "recorded",
    [
        "169.254.169.254:80",
        "localhost:{port}",
        "10.0.0.5:{port}",
        "127.0.0.1:{port}@docs.example.org",
        "127.0.0.1:{port}/../x",
        "127.0.0.2:{port}",
        "[::1]:{port}",
        "127.0.0.1:0",
        "",
    ],
)
async def test_only_a_loopback_literal_with_a_port_counts_as_recorded(front, recorded) -> None:
    async with _listener() as (port, hits):
        ref = f"mcp_server|id=mcp-1|instance={recorded.format(port=port)}"
        job = front.store.add("proj-a", ref=ref)
        front.podman.runs(job, port)
        _refused(front, await front.call(), hits)


@pytest.mark.parametrize("ref", ["mcp_server|degraded=no_registry", "other|id=mcp-1|instance={a}"])
async def test_a_reference_that_is_not_an_instances_is_refused(front, ref) -> None:
    async with _listener() as (port, hits):
        job = front.store.add("proj-a", ref=ref.format(a=f"127.0.0.1:{port}"))
        front.podman.runs(job, port)
        _refused(front, await front.call(), hits)


async def test_a_redirect_from_the_instance_is_not_followed(front) -> None:
    async with _listener() as (evil, evil_hits):
        away = f"http://127.0.0.1:{evil}/secret"
        async with _listener(location=away) as (port, hits):
            front.start(port)
            answer = await front.call()
    assert answer.json()["isError"] is True
    assert hits == ["/tools/call"] and evil_hits == []


# ── what stays as it was ───────────────────────────────────────────────────


async def test_a_trusted_host_only_server_keeps_refusing(monkeypatch, tmp_path) -> None:
    async with _listener() as (port, hits):
        front = Front(monkeypatch, tmp_path, server_row(trust_class="trusted-host-only"))
        front.start(port)
        answer = await front.call()
    assert code(answer) == (403, "mcp.trust_class_denied")
    assert hits == [] and front.podman.calls == []


async def test_a_caller_without_a_verified_identity_is_refused(front) -> None:
    async with _listener() as (port, hits):
        front.start(port)
        assert (await front.call(who={})).status_code == 401
        forged = {**ALICE, "X-Verified-Project-ID": "proj-b"}
        assert (await front.call(who=forged)).status_code == 401
    assert hits == []


# ── the address stays inside ───────────────────────────────────────────────


def _nowhere(port: int, *texts: str) -> None:
    for text in texts:
        assert str(port) not in text and "127.0.0.1" not in text


async def test_the_address_is_in_no_answer_and_no_log(front, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    async with _listener() as (port, _hits):
        job = front.start(port)
        reached = await front.call()
        front.podman.runs(job, port + 1)
        moved = await front.call()
    dead = _closed_port()
    gone = front.start(dead, project="proj-b")
    unreachable = await front.call(BOB)
    assert unreachable.json()["isError"] is True  # the connection was refused
    assert "<address>" in unreachable.text
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("umrs"))
    assert "MCP proxy error" in logged
    for found in (port, dead):
        _nowhere(found, reached.text, moved.text, unreachable.text, logged)
    assert repr(instances.live_instance(front.store, "proj-b", "mcp-1")).count(str(dead)) == 0
    assert gone.job_id  # the instance of proj-b is still the store's to end
