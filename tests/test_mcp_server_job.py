"""D-22 first-lane pins: the MCP_SERVER durable kind (instance accounting)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import umrs.jobs.mcp_server as mcp_server
from umrs.hosts.mcp_launch import McpInstanceConfig
from umrs.hosts.work import mcp_document
from umrs.jobs.mcp_server import (
    McpServerBackend,
    McpServerStatusChecker,
    validate_mcp_server_spec,
)
from umrs.jobs.models import DEFAULT_BACKOFFS, JobType


class _Server:
    def __init__(
        self,
        server_id="mcp-1",
        name="srv",
        url="http://127.0.0.1:9101",
        placement="local",
        project_id=None,
    ):
        self.server_id = server_id
        self.name = name
        self.url = url
        self.placement = placement
        self.project_id = project_id


class _Registry:
    def __init__(self, servers=(_Server(),)):
        self._servers = {s.server_id: s for s in servers}
        self._by_name = {s.name: s for s in servers}

    def get_server(self, server_id):
        return self._servers[server_id]

    def get_server_by_name(self, name, *, project_id=None):
        self.last_hint = project_id
        return self._by_name[name]


def _job(spec):
    return SimpleNamespace(job_id="j-1", attempt_id=None, user_id="u", project_id="p", spec=spec)


def _attempt():
    return SimpleNamespace(attempt_id="a-1", metrics={}, backend_ref="")


def _run(coro):
    return asyncio.run(coro)


def test_spec_validation():
    spec = validate_mcp_server_spec({"server_id": "mcp-9", "project_id": " p "})
    assert spec == {"server_id": "mcp-9", "server_name": "", "project_id": "p"}
    assert validate_mcp_server_spec({"server_name": "x", "project_id": "p"})["server_name"] == "x"
    with pytest.raises(ValueError, match="requires"):
        validate_mcp_server_spec({"project_id": "p"})
    with pytest.raises(ValueError, match="not both"):
        validate_mcp_server_spec({"server_id": "a", "server_name": "b", "project_id": "p"})
    with pytest.raises(ValueError, match="mcp_server.project_required"):
        validate_mcp_server_spec({"server_id": "mcp-9"})


def test_backend_resolves_registry_row():
    backend = McpServerBackend(registry=_Registry())
    attempt = _attempt()
    ref = _run(backend.submit_job(_job({"server_id": "mcp-1", "project_id": "p"}), attempt))
    assert ref == "mcp_server|id=mcp-1"
    assert attempt.metrics["mcp_server_id"] == "mcp-1"


def test_backend_names_absent_server():
    backend = McpServerBackend(registry=_Registry())
    ref = _run(backend.submit_job(_job({"server_id": "mcp-ghost", "project_id": "p"}), _attempt()))
    assert "error=server_not_in_registry" in ref


def test_backend_degrades_without_registry():
    backend = McpServerBackend(registry=None)
    ref = _run(backend.submit_job(_job({"server_id": "mcp-1", "project_id": "p"}), _attempt()))
    assert "degraded=no_registry" in ref


def test_checker_running_on_healthy_probe(monkeypatch):
    from umrs.jobs import mcp_server as mod

    async def healthy(url, _global):
        return True, "http 200"

    monkeypatch.setattr(mod, "_probe_server", healthy)
    checker = McpServerStatusChecker(registry_factory=_Registry())
    attempt = _attempt()
    attempt.backend_ref = "mcp_server|id=mcp-1"
    result = _run(checker.check_status(attempt, _job({})))
    assert result.status == "running"
    assert result.metrics["mcp_server_id"] == "mcp-1"


def test_checker_failed_on_unhealthy_probe(monkeypatch):
    from umrs.jobs import mcp_server as mod

    async def dead(url, _global):
        return False, "ConnectError"

    monkeypatch.setattr(mod, "_probe_server", dead)
    checker = McpServerStatusChecker(registry_factory=_Registry())
    attempt = _attempt()
    attempt.backend_ref = "mcp_server|id=mcp-1"
    result = _run(checker.check_status(attempt, _job({})))
    assert result.status == "failed"
    assert "ConnectError" in result.exit_reason


def test_checker_refuses_degraded_and_absent_refs():
    checker = McpServerStatusChecker(registry_factory=_Registry())
    attempt = _attempt()
    attempt.backend_ref = "mcp_server|degraded=no_registry"
    assert _run(checker.check_status(attempt, _job({}))).status == "failed"
    attempt.backend_ref = "mcp_server|id=mcp-gone"
    result = _run(checker.check_status(attempt, _job({})))
    assert result.status == "failed"
    assert "left the registry" in result.exit_reason


def _trusted_assignment(attempt_id="a-1", state="running"):
    cfg = McpInstanceConfig(
        instance_id="j-1", attempt_id=attempt_id, server_name="srv", image="image"
    )
    return SimpleNamespace(
        state=state,
        live=state != "ended",
        worker=mcp_document(cfg),
        end_reason="host: exited" if state == "ended" else "",
    )


def test_trusted_status_uses_host_assignment_not_url(monkeypatch):
    async def forbidden_probe(url, use_allowlist):
        raise AssertionError("a trusted server's registered URL must not be probed")

    monkeypatch.setattr("umrs.jobs.mcp_server._probe_server", forbidden_probe)
    current = _trusted_assignment()
    calls = []

    def lookup(job_id, project, host_id):
        calls.append((job_id, project, host_id))
        return current

    server = _Server(placement="trusted:host-a", project_id="p")
    checker = McpServerStatusChecker(
        registry_factory=_Registry([server]), assignment_lookup=lookup
    )
    attempt = _attempt()
    attempt.backend_ref = "mcp_server|id=mcp-1"
    job = _job({})

    result = _run(checker.check_status(attempt, job))
    assert result.status == "running"
    assert result.metrics == {"mcp_server_id": "mcp-1"}
    assert calls == [("j-1", "p", "host-a")]

    current = None
    assert _run(checker.check_status(attempt, job)).status == "unknown"

    current = _trusted_assignment(attempt_id="a-old")
    result = _run(checker.check_status(attempt, job))
    assert result.status == "failed"
    assert result.exit_reason.startswith("mcp.assignment_attempt_mismatch:")

    current = _trusted_assignment(state="ended")
    result = _run(checker.check_status(attempt, job))
    assert result.status == "failed"
    assert result.exit_reason == "mcp.assignment_ended: host: exited"


def test_services_wire_host_assignment_lookup(monkeypatch):
    registry = _Registry([_Server(placement="trusted:host-a", project_id="p")])
    registry._pool = object()
    calls = []
    work = SimpleNamespace(
        mcp_assignment=lambda *args: calls.append(args) or _trusted_assignment()
    )
    monkeypatch.setattr("umrs.hosts.work.HostWork", lambda *_args, **_kwargs: work)
    monkeypatch.setattr(
        "umrs.hosts.registry.HostRegistry", lambda _pool: SimpleNamespace(venue="site")
    )

    services = mcp_server.build_mcp_server_services(registry)
    attempt = _attempt()
    attempt.backend_ref = "mcp_server|id=mcp-1"

    result = _run(services["checker"].check_status(attempt, _job({})))

    assert result.status == "running"
    assert calls == [("j-1", "p", "host-a")]


def test_kind_registered_everywhere():
    assert JobType.MCP_SERVER.value == "mcp_server"
    assert JobType.MCP_SERVER in DEFAULT_BACKOFFS
    assert DEFAULT_BACKOFFS[JobType.MCP_SERVER]["max_attempts"] == 1  # never a restart loop
