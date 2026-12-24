"""MCP_SERVER durable job kind — instance lifecycle + accounting (D-22 first lane).

The design: hatch starts, health-checks, restarts and stops servers;
UMRS accounts for them like sessions. The R4 hatch runtime bridge owns
the local child-process lane; this kind is UMRS's durable accounting
row for a server INSTANCE — one job per running instance, attempt =
the instance's life, status = the registry truth (health-checked).

A server registered with ``placement: frontend`` is started by UMRS on
the front (``jobs/mcp_executor.py``, SH-M2); its attempt fails
``mcp.executor_unavailable`` where the site configured no MCP image. Any
other placement is accounted for only: the instance runs elsewhere and the
checker probes its registered URL.
"""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp

from umrs.hosts.mcp_launch import EXECUTOR_UNAVAILABLE, McpLaunchError

from ..mcp import egress
from ..mcp.project_scope import project_key, resolve_server_for_project
from .backend_refs import parse_backend_ref
from .mcp_executor import McpFrontExecutor, end_instance, front_executor, get_health
from .models import Job, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker
from .store import register_process_job_terminal_listener

_REF_PREFIX = "mcp_server|"


def validate_mcp_server_spec(spec: dict) -> dict:
    """spec: {server_id | server_name (one required), project_id (required)}.

    ``project_id`` is kept (ADR-098 D-11): names are unique per project
    since migration 0140, so resolution is always (project_id, id|name).
    Before 2026-11-24 the validator dropped it and a job could resolve
    another project's server of the same name.
    """
    if not isinstance(spec, dict):
        raise TypeError("mcp_server spec must be an object")
    server_id = str(spec.get("server_id") or "").strip()
    server_name = str(spec.get("server_name") or "").strip()
    project_id = project_key(spec.get("project_id"))
    if not server_id and not server_name:
        raise ValueError("mcp_server spec requires server_id or server_name")
    if server_id and server_name:
        raise ValueError("mcp_server spec takes server_id or server_name, not both")
    if not project_id:
        raise ValueError(
            "mcp_server.project_required: mcp_server spec requires project_id"
        )
    return {
        "server_id": server_id,
        "server_name": server_name,
        "project_id": project_id,
    }


def _job_scoped_spec(job: Job) -> dict:
    """The validated spec, refused when it names a project the job is not in."""
    spec = validate_mcp_server_spec(dict(job.spec or {}))
    if spec["project_id"] != project_key(getattr(job, "project_id", None)):
        raise ValueError(
            "mcp_server.project_mismatch: spec project_id differs from the job's project"
        )
    return spec


def _registry_from(factory: Any) -> Any:
    """The MCP store behind ``factory`` (a store or a zero-arg factory)."""
    if callable(factory) and not hasattr(factory, "get_server"):
        return factory()
    return factory


class McpServerBackend:
    """Register the instance row; the registry is the runtime truth.

    Submit resolves the registry row (fail-named when absent), starts a
    ``frontend`` server's instance, and stamps the instance ref — the
    health checker owns lifecycle truth from there.
    """

    def __init__(self, registry=None, executor=front_executor) -> None:
        # registry: an awaitable/sync factory returning the MCP store
        self._registry_factory = registry
        self._executor_factory = executor

    @property
    def backend_name(self) -> str:
        return "mcp_server"

    async def submit_job(self, job: Job, attempt) -> str:
        spec = _job_scoped_spec(job)
        if self._registry_factory is None:
            return f"{_REF_PREFIX}degraded=no_registry"
        server = resolve_server_for_project(
            _registry_from(self._registry_factory),
            project_id=spec["project_id"],
            server_id=spec["server_id"],
            server_name=spec["server_name"],
        )
        if server is None:
            # Absent and another project's row refuse alike (no oracle).
            return f"{_REF_PREFIX}error=server_not_in_registry"
        server_id = str(getattr(server, "server_id", ""))
        attempt.metrics["mcp_server_id"] = server_id
        ref = f"{_REF_PREFIX}id={server_id}"
        if getattr(server, "placement", "local") != "frontend":
            return ref
        address = await asyncio.to_thread(
            _required(self._executor_factory()).start, job, attempt, server.name
        )
        return f"{ref}|instance={address}"


def _required(executor: McpFrontExecutor | None) -> McpFrontExecutor:
    if executor is None:
        raise McpLaunchError(EXECUTOR_UNAVAILABLE, "no durable job service runs here")
    return executor


def _is_ip(host: str) -> bool:
    import ipaddress

    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


async def _probe_server(url: str) -> tuple[bool, str]:
    """One HTTP probe of the server's health endpoint; (ok, named detail)."""
    import urllib.parse

    # Same rule as a proxied call (mcp/egress.py): never probe a non-public
    # address a registered name or literal points at (2026-12-23). The checked
    # session repeats it on the addresses it connects to, so a name that
    # resolves differently the second time is refused too.
    host = urllib.parse.urlparse(url).hostname or ""
    refusal = (
        egress.address_refusal(host)
        if _is_ip(host)
        else await egress.resolve_refusal(host)
    )
    if refusal:
        return False, "blocked address"
    async with egress.checked_session(aiohttp.ClientTimeout(total=10)) as session:
        return await get_health(session, url)


class McpServerStatusChecker(BackendStatusChecker):
    """Health-check the registered server's URL; the registry is truth.

    Healthy → running (a long-lived instance: the attempt IS its life);
    probe failure → failed with the named probe detail; degraded or
    absent-registry refs → failed named (never a silent pass). An instance
    the front started is checked by its executor, never through a URL."""

    def __init__(self, registry_factory=None, executor=front_executor) -> None:
        self._registry_factory = registry_factory
        self._executor_factory = executor

    @property
    def job_type(self) -> JobType:
        return JobType.MCP_SERVER

    def _server_url(
        self, server_id: str, project_id: str
    ) -> tuple[str, AttemptCheckResult | None]:
        """The registered instance URL, or the named failure result.

        The row must still be visible to the job's project (ADR-098 D-11).
        """
        if self._registry_factory is None:
            return "", AttemptCheckResult.failed("MCP registry unavailable")
        server = resolve_server_for_project(
            _registry_from(self._registry_factory),
            project_id=project_id,
            server_id=server_id,
        )
        if server is None:
            return "", AttemptCheckResult.failed(
                f"MCP server {server_id!r} left the registry"
            )
        url = str(getattr(server, "url", "") or "")
        if not url:
            return "", AttemptCheckResult.failed(f"MCP server {server_id!r} has no URL")
        return url, None

    async def check_status(self, attempt: Any, job: Job) -> AttemptCheckResult:
        ref = attempt.backend_ref or ""
        if not ref.startswith(_REF_PREFIX):
            return AttemptCheckResult.failed("Unexpected backend reference")
        if "degraded=" in ref or "error=" in ref:
            return AttemptCheckResult.failed(
                "mcp_server submitted without a registry-resolved instance"
            )
        fields = parse_backend_ref(ref)
        server_id = fields.get("id", "")
        url, refusal = self._server_url(
            server_id, project_key(getattr(job, "project_id", None))
        )
        if refusal is not None:
            return refusal
        if "instance" in fields:
            return await self._check_instance(attempt, job, fields["instance"])
        ok, detail = await _probe_server(url)
        if ok:
            result = AttemptCheckResult.running(detail=f"instance healthy ({detail})")
            result.metrics = {"mcp_server_id": server_id}
            return result
        return AttemptCheckResult.failed(f"instance unhealthy: {detail}")

    async def _check_instance(
        self, attempt: Any, job: Job, recorded: str
    ) -> AttemptCheckResult:
        executor = self._executor_factory()
        if executor is None:
            return AttemptCheckResult.unknown()
        return await executor.check(job.job_id, attempt, recorded)


def build_mcp_server_services(registry_factory=None):
    """Adapter-registry entry: backend + checker sharing one registry.

    Runs before boot reconciliation, so an instance whose attempt a restart
    lost is removed by the same listener as a cancelled or failed one."""
    register_process_job_terminal_listener(end_instance)
    return {
        "backend": McpServerBackend(registry=registry_factory),
        "checker": McpServerStatusChecker(registry_factory=registry_factory),
    }
