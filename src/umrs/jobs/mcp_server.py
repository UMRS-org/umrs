"""MCP_SERVER durable job kind — instance lifecycle + accounting (D-22 first lane).

The design: hatch starts, health-checks, restarts and stops servers;
UMRS accounts for them like sessions. The R4 hatch runtime bridge owns
the local child-process lane; this kind is UMRS's durable accounting
row for a server INSTANCE — one job per running instance, attempt =
the instance's life, status = the registry truth (health-checked).

A server registered with ``placement: frontend`` is started by UMRS on
the front (``jobs/mcp_executor.py``, SH-M2); its attempt fails
``mcp.executor_unavailable`` where the site configured no MCP image. A
``trusted:<host>`` placement is accounted for by its host assignment. Any
other placement is accounted for only: the instance runs elsewhere and the
checker probes its registered URL.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from typing import Any

import aiohttp

from umrs.hosts.mcp_launch import EXECUTOR_UNAVAILABLE, McpLaunchError

from ..mcp import egress
from ..mcp.project_scope import (
    allowlist_counts,
    find_server_for_project,
    project_key,
    resolve_server_for_project,
)
from .backend_refs import parse_backend_ref
from .mcp_executor import (
    REAPER,
    McpFrontExecutor,
    end_instance,
    front_executor,
    get_health,
)
from .models import Job, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker
from .store import register_process_job_terminal_listener

logger = logging.getLogger(__name__)

_REF_PREFIX = "mcp_server|"
#: How long after boot a start waits for the HTTP sidecar's registry.
REGISTRY_BOOT_WAIT_S = 60.0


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


def _installed_registry() -> Any:
    """The registry the HTTP sidecar installed, or None before it did. The
    durable runtime builds this lane first, so it is read at every use."""
    from .adapters import _mcp_registry_factory

    return _mcp_registry_factory()


def _assignment_lookup_for(registry_factory):
    """Read trusted assignments through the installed store's site pool."""

    def lookup(job_id, project, host_id):
        registry = _registry_from(registry_factory)
        pool = getattr(registry, "_pool", None)
        if pool is None:
            return None
        from umrs.hosts.registry import HostRegistry
        from umrs.hosts.work import HostWork

        # This is a read-only lookup; HostWork's broker is needed for writes.
        work = HostWork(pool, registry=HostRegistry(pool), broker=None)
        return work.mcp_assignment(job_id, project, host_id)

    return lookup


@functools.cache
def _boot_deadline() -> float:
    """Fixed by the first call, when the lane is first built."""
    return time.monotonic() + REGISTRY_BOOT_WAIT_S


async def _registry_for_start(factory: Any) -> Any:
    """The registry; right after boot, wait for the sidecar to install it."""
    while (registry := _registry_from(factory)) is None:
        if factory is not _installed_registry or time.monotonic() > _boot_deadline():
            return None
        await asyncio.sleep(0.2)
    return registry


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
        registry = await _registry_for_start(self._registry_factory)
        if registry is None:
            return f"{_REF_PREFIX}degraded=no_registry"
        server = resolve_server_for_project(
            registry,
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


async def _probe_server(url: str, use_allowlist: bool = False) -> tuple[bool, str]:
    """One HTTP probe of the server's health endpoint; (ok, named detail)."""
    # Same rule as a proxied call (mcp/egress.py): never probe a non-public
    # address a registered name or literal points at (2026-12-23). The checked
    # session repeats it on the addresses it connects to, so a name that
    # resolves differently the second time is refused too.
    try:
        host = egress.connect_host(url)
    except ValueError:
        return False, "invalid URL"
    refusal = (
        egress.address_refusal(host, use_allowlist=use_allowlist)
        if _is_ip(host)
        else await egress.resolve_refusal(host, use_allowlist=use_allowlist)
    )
    if refusal:
        return False, "blocked address"
    timeout = aiohttp.ClientTimeout(total=10)
    async with egress.checked_session(timeout, use_allowlist=use_allowlist) as session:
        return await get_health(session, url)


class McpServerStatusChecker(BackendStatusChecker):
    """Check the registered server; the registry and host work are truth.

    Healthy → running (a long-lived instance: the attempt IS its life);
    probe failure → failed with the named probe detail; degraded or
    absent-server refs → failed named (never a silent pass); a registry that
    does not answer → unknown, asked again next cycle. An instance
    the front started is checked by its executor, never through a URL."""

    def __init__(
        self, registry_factory=None, executor=front_executor, assignment_lookup=None
    ) -> None:
        self._registry_factory = registry_factory
        self._executor_factory = executor
        self._assignment_lookup = assignment_lookup

    @property
    def job_type(self) -> JobType:
        return JobType.MCP_SERVER

    def _registered(
        self, server_id: str, project_id: str
    ) -> tuple[Any, AttemptCheckResult | None]:
        """The registry row, or the result that ends the check.

        The row must still be visible to the job's project (ADR-098 D-11).
        """
        registry = _registry_from(self._registry_factory)
        if registry is None:
            return None, AttemptCheckResult.unknown()
        try:
            server = find_server_for_project(
                registry, project_id=project_id, server_id=server_id
            )
        except Exception as exc:  # noqa: BLE001 — no answer is not an absent row
            logger.warning(
                "MCP server %r not looked up: %s", server_id, type(exc).__name__
            )
            return None, AttemptCheckResult.unknown()
        if server is None:
            return None, AttemptCheckResult.failed(
                f"MCP server {server_id!r} left the registry"
            )
        if not getattr(server, "url", ""):
            return None, AttemptCheckResult.failed(
                f"MCP server {server_id!r} has no URL"
            )
        return server, None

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
        server, refusal = self._registered(
            server_id, project_key(getattr(job, "project_id", None))
        )
        if str(getattr(server, "placement", "")).startswith("trusted:"):
            return self._check_trusted_assignment(attempt, job, server)
        if "instance" in fields:
            return await self._check_instance(attempt, job, fields["instance"], refusal)
        if refusal is not None:
            return refusal
        ok, detail = await _probe_server(str(server.url), allowlist_counts(server))
        if ok:
            result = AttemptCheckResult.running(detail=f"instance healthy ({detail})")
            result.metrics = {"mcp_server_id": server_id}
            return result
        return AttemptCheckResult.failed(f"instance unhealthy: {detail}")

    def _check_trusted_assignment(self, attempt, job, server) -> AttemptCheckResult:
        """Read this attempt's assignment; never probe a trusted server's URL."""
        if self._assignment_lookup is None:
            return AttemptCheckResult.unknown()
        host_id = server.placement.removeprefix("trusted:")
        try:
            assignment = self._assignment_lookup(
                job.job_id, project_key(getattr(job, "project_id", None)), host_id
            )
        except Exception:  # a store outage is retried next cycle
            logger.exception("trusted MCP assignment lookup failed")
            return AttemptCheckResult.unknown()
        if assignment is None:
            return AttemptCheckResult.unknown()
        if not assignment.live:
            detail = assignment.end_reason or assignment.state
            return AttemptCheckResult.failed(f"mcp.assignment_ended: {detail}")
        assigned_attempt = assignment.worker.get("attempt_id")
        if assigned_attempt != attempt.attempt_id:
            return AttemptCheckResult.failed(
                "mcp.assignment_attempt_mismatch: assignment belongs to another attempt"
            )
        result = AttemptCheckResult.running(detail=f"trusted assignment {assignment.state}")
        result.metrics = {"mcp_server_id": server.server_id}
        return result

    async def _check_instance(
        self,
        attempt: Any,
        job: Job,
        recorded: str,
        refusal: AttemptCheckResult | None,
    ) -> AttemptCheckResult:
        executor = self._executor_factory()
        if executor is None:
            return AttemptCheckResult.unknown()
        if refusal is not None:
            return await executor.settled(job.job_id, attempt, refusal)
        return await executor.check(job.job_id, attempt, recorded)


def build_mcp_server_services(registry_factory=None, assignment_lookup=None):
    """Adapter-registry entry: backend + checker sharing one registry
    (without one, whatever the sidecar has installed at the time of use).

    Runs before boot reconciliation, so an instance whose attempt a restart
    lost is removed by the same listener as a cancelled or failed one."""
    register_process_job_terminal_listener(end_instance)
    REAPER.start()
    _boot_deadline()
    if registry_factory is None:
        registry_factory = _installed_registry
    if assignment_lookup is None:
        assignment_lookup = _assignment_lookup_for(registry_factory)
    return {
        "backend": McpServerBackend(registry=registry_factory),
        "checker": McpServerStatusChecker(
            registry_factory=registry_factory, assignment_lookup=assignment_lookup
        ),
    }
