"""Front-end start executor of ``MCP_SERVER`` jobs (ADR-098 D-10, SH-M2).

A server registered with ``placement: frontend`` is started here: slot,
placement, launch, health check, removal. The container work is
``umrs.hosts.mcp_launch``; the job and its attempt stay the only record.

Address rule: ``mcp/egress.py`` refuses loopback for every registered URL and
has no exception. An instance this executor started is probed by address, not
by URL: the address podman publishes for the container of this very attempt,
and only while it equals the one recorded in the attempt's ``backend_ref`` at
launch. Nothing a project can write (registry row, job spec) is read for it,
no name is resolved and no redirect is followed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp

from umrs.hosts.janitor import hosts_enabled, site_inline_profile, site_mcp_settings
from umrs.hosts.mcp_launch import (
    InlineMcpRuntime,
    McpHostSettings,
    McpInstanceConfig,
    McpInstanceState,
    McpLaunchError,
    instance_config,
)
from umrs.hosts.placement import (
    PlacementRefused,
    PlacementRequest,
    parse_cpus,
    parse_memory_gb,
    place,
)
from umrs.hosts.registry import HostRecord, HostRegistry
from umrs.hosts.runtime import INLINE_HOST_ID, SESSION_DIR_ROOT
from umrs.mcp.project_scope import project_key
from umrs.session_policy import mcp_max_instances, placement_labels
from umrs.session_policy.store import PolicyRuleStore, effective_limits_for
from umrs.shared.project_data_class import data_class_for_project

from .models import AttemptStatus, Job, JobType
from .monitor import AttemptCheckResult

logger = logging.getLogger(__name__)

INSTANCES_EXCEEDED = "mcp.max_instances_exceeded"
#: How long a running container may fail its health check after the start.
START_GRACE = timedelta(seconds=120)
_PROBE_TIMEOUT = aiohttp.ClientTimeout(total=10)
_SLOT_LOCK_CLASS = 0x4D435053  # "MCPS": this module's advisory lock space
_LIVE = (
    AttemptStatus.CREATED.value,
    AttemptStatus.SUBMITTED.value,
    AttemptStatus.RUNNING.value,
)


async def get_health(session: aiohttp.ClientSession, url: str) -> tuple[bool, str]:
    """One ``GET <url>/health`` without redirects; (ok, named detail)."""
    try:
        async with session.get(
            f"{url.rstrip('/')}/health", allow_redirects=False
        ) as response:
            return response.status < 500, f"http {response.status}"
    except Exception as exc:  # noqa: BLE001 — the probe names its class
        return False, type(exc).__name__


async def probe_instance(address: str) -> tuple[bool, str]:
    """Probe an address the launcher read from podman (``127.0.0.1:<port>``)."""
    async with aiohttp.ClientSession(timeout=_PROBE_TIMEOUT) as session:
        return await get_health(session, f"http://{address}")


class InstanceSlots:
    """``mcp.max_instances``: live instances per project at one site.

    The slot is a mark on the attempt row, written under a transaction
    advisory lock together with the count, so parallel starts (threads,
    processes) cannot pass the cap. It frees itself when the attempt ends."""

    def __init__(self, pool: Any, site: str) -> None:
        self._pool = pool
        self._site = site

    def claim(self, attempt_id: str, project: str, limit: int | None) -> None:
        mark = json.dumps({"mcp_slot": {"site": self._site, "project": project}})
        conn = self._pool.getconn()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_advisory_xact_lock(%s, hashtext(%s))",
                    (_SLOT_LOCK_CLASS, mark),
                )
                self._refuse_full(cur, (attempt_id, mark), limit)
                cur.execute(
                    "UPDATE job_attempts SET metrics = "
                    "COALESCE(metrics, '{}')::jsonb || %s::jsonb "
                    "WHERE attempt_id = %s AND status = ANY(%s) RETURNING 1",
                    (mark, attempt_id, list(_LIVE)),
                )
                if cur.fetchone() is None:
                    raise McpLaunchError("mcp.cancelled", "the attempt already ended")
        finally:
            self._pool.putconn(conn)

    @staticmethod
    def _refuse_full(cur: Any, slot: tuple[str, str], limit: int | None) -> None:
        if limit is None:
            return
        cur.execute(
            "SELECT COUNT(*) FROM job_attempts WHERE attempt_id <> %s "
            "AND status = ANY(%s) AND metrics::jsonb @> %s::jsonb",
            (slot[0], list(_LIVE), slot[1]),
        )
        used = cur.fetchone()[0]
        if used >= limit:
            raise McpLaunchError(
                INSTANCES_EXCEEDED,
                f"{used} of {limit} MCP server instances of this project are "
                "live; cancel one, or ask an admin to raise mcp.max_instances",
            )


def _site_hosts(pool: Any, site: str) -> list[HostRecord]:
    if hosts_enabled():
        return HostRegistry(pool, venue=site).hosts()
    profile = site_inline_profile()
    return [
        HostRecord(
            INLINE_HOST_ID,
            venue=site,
            roles=("mcp",),
            labels=profile["labels"],
            capacity=profile["capacity"],
            isolation=profile["isolation"],
        )
    ]


class McpFrontExecutor:
    """Starts, checks and removes the instances of this server's front."""

    def __init__(self, job_store: Any, settings: McpHostSettings, runtime: Any) -> None:
        self._store = job_store
        self._settings = settings
        self._runtime = runtime

    # ── start ─────────────────────────────────────────────────────────

    def start(self, job: Job, attempt: Any, server_name: str) -> str:
        """Launch the attempt's instance; returns its recorded address."""
        cfg = instance_config(
            self._settings,
            job_id=job.job_id,
            attempt_id=attempt.attempt_id,
            server_name=server_name,
        )
        self._admit(job, cfg)
        address = self._runtime.launch_mcp(cfg)
        # A cancel during the launch found no container to remove.
        if self._store.get_attempt(cfg.attempt_id).status.value not in _LIVE:
            self._runtime.teardown_mcp(cfg.instance_id)
            raise McpLaunchError("mcp.cancelled", "the job ended during the launch")
        return address

    def _admit(self, job: Job, cfg: McpInstanceConfig) -> None:
        """The project's policy: a host that may run it, then a free slot."""
        pool, site = self._store.db_pool, self._store.site_name
        project = project_key(job.project_id)
        policy = effective_limits_for(
            PolicyRuleStore(pool), venue=site, user_id=job.user_id, project_id=project
        )
        request = PlacementRequest(
            role="mcp",
            cpus=parse_cpus(cfg.cpus),
            memory_gb=parse_memory_gb(cfg.memory),
            labels=placement_labels(policy),
            sensitive=data_class_for_project(pool, project) == "sensitive",
        )
        try:
            place(_site_hosts(pool, site), request)
        except PlacementRefused as exc:
            raise McpLaunchError(f"mcp.{exc.code}", exc.message) from exc
        InstanceSlots(pool, site).claim(
            cfg.attempt_id, project, mcp_max_instances(policy)
        )

    # ── check and end ─────────────────────────────────────────────────

    async def check(
        self, job_id: str, attempt: Any, recorded: str
    ) -> AttemptCheckResult:
        """Running while podman runs this attempt's container at ``recorded``
        and it answers; its end is a named failure."""
        state = await asyncio.to_thread(
            self._runtime.mcp_state, job_id, attempt.attempt_id
        )
        if (ended := _not_running(state, recorded)) is not None:
            return ended
        ok, detail = await probe_instance(state.address)
        if ok:
            return AttemptCheckResult.running(detail=f"instance healthy ({detail})")
        if _in_grace(attempt.started_at):
            return AttemptCheckResult.running(detail=f"instance starting ({detail})")
        return AttemptCheckResult.failed(f"mcp.instance_unhealthy: {detail}")

    def end(self, job_id: str) -> None:
        self._runtime.teardown_mcp(job_id)


def _not_running(state: McpInstanceState, recorded: str) -> AttemptCheckResult | None:
    if state.status == "unknown":  # podman did not answer: ask again next cycle
        return AttemptCheckResult.unknown()
    if state.status != "running":
        reason = f"mcp.instance_{state.status}: {state.detail or 'no container'}"
        return AttemptCheckResult.failed(reason)
    if state.address != recorded:
        return AttemptCheckResult.failed(
            "mcp.instance_address_changed: not the address recorded at launch"
        )
    return None


def _in_grace(started_at: datetime | None) -> bool:
    """``started_at`` as the job store writes it: UTC, with or without a zone."""
    if started_at is None:
        return True
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - started_at < START_GRACE


def front_executor() -> McpFrontExecutor | None:
    """This server's executor; None without a running job service."""
    from .service import get_job_service

    service = get_job_service()
    if service is None:
        return None
    root = os.environ.get("UMRS_VENUE_SESSION_ROOT", "").strip()
    runtime = InlineMcpRuntime(session_root=Path(root) if root else SESSION_DIR_ROOT)
    return McpFrontExecutor(service.job_store, site_mcp_settings(), runtime)


def end_instance(job: Any, _state: str, _attempt: Any, _reason: str) -> None:
    """Terminal listener: a finished job leaves no container behind."""
    if job.job_type != JobType.MCP_SERVER or not site_mcp_settings().image:
        return
    executor = front_executor()
    if executor is not None:
        executor.end(job.job_id)


__all__ = [
    "INSTANCES_EXCEEDED",
    "InstanceSlots",
    "McpFrontExecutor",
    "end_instance",
    "front_executor",
    "get_health",
    "probe_instance",
]
