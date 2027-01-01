"""Front-end start executor of ``MCP_SERVER`` jobs (ADR-098 D-10, SH-M2).

A server registered with ``placement: frontend`` is started here: slot,
placement, launch, health check, removal. The container work is
``umrs.hosts.mcp_launch``; the job and its attempt stay the only record.

Address rule: ``mcp/egress.py`` refuses loopback for every registered URL,
except one that ``MCP_URL_ALLOWLIST`` names and an administrator registered.
Neither rule is used here. An instance this executor started is probed by
address, not by URL: the address podman publishes for the container of this
very attempt, and only while it equals the one recorded in the attempt's
``backend_ref`` at launch. Nothing a project can write (registry row, job
spec) is read for it, no name is resolved and no redirect is followed.

Credential rule: a site manifest may require keys of the server's sealed
credential set (``credential:<key>``). The set is the registry row of the
job's own project with the server's name, read here by exactly that pair: a
global row and another project's row are never opened for an instance. The
values are opened after admission, handed to the launcher and not kept; the
job row, the attempt and their events carry key names at most.

Removal rule: a container goes when its attempt is no longer live in the job
store, whoever ended it. ``InstanceReaper`` removes on its own thread: woken
when a job ends in this process, and every minute for the rest (a cancel from
another process, a restart, a removal that failed).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Collection
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp

from umrs.hosts.janitor import hosts_enabled, site_inline_profile, site_mcp_settings
from umrs.hosts.mcp_launch import (
    CREDENTIAL_UNAVAILABLE,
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
from umrs.mcp import instances
from umrs.mcp.credential_seal import (
    InstanceCredentials,
    MCPCredentialError,
    open_required,
)
from umrs.mcp.project_scope import project_key
from umrs.session_policy import mcp_max_instances, placement_labels
from umrs.session_policy.store import PolicyRuleStore, effective_limits_for
from umrs.shared.project_data_class import sensitive_placement

from .models import AttemptStatus, Job, JobStatus, JobType
from .monitor import AttemptCheckResult

logger = logging.getLogger(__name__)

INSTANCES_EXCEEDED = "mcp.max_instances_exceeded"
#: A restart refuses rather than launching while teardown is still unfinished.
RESTART_TEARDOWN_TIMEOUT = 30.0
RESTART_POLL_INTERVAL = 0.05
#: How long a running container may fail its health check after the start.
START_GRACE = timedelta(seconds=120)
_PROBE_TIMEOUT = aiohttp.ClientTimeout(total=10)
_SLOT_LOCK_CLASS = 0x4D435053  # "MCPS": this module's advisory lock space
_LIVE = (
    AttemptStatus.CREATED.value,
    AttemptStatus.SUBMITTED.value,
    AttemptStatus.RUNNING.value,
)
# The attempt's own status is not enough: boot recovery requeues or fails the
# job of a CREATED attempt and leaves the attempt CREATED.
_LIVE_SQL = (
    "a.status = ANY(%s) AND j.status = %s AND j.active_attempt_id = a.attempt_id"
)
_LIVE_ARGS = (list(_LIVE), JobStatus.RUNNING.value)


class McpRestartError(instances.InstanceRestartPending):
    """A running instance could not be safely restarted."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


async def get_health(session: aiohttp.ClientSession, url: str) -> tuple[bool, str]:
    """One ``GET <url>/health`` without redirects; (ok, named detail)."""
    try:
        async with session.get(
            f"{url.rstrip('/')}/health", allow_redirects=False
        ) as response:
            return 200 <= response.status < 300, f"http {response.status}"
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
    processes) cannot pass the cap. It frees itself when the attempt ends;
    ``left`` names ended attempts whose container is still there."""

    def __init__(self, pool: Any, site: str) -> None:
        self._pool = pool
        self._site = site

    def claim(
        self,
        attempt_id: str,
        project: str,
        limit: int | None,
        left: Collection[str] = (),
    ) -> None:
        mark = json.dumps({"mcp_slot": {"site": self._site, "project": project}})
        conn = self._pool.getconn()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_advisory_xact_lock(%s, hashtext(%s))",
                    (_SLOT_LOCK_CLASS, mark),
                )
                if limit is not None:
                    self._refuse_full(cur, (attempt_id, mark, list(left)), limit)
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
    def _refuse_full(cur: Any, slot: tuple[str, str, list[str]], limit: int) -> None:
        cur.execute(
            "SELECT COUNT(*) FROM job_attempts a JOIN jobs j ON j.job_id = a.job_id "
            "WHERE a.attempt_id <> %s AND a.metrics::jsonb @> %s::jsonb "
            f"AND (a.attempt_id = ANY(%s) OR ({_LIVE_SQL}))",
            (*slot, *_LIVE_ARGS),
        )
        used = cur.fetchone()[0]
        if used >= limit:
            raise McpLaunchError(
                INSTANCES_EXCEEDED,
                f"{used} of {limit} MCP server instances of this project are "
                "live; cancel one, or ask an admin to raise mcp.max_instances",
            )

    def ended(self, attempt_ids: Collection[str]) -> list[tuple[str, str]]:
        """(job, attempt) of those that are not live. An id this database does
        not know is left out: another server may share the host's podman."""
        if not attempt_ids:
            return []
        conn = self._pool.getconn()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT a.job_id, a.attempt_id FROM job_attempts a "
                    "JOIN jobs j ON j.job_id = a.job_id "
                    f"WHERE a.attempt_id = ANY(%s) AND ({_LIVE_SQL}) IS NOT TRUE",
                    (list(attempt_ids), *_LIVE_ARGS),
                )
                return cur.fetchall()
        finally:
            self._pool.putconn(conn)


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


def sealed_credential_set(pool: Any, project: str, name: str) -> Any:
    """The stored credential envelope of ``project``'s own row ``name``, or
    None. Never a global row: its credential is not this project's."""
    if not project:
        return None
    conn = pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT auth_config FROM mcp_servers "
                "WHERE name = %s AND COALESCE(TRIM(project_id), '') = %s",
                (name, project),
            )
            row = cur.fetchone()
    finally:
        pool.putconn(conn)
    stored = row[0] if row else None
    return json.loads(stored) if isinstance(stored, str) else stored


class McpFrontExecutor:
    """Starts, checks and removes the instances of this server's front."""

    def __init__(
        self,
        job_store: Any,
        settings: McpHostSettings,
        runtime: Any,
        sealed: Callable[[Any, str, str], Any] = sealed_credential_set,
    ) -> None:
        self._store = job_store
        self._settings = settings
        self._runtime = runtime
        self._sealed = sealed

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
        address = self._runtime.launch_mcp(cfg, self._opened(job, cfg))
        # A cancel during the launch found no container to remove.
        if self._store.get_attempt(cfg.attempt_id).status.value not in _LIVE:
            self._runtime.teardown_attempt(cfg.instance_id, cfg.attempt_id)
            raise McpLaunchError("mcp.cancelled", "the job ended during the launch")
        return address

    def _opened(self, job: Job, cfg: McpInstanceConfig) -> InstanceCredentials | None:
        """The values of the keys the manifest requires, for this start only."""
        if not cfg.credentials:
            return None
        project = project_key(job.project_id)
        try:
            return open_required(
                self._sealed(self._store.db_pool, project, cfg.server_name),
                project_id=project,
                name=cfg.server_name,
                keys=cfg.credentials,
            )
        except MCPCredentialError as exc:
            raise McpLaunchError(
                CREDENTIAL_UNAVAILABLE,
                f"server {cfg.server_name!r} starts with the credentials "
                f"{list(cfg.credentials)} of this project's registration of it: "
                f"{exc.reason}",
            ) from None

    def _admit(self, job: Job, cfg: McpInstanceConfig) -> None:
        """The project's policy: a host that may run it, then a free slot."""
        pool, site = self._store.db_pool, self._store.site_name
        project = project_key(job.project_id)
        policy = effective_limits_for(
            PolicyRuleStore(pool), venue=site, user_id=job.user_id, project_id=project
        )
        sensitive, note = sensitive_placement(pool, project)
        request = PlacementRequest(
            role="mcp",
            cpus=parse_cpus(cfg.cpus),
            memory_gb=parse_memory_gb(cfg.memory),
            labels=placement_labels(policy),
            sensitive=sensitive,
        )
        try:
            place(_site_hosts(pool, site), request)
        except PlacementRefused as exc:
            raise McpLaunchError(f"mcp.{exc.code}", exc.message + note) from exc
        InstanceSlots(pool, site).claim(
            cfg.attempt_id, project, mcp_max_instances(policy), self.reap()
        )

    # ── check and end ─────────────────────────────────────────────────

    async def check(
        self, job_id: str, attempt: Any, recorded: str
    ) -> AttemptCheckResult:
        """Running while podman runs this attempt's container at ``recorded``
        and it answers; its end is a named failure."""
        result = await self._judge(job_id, attempt, recorded)
        return await self.settled(job_id, attempt, result)

    async def settled(
        self, job_id: str, attempt: Any, result: AttemptCheckResult
    ) -> AttemptCheckResult:
        """A failure counts once the container is gone: a requeued job frees
        its slot at once, so until then the attempt stays as it is."""
        if result.status != "failed":
            return result
        gone = await asyncio.to_thread(self._remove, job_id, attempt.attempt_id)
        return result if gone else AttemptCheckResult.unknown()

    async def restart(self, project_id: Any, instance_id: str) -> instances.Instance:
        """Cancel a running instance and requeue it after its old teardown."""
        job = await asyncio.to_thread(
            instances.project_instance, self._store, project_id, instance_id
        )
        if job.status != JobStatus.RUNNING:
            if job.status in (JobStatus.FAILED, JobStatus.CANCELLED):
                await self._await_terminal_teardown(job.job_id)
            return await asyncio.to_thread(
                instances.restart_instance, self._store, project_id, instance_id
            )
        attempt_id = job.active_attempt_id
        if not attempt_id:
            raise McpRestartError("attempt_unavailable")
        try:
            await asyncio.to_thread(
                self._store.cancel_job,
                job.job_id,
                reason="mcp_instance_restarting",
                attempt_id=attempt_id,
            )
        except Exception as exc:
            raise McpRestartError("cancel_failed") from exc
        await self._await_old_attempt_gone(job.job_id, attempt_id)
        return await asyncio.to_thread(
            instances.restart_instance, self._store, project_id, instance_id
        )

    async def _await_terminal_teardown(self, job_id: str) -> None:
        """A cancelled job has no active pointer; its attempts still identify
        containers that a concurrent restart must wait for."""
        try:
            attempts = await asyncio.to_thread(self._store.get_attempts_for_job, job_id)
        except Exception as exc:
            raise McpRestartError("teardown_failed") from exc
        for attempt in attempts:
            await self._await_old_attempt_gone(job_id, attempt.attempt_id)

    async def _await_old_attempt_gone(self, job_id: str, attempt_id: str) -> None:
        """Use the existing reaper until this attempt, not a successor, is gone."""
        deadline = time.monotonic() + RESTART_TEARDOWN_TIMEOUT
        while True:
            try:
                left = await asyncio.to_thread(self.reap)
                present = await asyncio.to_thread(self._runtime.mcp_attempts)
            except Exception as exc:
                raise McpRestartError("teardown_failed") from exc
            if attempt_id in left:
                raise McpRestartError("teardown_failed")
            if attempt_id not in present:
                return
            if time.monotonic() >= deadline:
                raise McpRestartError("teardown_timeout")
            await asyncio.sleep(RESTART_POLL_INTERVAL)

    async def _judge(
        self, job_id: str, attempt: Any, recorded: str
    ) -> AttemptCheckResult:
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

    def reap(self) -> list[str]:
        """Remove what ended attempts left; the attempts that could not be."""
        slots = InstanceSlots(self._store.db_pool, self._store.site_name)
        ended = slots.ended(self._runtime.mcp_attempts())
        return [attempt for job, attempt in ended if not self._remove(job, attempt)]

    def _remove(self, job_id: str, attempt_id: str) -> bool:
        try:
            self._runtime.teardown_attempt(job_id, attempt_id)
        except McpLaunchError as exc:
            logger.warning("MCP instance of job %s not removed: %s", job_id, exc)
            return False
        return True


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
        return False
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - started_at
    return timedelta(0) <= age < START_GRACE


def front_executor() -> McpFrontExecutor | None:
    """This server's executor; None without a running job service."""
    from .service import get_job_service

    service = get_job_service()
    if service is None:
        return None
    root = os.environ.get("UMRS_VENUE_SESSION_ROOT", "").strip()
    runtime = InlineMcpRuntime(session_root=Path(root) if root else SESSION_DIR_ROOT)
    return McpFrontExecutor(service.job_store, site_mcp_settings(), runtime)


class InstanceReaper:
    """Runs :meth:`McpFrontExecutor.reap` on one thread, so that ending a job
    never waits for podman."""

    def __init__(self, interval_s: float = 60.0) -> None:
        self._interval = interval_s
        self._wake = threading.Event()
        self._stopped = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the thread once, where the site configured an MCP image."""
        if self._thread is not None or not site_mcp_settings().image:
            return
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, name="umrs-mcp", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stopped = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def wake(self) -> None:
        self._wake.set()

    def _loop(self) -> None:
        while True:
            self._wake.wait(self._interval)
            self._wake.clear()
            if self._stopped:
                return
            self._sweep()

    @staticmethod
    def _sweep() -> None:
        try:
            executor = front_executor()
            if executor is not None:
                executor.reap()
        except Exception as exc:  # noqa: BLE001 — the next round tries again
            logger.warning("MCP instances not swept: %s", exc)


REAPER = InstanceReaper()


def end_instance(job: Any, _state: str, _attempt: Any, _reason: str) -> None:
    """Terminal listener: a finished job leaves no container behind. Called on
    the server's event loop, so it only wakes the reaper."""
    if job.job_type == JobType.MCP_SERVER:
        REAPER.wake()


__all__ = [
    "INSTANCES_EXCEEDED",
    "REAPER",
    "InstanceReaper",
    "InstanceSlots",
    "McpFrontExecutor",
    "McpRestartError",
    "end_instance",
    "front_executor",
    "get_health",
    "probe_instance",
    "sealed_credential_set",
]
