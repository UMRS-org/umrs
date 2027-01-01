"""Instances of front-end MCP servers, read through the job store (SH-M2).

An instance is one ``MCP_SERVER`` job of a project at this site: the job id is
the instance id, the active attempt is its life (``jobs/mcp_executor.py``).
This module reads the listing behind ``GET /umrs/mcp/instances`` and the target
of a tool call to a server placed on ``frontend``; it also requeues a terminal
instance through the job store.

Address rule. A tool call to such a server goes to the address the executor
recorded in the ``backend_ref`` of the instance's live attempt, never to the
registry row's ``url`` (project members write that row). The recorded address
is used only while

- the job is running at this site, in the caller's project, and the attempt
  is the job's active one, and
- podman runs a container labelled with that very attempt, published at that
  very address (:func:`confirm`, asked before every connection).

A port that an ended attempt left, and that another project's container took
over, fails the second test. The address is ``127.0.0.1:<port>``, a literal:
no name is resolved. It never leaves this module's :class:`Instance` except
through ``Instance.address``; ``public()`` and ``repr`` leave it out.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from umrs.hosts.mcp_launch import PUBLISH_HOST, InlineMcpRuntime
from umrs.hosts.runtime import SESSION_DIR_ROOT
from umrs.jobs.backend_refs import parse_backend_ref
from umrs.jobs.models import AttemptStatus, JobStatus, JobType
from umrs.jobs.store import (
    AttemptNotFoundError,
    InvalidTransitionError,
    JobNotFoundError,
)
from umrs.mcp.project_scope import project_key

#: Jobs read per state for one project; ``mcp.max_instances`` is far below.
LIST_LIMIT = 200
_TERMINAL_PAGE_LIMIT = 100
_REF_PREFIX = "mcp_server|"
_ADDRESS = re.compile(rf"{re.escape(PUBLISH_HOST)}:[1-9][0-9]{{0,4}}")
_ANY_ADDRESS = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?")
_WAITING = (JobStatus.PLANNED, JobStatus.QUEUED)
_LAUNCHED = (AttemptStatus.SUBMITTED, AttemptStatus.RUNNING)
_RESTARTABLE = (JobStatus.FAILED, JobStatus.CANCELLED)


class InstanceNotRunning(RuntimeError):
    """No instance of the server may be called now; ``reason`` is a closed word."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class InstanceLivenessUnavailable(RuntimeError):
    """The job store could not report whether the recorded attempt is live."""


class InstanceRestartPending(RuntimeError):
    """The instance is active or otherwise not terminal-retryable."""


class InstanceNotFound(LookupError):
    """No such instance in the project (absent and foreign read alike)."""


@dataclass(frozen=True)
class Instance:
    """One instance as the job store records it."""

    instance_id: str
    server_id: str
    server: str
    state: str  # "starting" | "running"
    attempt: int | None = None
    started_at: datetime | None = None
    last_check: str = ""
    attempt_id: str = field(default="", repr=False)
    address: str = field(default="", repr=False)

    def public(self) -> dict[str, Any]:
        """What a caller may see: no address, no attempt id."""
        return {
            "instance_id": self.instance_id,
            "server_id": self.server_id,
            "server": self.server,
            "state": self.state,
            "attempt": self.attempt,
            "started_at": _utc_iso(self.started_at),
            "last_check": self.last_check,
        }

    def hide(self, text: str) -> str:
        """``text`` (an error of a call to this instance) without its address
        or port."""
        port = self.address.rpartition(":")[2]
        if port:
            text = re.sub(rf"(?<![0-9]){port}(?![0-9])", "<port>", text)
        return scrub(text)


def _utc_iso(value: datetime | None) -> str | None:
    """ISO text in UTC; the job store writes UTC with or without a zone."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def scrub(text: str) -> str:
    """``text`` without anything that reads as an address."""
    return _ANY_ADDRESS.sub("<address>", text or "")


def _at_this_site(store: Any, job: Any) -> bool:
    """Another site's instance listens on that site's host, not on this one."""
    site = str(getattr(store, "site_name", "") or "")
    return str(getattr(job, "venue", "") or "") in ("", site)


def _own(store: Any, job: Any, project: str) -> bool:
    return (
        job.job_type == JobType.MCP_SERVER
        and project_key(job.project_id) == project
        and _at_this_site(store, job)
    )


def _active_attempt(store: Any, job: Any) -> Any | None:
    if not job.active_attempt_id:
        return None
    try:
        attempt = store.get_attempt(job.active_attempt_id)
    except AttemptNotFoundError:
        return None
    return attempt if attempt.job_id == job.job_id else None


def _recorded(attempt: Any) -> dict[str, str]:
    """The fields of a well-formed instance reference, else nothing."""
    ref = str(getattr(attempt, "backend_ref", "") or "")
    if not ref.startswith(_REF_PREFIX) or "degraded=" in ref or "error=" in ref:
        return {}
    return parse_backend_ref(ref)


def _address(fields: dict[str, str]) -> str:
    address = fields.get("instance", "")
    return address if _ADDRESS.fullmatch(address) else ""


def _text(value: Any) -> str:
    return str(value or "")


def _waiting(job: Any) -> Instance:
    """An instance whose job has no attempt yet."""
    spec = job.spec or {}
    return Instance(
        instance_id=job.job_id,
        server_id=_text(spec.get("server_id")),
        server=_text(spec.get("server_name")),
        state=job.status.value if job.status in _RESTARTABLE else "starting",
    )


def _instance(job: Any, attempt: Any | None) -> Instance:
    waiting = _waiting(job)
    if attempt is None:
        return waiting
    fields = _recorded(attempt)
    running = job.status == JobStatus.RUNNING and attempt.status in _LAUNCHED
    return replace(
        waiting,
        server_id=fields.get("id") or waiting.server_id,
        state="running" if running else waiting.state,
        attempt=attempt.attempt_no,
        started_at=attempt.started_at,
        last_check=scrub(_text(attempt.status_detail)),
        attempt_id=attempt.attempt_id,
        address=_address(fields) if running else "",
    )


def _jobs(store: Any, project: str, statuses: tuple[JobStatus, ...]) -> list[Any]:
    found: list[Any] = []
    for status in statuses:
        found += store.list_jobs(
            project_id=project,
            status=status,
            job_type=JobType.MCP_SERVER,
            limit=LIST_LIMIT,
        )
    return [job for job in found if _own(store, job, project)]


def _terminal_jobs(store: Any, project: str) -> list[Any]:
    """Every restartable job, reading each status in bounded store pages."""
    found: list[Any] = []
    for status in _RESTARTABLE:
        offset = 0
        while True:
            page = store.list_jobs(
                project_id=project,
                status=status,
                job_type=JobType.MCP_SERVER,
                limit=_TERMINAL_PAGE_LIMIT,
                offset=offset,
            )
            found.extend(page)
            if len(page) < _TERMINAL_PAGE_LIMIT:
                break
            offset += len(page)
    return [job for job in found if _own(store, job, project)]


def project_instances(
    store: Any, project_id: Any, *, include_terminal: bool = False
) -> list[Instance]:
    """The project's instances at this site, oldest first.

    By default only live instances are returned. ``include_terminal`` adds
    failed and cancelled instances so an authorized caller can restart them.
    """
    project = project_key(project_id)
    if not project:
        return []
    try:
        jobs = _jobs(store, project, (*_WAITING, JobStatus.RUNNING))
        if include_terminal:
            jobs += _terminal_jobs(store, project)
    except Exception as exc:
        raise InstanceLivenessUnavailable("job store read failed") from exc
    jobs.sort(key=lambda job: (job.created_at, job.job_id))
    found = []
    for job in jobs:
        try:
            attempt = _active_attempt(store, job)
        except Exception as exc:
            raise InstanceLivenessUnavailable("job store read failed") from exc
        found.append(_instance(job, attempt))
    return found


def project_instance(store: Any, project_id: Any, instance_id: str) -> Any:
    """The job of one instance of the project; ``project_id`` None: any project
    (an admin). Raises :class:`InstanceNotFound`."""
    try:
        job = store.get_job(instance_id)
    except JobNotFoundError as exc:
        raise InstanceNotFound(instance_id) from exc
    project = project_key(job.project_id) if project_id is None else project_id
    if not project or not _own(store, job, project_key(project)):
        raise InstanceNotFound(instance_id)
    return job


def restart_instance(store: Any, project_id: Any, instance_id: str) -> Instance:
    """Requeue one failed or cancelled instance of the caller's project.

    The job store owns retry and attempt accounting. Active instances are not
    cancelled here: their cancellation and container teardown are separate.
    """
    job = project_instance(store, project_id, instance_id)
    if job.status not in _RESTARTABLE:
        raise InstanceRestartPending(job.status.value)
    try:
        store.retry_job(job.job_id)
    except InvalidTransitionError as exc:
        raise InstanceRestartPending("restart_pending") from exc
    requeued = project_instance(store, project_id, instance_id)
    return _instance(requeued, _active_attempt(store, requeued))


def restart_mcp_instance(store: Any, project_id: Any, instance_id: str) -> Instance:
    """Atomically requeue one authorized MCP instance, whatever its state.

    Resolution happens before the store operation so a foreign, non-MCP or
    other-site job is indistinguishable from an unknown instance. The store
    owns the state transition, including the idempotent already-queued case.
    """
    job = project_instance(store, project_id, instance_id)
    try:
        store.restart_mcp_job(job.job_id)
    except JobNotFoundError as exc:
        raise InstanceNotFound(instance_id) from exc
    requeued = project_instance(store, project_id, instance_id)
    return _instance(requeued, _active_attempt(store, requeued))


def live_instance(store: Any, project_id: Any, server_id: str) -> Instance:
    """The project's running instance of ``server_id`` with a recorded address.

    Raises :class:`InstanceNotRunning`. The oldest one answers when a project
    started the same server twice."""
    project = project_key(project_id)
    if not project or not server_id:
        raise InstanceNotRunning("no_instance")
    try:
        jobs = _jobs(store, project, (JobStatus.RUNNING,))
    except Exception as exc:
        raise InstanceLivenessUnavailable("job store read failed") from exc
    jobs.sort(key=lambda job: (job.created_at, job.job_id))
    for job in jobs:
        try:
            attempt = _active_attempt(store, job)
        except Exception as exc:
            raise InstanceLivenessUnavailable("job store read failed") from exc
        found = _instance(job, attempt)
        if found.server_id == server_id and found.address:
            return found
    raise InstanceNotRunning("no_instance")


def still_live(store: Any, instance: Instance) -> bool:
    """True while the job store still names this attempt, at this address, as
    the running job's active one. An unreadable store is not an ended attempt."""
    try:
        job = store.get_job(instance.instance_id)
    except JobNotFoundError:
        return False
    except Exception as exc:
        raise InstanceLivenessUnavailable("job store read failed") from exc
    if job.status != JobStatus.RUNNING or job.active_attempt_id != instance.attempt_id:
        return False
    try:
        attempt = _active_attempt(store, job)
    except Exception as exc:
        raise InstanceLivenessUnavailable("job store read failed") from exc
    now = _instance(job, attempt)
    return bool(now.address) and now.address == instance.address


def confirm(store: Any, runtime: Any, instance: Instance) -> None:
    """Refuse unless the attempt is still live and podman runs its container
    at the recorded address. Blocking (podman): call it off the event loop."""
    if not still_live(store, instance):
        raise InstanceNotRunning("attempt_ended")
    state = runtime.mcp_state(instance.instance_id, instance.attempt_id)
    if state.status != "running":
        raise InstanceNotRunning("container_not_running")
    if state.address != instance.address:
        raise InstanceNotRunning("address_changed")


def instance_runtime() -> Any:
    """The front's container runtime, as ``jobs.mcp_executor.front_executor``
    builds it (same session root)."""
    root = os.environ.get("UMRS_VENUE_SESSION_ROOT", "").strip()
    return InlineMcpRuntime(session_root=Path(root) if root else SESSION_DIR_ROOT)


__all__ = [
    "Instance",
    "InstanceLivenessUnavailable",
    "InstanceNotFound",
    "InstanceNotRunning",
    "InstanceRestartPending",
    "confirm",
    "instance_runtime",
    "live_instance",
    "project_instance",
    "project_instances",
    "restart_instance",
    "restart_mcp_instance",
    "scrub",
    "still_live",
]
