"""The ``frontend_session`` job of a session on an agent host (ADR-098 D-3).

``FrontendSessionBackend`` provisions a session on this process's own host.
For a session placement put on another host it calls here instead: the job
offers the sandbox to that host and then follows the assignment
(``umrs_r4.venues.agent_sessions``). Nothing in this module reaches the
inline runtime: a host that cannot take the session fails it by name.

    submit  -> offer (the ``SandboxConfig`` the inline path would provision);
               refused (host no longer an active agent host, a value shaped
               like a credential, agent hosts disabled) -> the row fails
    check   -> the row follows the assignment; the inline rules (lease
               ended, idle, worker exited, plan run done) order a stop
    cancel  -> a stop order
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, NoReturn

from umrs.hosts.runtime import INLINE_HOST_ID
from umrs.hosts.work import WorkRefused
from umrs.venues.session_audit import audit_session_stop

from umrs_r4.venues.agent_sessions import STOPPING
from umrs_r4.venues.venue_sessions import project_session_state

logger = logging.getLogger(__name__)

REF_PREFIX = "frontend_session|"


def spec_host(spec: Any) -> str:
    """The agent host a session job's spec names; "" = this process's own
    host (also a spec from before placement wrote one)."""
    host = str(spec.get("host_id") or "").strip() if isinstance(spec, dict) else ""
    return "" if host == INLINE_HOST_ID else host


def _reserved(store: Any, sid: str, job_id: str, host_id: str) -> Any:
    """The row the start reserved for this job on this host. Anything else
    (stopped or lost while the job was queued, another start's row) is not
    this job's to offer, and is left as it is."""
    row = store.get(sid)
    waiting = row is not None and (row.job_id, row.state) == (job_id, "provisioning")
    if not waiting or row.host_id != host_id:
        raise RuntimeError(
            f"frontend_session not offered: session {sid!r} is no longer "
            f"waiting for host {host_id!r}"
        )
    return row


def _fail(backend: Any, row: Any, reason: str) -> NoReturn:
    """The session does not start: by name, and never on another host."""
    text = f"not placed on host {row.host_id}: {reason}"[:400]
    failed = backend.store.change_if(row.session_id, ("provisioning",), state="failed", reason=text)
    if failed is not None:
        project_session_state(backend.pool, row.user_id, row.session_id, "error")
        audit_session_stop(
            cause="provision_failed",
            actor="provisioner",
            session_id=row.session_id,
            owner=row.user_id,
            detail=text,
            job_id=row.job_id,
        )
    raise RuntimeError(f"frontend_session {text}")


def offer_to_host(backend: Any, job_id: str, spec: dict[str, Any], host_id: str) -> str:
    """Offer the session's sandbox to ``host_id``; the attempt's reference."""
    sid = spec["session_id"]
    row = _reserved(backend.store, sid, job_id, host_id)
    if backend.agent is None:
        _fail(backend, row, "agent hosts are not enabled on this server")
    cfg = backend.sandbox_config(spec, row.subnet)
    try:
        item = backend.agent.offer(host_id, cfg, job_id)
    except WorkRefused as exc:
        _fail(backend, row, f"{exc.code}: {exc}")
    after = backend.store.get(sid)
    if after is None or (after.job_id, after.state) != (job_id, "provisioning"):
        backend.agent.withdraw(sid)  # stopped while the offer was made
        raise RuntimeError(f"frontend_session withdrawn: session {sid!r} ended")
    logger.info("frontend_session offered: job=%s session=%s host=%s", job_id, sid, host_id)
    return f"{REF_PREFIX}session_id={sid}|assignment_id={item.assignment_id}"


def _stop_order(
    backend: Any, row: Any, idle_seconds: int, is_idle: Callable[[Any, int], bool]
) -> tuple[str, str] | None:
    """``(cause, detail)`` when a running session must end, in the order the
    inline check applies its rules; None while it may run."""
    from umrs_r4.jobs.frontend_session_backend import WORKER_DONE_PHASE

    lease = backend.broker.get_lease(row.lease_id) if row.lease_id else None
    if lease is None or not lease.is_valid:
        return "lease_end", "lease expired or revoked"
    if is_idle(lease, idle_seconds):
        return "idle", f"idle beyond {idle_seconds}s"
    ends = {
        "exited": ("exit", "worker exited"),
        WORKER_DONE_PHASE: ("done", "plan run finished"),
    }
    end = ends.get(str(row.runtime.get("phase") or ""))
    if end is None:
        return None
    return end[0], str(row.runtime.get("detail") or end[1])


def check_on_host(
    backend: Any, row: Any, idle_seconds: int, is_idle: Callable[[Any, int], bool]
) -> Any:
    """One monitor pass over a settled, live row on an agent host; the row
    afterwards. A row still starting, or waiting for its host to confirm a
    stop, is left to the assignment."""
    waiting = row.state == "provisioning" or row.reason.startswith(STOPPING)
    if backend.agent is None or waiting:
        return row
    order = _stop_order(backend, row, idle_seconds, is_idle)
    if order is None:
        return row
    return backend.agent.request_stop(row, cause=order[0], detail=order[1])


def stop_on_host(backend: Any, row: Any, *, cause: str, detail: str) -> Any:
    """Order a session on an agent host stopped (the cancel bus)."""
    if backend.agent is None:
        logger.warning(
            "session %s is on host %s and agent hosts are not enabled here: it is not stopped",
            row.session_id,
            row.host_id,
        )
        return row
    return backend.agent.request_stop(row, cause=cause, detail=detail)


__all__ = ["check_on_host", "offer_to_host", "spec_host", "stop_on_host"]
