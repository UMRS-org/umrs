"""Frontend-venue sessions on agent hosts (ADR-098 D-3, slice SH-H3c).

A session that placement put on an agent host is never provisioned by this
process. The session job *offers* its sandbox to that host
(``umrs.hosts.work.HostWork.offer``); the host claims, starts, reports and
confirms a stop on its own. This module is the session's side of that: it
offers, it orders a stop, and it projects the assignment's state onto the
``companion_venue_sessions`` row::

    assignment                      session row
    offered | claimed               provisioning
    running                         running        (the lease the host got)
    stopping                        unchanged, reason "stopping: <why>"
    ended  host_lost: …             host_lost
    ended  offer_expired            failed         audit cause provision_failed
    ended  start_timeout            failed         audit cause provision_failed
    ended  lease_lost               failed         audit cause provision_failed
    ended  report_timeout           host_lost      audit cause host_lost
    ended  host: <reason>           failed         audit cause exit
    ended  withdrawn | stopped | stop_timeout
                                    stopped (failed when the worker exited),
                                    audit cause = who ordered the stop

A stop is an order, not a fact: the row turns ``stopped`` only once the host
confirmed it or the assignment ended some other way. Until then the row keeps
its sandbox (no second start, its subnet stays taken) and the lease is
already revoked.

The row is settled wherever it is read with an intent: the job's status
check, the owner's status and stop, and the next start. Every change is a
compare-and-set on the row's live states, so two settlers write one end and
one audit row.

Off unless the site enables agent hosts (``UMRS_HOST_AGENT_API_ENABLED``,
owner: session hosts, ADR-098; it ends with that flag): :func:`build_host_work`
then answers None and nothing here is built.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from umrs.hosts.runtime import SandboxConfig
from umrs.venues.session_audit import audit_session_stop

from umrs_r4.trust.chat_turn_questions import cancel_session_questions
from umrs_r4.venues.frontend_podman import r4_worker_spec
from umrs_r4.venues.venue_sessions import (
    DRAIN_STATES,
    VenueSessionRow,
    project_session_state,
)

logger = logging.getLogger(__name__)

#: Prefix of a row's reason while its host has not confirmed a stop.
STOPPING = "stopping: "
#: Who may order a stop; the word is the assignment's stop reason (what the
#: host is told) and the audit row's cause.
STOP_CAUSES = ("owner", "admin", "idle", "lease_end", "exit", "done", "cancel")
#: Stop causes after which the session failed (the others stopped it).
_FAILED_CAUSES = ("exit",)

#: Ends the server gave by name: (row state, reason text, audit cause). A
#: running sandbox its host stopped reporting on is lost like one on a host
#: that went down: nobody knows what it does, and its lease is revoked.
_ENDS_BY_NAME = {
    "offer_expired": (
        "failed",
        "host {host} did not claim the session (offer_expired)",
        "provision_failed",
    ),
    "start_timeout": (
        "failed",
        "host {host} did not start the session (start_timeout)",
        "provision_failed",
    ),
    "lease_lost": (
        "failed",
        "host {host} did not start the session before its lease ended (lease_lost)",
        "provision_failed",
    ),
    "report_timeout": (
        "host_lost",
        "host {host} stopped reporting on the session (report_timeout)",
        "host_lost",
    ),
}
_PROJECTED = {"stopped": "stopped", "failed": "error", "host_lost": "error"}


@dataclass(frozen=True)
class SessionEnd:
    """How an ended assignment ends its session row."""

    state: str
    reason: str
    cause: str


def _stop_detail(row: VenueSessionRow, fallback: str) -> str:
    """Why the stop was ordered: the row kept it while the host confirmed."""
    if row.reason.startswith(STOPPING):
        return row.reason[len(STOPPING) :]
    return fallback


def _stop_cause(item: Any) -> str:
    """Who ordered the stop: the order's reason word (an offer that was
    withdrawn keeps it in its end reason only)."""
    word = item.stop_reason or item.end_reason.partition(": ")[2]
    return word if word in STOP_CAUSES else "cancel"


def _stopped_end(item: Any, row: VenueSessionRow) -> SessionEnd:
    cause = _stop_cause(item)
    detail = _stop_detail(row, item.end_reason)
    if item.end_reason == "stop_timeout":
        detail = f"{detail} (stop_timeout: host {item.host_id} did not confirm)"
    state = "failed" if cause in _FAILED_CAUSES else "stopped"
    return SessionEnd(state, detail, cause)


def session_end(item: Any, row: VenueSessionRow) -> SessionEnd:
    """The row's end for an ended assignment (the module table)."""
    reason = item.end_reason
    if reason.startswith("host_lost"):
        return SessionEnd("host_lost", reason, "host_lost")
    if reason in _ENDS_BY_NAME:
        state, text, cause = _ENDS_BY_NAME[reason]
        return SessionEnd(state, text.format(host=item.host_id), cause)
    if reason.startswith("host: "):
        text = f"host {item.host_id} ended the session: {reason[6:]}"
        return SessionEnd("failed", text, "exit")
    return _stopped_end(item, row)


class AgentSessions:
    """This site's sessions on agent hosts: offer, follow, stop."""

    def __init__(self, work: Any, store: Any, pool: Any, *, questions_factory: Any = None) -> None:
        self.work = work
        self.store = store
        self.pool = pool
        self.questions_factory = questions_factory

    # ── offering ──────────────────────────────────────────────────────

    def offer(self, host_id: str, cfg: SandboxConfig, job_id: str) -> Any:
        """Offer ``cfg`` to ``host_id`` with the r4 worker spec the inline
        runtime would run; ``umrs.hosts.work.WorkRefused`` by name."""
        return self.work.offer(host_id, cfg, r4_worker_spec(cfg), job_id=job_id)

    def withdraw(self, session_id: str) -> None:
        """Take back an offer whose session ended while it was made."""
        self.work.request_stop(session_id, "cancel")

    def assignment(self, row: VenueSessionRow) -> Any:
        """The assignment of this start of the session (its job's), or None:
        an earlier start's assignment says nothing about this one."""
        item = self.work.latest_for_session(row.session_id)
        if item is None or item.job_id != row.job_id:
            return None
        return item

    def holds(self, row: VenueSessionRow) -> bool:
        """True while this start's assignment has not ended."""
        item = self.assignment(row)
        return item is not None and item.live

    # ── following ─────────────────────────────────────────────────────

    def settle(self, row: VenueSessionRow, *, actor: str = "monitor") -> VenueSessionRow:
        """Project the assignment's state onto a live row; the row as it is
        afterwards."""
        if not (row.on_agent_host and row.holds_sandbox):
            return row
        item = self.assignment(row)
        if item is None:
            return row
        if item.live:
            return self._follow_live(row, item)
        return self._end(row, session_end(item, row), actor)

    def _follow_live(self, row: VenueSessionRow, item: Any) -> VenueSessionRow:
        if item.state != "running" or row.state != "provisioning":
            return row
        started = self.store.change_if(
            row.session_id, ("provisioning",), state="running", lease_id=item.lease_id
        )
        if started is None:
            return self.store.get(row.session_id) or row
        project_session_state(self.pool, row.user_id, row.session_id, "ongoing")
        logger.info(
            "session %s running on host %s (assignment %s)",
            row.session_id,
            item.host_id,
            item.assignment_id,
        )
        return started

    def _end(self, row: VenueSessionRow, end: SessionEnd, actor: str) -> VenueSessionRow:
        """Write the end once (compare-and-set), then what every end does."""
        ended = self.store.change_if(
            row.session_id, DRAIN_STATES, state=end.state, reason=end.reason[:400]
        )
        if ended is None:
            return self.store.get(row.session_id) or row
        project_session_state(self.pool, row.user_id, row.session_id, _PROJECTED[end.state])
        cancel_session_questions(
            self.pool,
            session_id=row.session_id,
            user_id=row.user_id,
            factory=self.questions_factory,
        )
        audit_session_stop(
            cause=end.cause,
            actor=actor,
            session_id=row.session_id,
            owner=row.user_id,
            detail=end.reason[:400],
            job_id=row.job_id,
        )
        return ended

    # ── stopping ──────────────────────────────────────────────────────

    def request_stop(
        self, row: VenueSessionRow, *, cause: str, detail: str, actor: str = "monitor"
    ) -> VenueSessionRow:
        """Order the session's sandbox stopped; the row afterwards.

        The lease is revoked at once. The row ends here only when nothing is
        left on the host: the offer was never made or never claimed, or the
        assignment had ended. Otherwise it keeps its state with the reason
        ``stopping: <detail>`` until the host confirms (:meth:`settle`)."""
        if cause not in STOP_CAUSES:
            raise ValueError(f"unknown stop cause {cause!r}")
        pending = self.work.request_stop(row.session_id, cause)
        # After the order: a row that says "stopping" always has one behind it.
        noted = self.store.change_if(row.session_id, DRAIN_STATES, reason=STOPPING + detail[:380])
        current = noted or self.store.get(row.session_id) or row
        if pending is not None and pending.live:
            return current
        if self.assignment(current) is None:  # never offered: nothing to confirm
            state = "failed" if cause in _FAILED_CAUSES else "stopped"
            return self._end(current, SessionEnd(state, detail, cause), actor)
        return self.settle(current, actor=actor)


def build_host_work(pool: Any, broker: Any, site: str | None = None) -> Any:
    """This site's ``HostWork`` for the session service and the session job
    lane, or None: no database, the hosts registry switched off, or agent
    hosts not enabled (the default). None keeps every session inline.
    ``site=None`` is this process's site, as the host routes read it."""
    if pool is None:
        return None
    from umrs.hosts.janitor import hosts_enabled
    from umrs.shared.feature_flags import is_enabled

    if not (is_enabled("UMRS_HOST_AGENT_API_ENABLED") and hosts_enabled()):
        return None
    from umrs.hosts import HostRegistry
    from umrs.hosts.work import HostWork

    return HostWork(pool, registry=HostRegistry(pool, venue=site), broker=broker)


def stop_pending(row: Any) -> bool:
    """True while the row's host has been ordered to stop and has not
    confirmed: the session is ending, and no other verb may change it."""
    return bool(row.on_agent_host and row.reason.startswith(STOPPING))


def settle_row(agent: AgentSessions | None, row: Any, *, actor: str = "monitor") -> Any:
    """``agent.settle(row)``, or the row itself where agent hosts are off."""
    if agent is None or row is None:
        return row
    return agent.settle(row, actor=actor)


__all__ = [
    "STOPPING",
    "STOP_CAUSES",
    "AgentSessions",
    "SessionEnd",
    "build_host_work",
    "session_end",
    "settle_row",
    "stop_pending",
]
