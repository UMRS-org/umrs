"""Work for agent hosts: offer, claim, report, stop (ADR-098 D-3, SH-H3b).

An agent host never gets a connection from the server. The server *offers* a
sandbox to the host placement chose; the host pulls it (``claim``), reports on
it and confirms a stop. One row of ``host_assignments`` per sandbox::

    offered ──claim──▶ claimed ──report started──▶ running
    claimed | running ──request_stop──▶ stopping
    claimed | running | stopping ──report ended──▶ ended
    stopping ──ack-stop──▶ ended                       "stopped: <reason>"
    offered ──request_stop──▶ ended                    "withdrawn: <reason>"
    offered,  not claimed within ``offer_s``  ──▶ ended   "offer_expired"
    claimed,  not started within ``start_s``  ──▶ ended   "start_timeout"
    running,  no report within ``report_s``   ──▶ ended   "report_timeout"
    stopping, not confirmed within ``start_s`` ──▶ ended  "stop_timeout"
    anything live on a host that turned down  ──▶ ended   "host_lost: …"

``ended`` is final and keeps its first reason. A report or a confirmation on
an ended assignment changes nothing and answers ``ended``, so a host whose
answer was lost may send it again (with a fresh token).

What an assignment carries is what the inline runtime would have been given:
the ``SandboxConfig`` fields and the extension's ``WorkerSpec``. Both are
references. :func:`offer` refuses a document in which any text looks like a
credential, so a caller's mistake cannot reach a host. The worker's lease is
issued at the claim, bound to the claiming host (D-6), and its token is in
the claim's answer only: it is not stored.

A claim hands out at most one assignment under the lock of the host's row:
only an ``active`` host claims; a draining, down or unknown one is refused by
name. A host that holds a ``claimed`` assignment whose start it never
reported is handed that assignment again, not a second one: the answer may
have been lost. The lease is the same; its token cannot be read back, so it
is replaced and the token of the lost answer opens nothing more. Otherwise
the host gets its oldest offer. So a host reports ``started`` (or ``ended``)
before it claims again. Every claim answer also names the assignments the
server holds for the host (``live``), so a host can end a sandbox the server
no longer knows. Every query is scoped to this site.

Core: nothing here imports an extension (ADR-117 D-3). The caller that offers
work (the session service of an extension) and the agent process are not in
this module.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field, fields, replace
from typing import Any

from umrs.hosts.janitor import down_after_seconds, heartbeat_seconds
from umrs.hosts.mcp_launch import McpInstanceConfig
from umrs.hosts.registry import HostRegistry
from umrs.hosts.runtime import SandboxConfig, WorkerSpec
from umrs.hosts.work_store import Assignment, HostFacts, MemoryWork, PgWork
from umrs.venues.session_audit import audit_venue

logger = logging.getLogger(__name__)

#: How often a host with nothing to do asks again.
CLAIM_POLL_SECONDS = 5.0
#: A claimed sandbox has this many heartbeat periods to report ``started``,
#: and a stop order as many to be confirmed.
START_BEATS = 20
#: A running sandbox is reported on twice per heartbeat period. After this
#: many periods without a report (and never less than twice the time after
#: which a silent host is down) the assignment ends ``report_timeout``.
REPORT_BEATS = 6
#: What a host holds: the states its claim answer lists as ``live``.
HELD_STATES = ("claimed", "running", "stopping")
MAX_DOCUMENT_BYTES = 64 * 1024
MAX_REASON = 200
REPORT_EVENTS = ("started", "heartbeat", "ended")
WORK_ACTOR = "hosts-work"

# Refusals a route answers by name (``hosts.<code>``).
HOST_NOT_REGISTERED = "not_registered"
HOST_DRAINING = "host_draining"
HOST_DOWN = "host_down"
NOT_FOUND = "assignment_not_found"
CONFLICT = "assignment_conflict"
STOP_NOT_REQUESTED = "stop_not_requested"

_CLAIM_REFUSALS = {"draining": HOST_DRAINING, "down": HOST_DOWN}

#: Text that has the shape of a credential. An assignment holds references.
_SECRET_SHAPES = tuple(
    re.compile(pattern)
    for pattern in (
        r"eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}",  # a JWT
        r"(?i)\bbearer\s+\S",
        r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",  # an object store access key
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"umrs-host\.v1\.|umrs-enroll-",
        r"://[^/\s:@]+:[^/\s@]+@",  # a password in a URL
    )
)


class WorkRefused(ValueError):
    """An offer that was not accepted; ``code`` is the reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Outcome:
    """What a host's report or confirmation did: a refusal or the row."""

    refusal: str = ""
    assignment: Assignment | None = None


@dataclass
class Claim:
    """A claim's answer. ``token`` is the worker's lease token: it exists
    here and in the HTTP answer only, and is left out of ``repr``."""

    refusal: str = ""
    assignment: Assignment | None = None
    token: str = field(default="", repr=False)
    lease: Any = None
    stops: list[Assignment] = field(default_factory=list)
    #: Ids of every assignment the host holds after this claim.
    live: list[str] = field(default_factory=list)


# ── documents ─────────────────────────────────────────────────────────────


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def sandbox_document(cfg: SandboxConfig) -> dict[str, Any]:
    """The core ``SandboxConfig`` fields of ``cfg`` as JSON (a subclass's
    own fields belong to the ``WorkerSpec``)."""
    return {f.name: _plain(getattr(cfg, f.name)) for f in fields(SandboxConfig)}


def worker_document(spec: WorkerSpec) -> dict[str, Any]:
    return {
        "image": spec.image,
        "command": list(spec.command),
        "env": [[str(k), str(v)] for k, v in spec.env],
        "rail_path": spec.rail_path,
    }


def mcp_document(cfg: McpInstanceConfig) -> dict[str, Any]:
    """The validated MCP instance reference, with credential key names only."""
    return {f.name: _plain(getattr(cfg, f.name)) for f in fields(McpInstanceConfig)}


def _texts(value: Any) -> list[str]:
    """Every string in a JSON value, keys included."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for k, v in value.items() for t in (str(k), *_texts(v))]
    if isinstance(value, list):
        return [t for item in value for t in _texts(item)]
    return []


def looks_like_secret(document: Any) -> bool:
    return any(shape.search(t) for t in _texts(document) for shape in _SECRET_SHAPES)


def _check_documents(sandbox: dict[str, Any], worker: dict[str, Any]) -> None:
    if looks_like_secret(sandbox) or looks_like_secret(worker):
        raise WorkRefused(
            "assignment_carries_secret",
            "an assignment holds references only: a value in it has the shape "
            "of a credential",
        )
    if len(json.dumps([sandbox, worker])) > MAX_DOCUMENT_BYTES:
        raise WorkRefused("assignment_too_large", "the assignment is too large")


def _offer_refusal(host: HostFacts | None, host_id: str, role: str) -> str:
    """Why ``host`` gets no offer ("" = it does), read under the row's lock:
    what placement saw may have changed since."""
    if host is None:
        return f"host {host_id!r} is not registered"
    if host.state != "active":
        return f"host {host_id!r} is {host.state}"
    if host.launch_mode != "agent":
        return f"host {host_id!r} is not an agent host"
    return "" if role in host.roles else f"host {host_id!r} has no {role} role"


# ── transitions ───────────────────────────────────────────────────────────


def _after_report(item: Assignment, event: str) -> tuple[str, tuple[str, ...]] | None:
    """(next state, columns to stamp) of a host's report; None = refused."""
    if item.state == "offered":
        return None  # never claimed: the host cannot know it
    if item.state == "ended":
        return "ended", ()
    if event == "ended":
        return "ended", ("reported_at", "ended_at")
    if event == "started" and item.state == "claimed":
        return "running", ("started_at", "reported_at")
    return item.state, ("reported_at",)


def assignment_view(item: Assignment) -> dict[str, Any]:
    """What a host is told about an assignment it holds. No lease, no owner."""
    return {
        "assignment_id": item.assignment_id,
        "session_id": item.session_id,
        "state": item.state,
        "stop_requested": item.state in ("stopping", "ended"),
        "stop_reason": item.stop_reason,
        "end_reason": item.end_reason,
    }


class HostWork:
    """This site's assignments: offered by the server, pulled by hosts."""

    def __init__(
        self,
        pool: Any | None = None,
        *,
        registry: HostRegistry,
        broker: Any,
        offer_s: float | None = None,
        start_s: float | None = None,
        report_s: float | None = None,
    ) -> None:
        self._backend: Any = PgWork(pool) if pool is not None else MemoryWork(registry)
        self.venue = registry.venue
        self.broker = broker
        beat = heartbeat_seconds()
        self.offer_s = offer_s if offer_s is not None else down_after_seconds(beat)
        self.start_s = start_s if start_s is not None else START_BEATS * beat
        silent = max(REPORT_BEATS * beat, 2 * down_after_seconds(beat))
        self.report_s = report_s if report_s is not None else silent

    # ── the server's side ─────────────────────────────────────────────

    def offer(
        self,
        host_id: str,
        cfg: SandboxConfig,
        worker: WorkerSpec,
        *,
        job_id: str = "",
        role: str = "session",
    ) -> Assignment:
        """Place ``cfg`` on ``host_id``, or :class:`WorkRefused`.

        ``host_unavailable`` when the host is no longer an active agent host
        with the role; ``session_assigned`` when the session already has an
        assignment that has not ended. Never another host."""
        sandbox, spec = sandbox_document(cfg), worker_document(worker)
        _check_documents(sandbox, spec)
        item = Assignment(
            assignment_id=f"asg-{uuid.uuid4().hex}",
            venue=self.venue,
            host_id=host_id,
            session_id=cfg.session_id,
            role=role,
            job_id=job_id,
            owner=cfg.owner,
            project=cfg.project,
            sandbox=sandbox,
            worker=spec,
        )
        with self._backend.tx() as tx:
            why = _offer_refusal(
                self._backend.host(tx, self.venue, host_id), host_id, role
            )
            if why:
                raise WorkRefused("host_unavailable", why)
            if not self._backend.insert(tx, item):
                raise WorkRefused(
                    "session_assigned",
                    f"session {cfg.session_id!r} is assigned already",
                )
        self._audit("host.offer", item)
        return self.get(item.assignment_id) or item

    def offer_mcp(
        self,
        host_id: str,
        cfg: McpInstanceConfig,
        *,
        job_id: str = "",
        project: str = "",
    ) -> Assignment:
        """Offer an already validated MCP instance to exactly ``host_id``."""
        document = mcp_document(cfg)
        _check_documents({}, document)
        durable_job_id = job_id or cfg.instance_id
        item = Assignment(
            assignment_id=f"asg-{uuid.uuid4().hex}",
            venue=self.venue,
            host_id=host_id,
            session_id=cfg.instance_id,
            role="mcp",
            job_id=durable_job_id,
            project=project,
            worker=document,
        )
        with self._backend.tx() as tx:
            why = _offer_refusal(
                self._backend.host(tx, self.venue, host_id), host_id, "mcp"
            )
            if why:
                raise WorkRefused("host_unavailable", why)
            if not self._backend.insert(tx, item):
                raise WorkRefused(
                    "session_assigned",
                    f"MCP instance {cfg.instance_id!r} is assigned already",
                )
        self._audit("host.offer", item)
        return self.get(item.assignment_id) or item

    def request_stop(self, session_id: str, reason: str = "") -> Assignment | None:
        """Order the session's sandbox stopped and revoke its lease at once.

        An offer nobody claimed is withdrawn; a claimed or running one turns
        ``stopping`` until the host confirms. None when the session has no
        live assignment."""
        why = (reason or "stopped")[:MAX_REASON]
        with self._backend.tx() as tx:
            item = self._backend.live_session(tx, self.venue, session_id)
            if item is None or item.state == "stopping":
                return item
            if item.state == "offered":
                return self._end(tx, item, f"withdrawn: {why}")
            self._revoke(item)
            stopping = replace(item, state="stopping", stop_reason=why)
            return self._backend.save(tx, stopping, ("stop_requested_at",))

    def get(self, assignment_id: str) -> Assignment | None:
        with self._backend.tx() as tx:
            return self._backend.one(tx, self.venue, assignment_id)

    def for_session(self, session_id: str) -> Assignment | None:
        """The session's assignment that has not ended, if any."""
        with self._backend.tx() as tx:
            return self._backend.live_session(tx, self.venue, session_id)

    def latest_for_session(self, session_id: str) -> Assignment | None:
        """The session's newest assignment, ended or not: what a caller that
        follows a session reads once the assignment is no longer live."""
        with self._backend.tx() as tx:
            return self._backend.latest_session(tx, self.venue, session_id)

    def mcp_assignment(
        self, job_id: str, project: str, host_id: str
    ) -> Assignment | None:
        """Return the newest matching MCP assignment, including its state.

        The read is scoped to this venue and the supplied job, project and
        host. Historical rows are ordered by ``offered_at`` (the assignment's
        creation timestamp), so a restarted instance has one deterministic
        answer; no claim, lock or other write is performed.
        """
        with self._backend.tx() as tx:
            return self._backend.mcp_assignment(
                tx, self.venue, job_id, project, host_id
            )

    def live_on_host(self, host_id: str) -> list[Assignment]:
        with self._backend.tx() as tx:
            return self._live(tx, host_id)

    def lose_host(self, host_id: str, reason: str) -> list[Assignment]:
        """End everything live on a host that is down; leases are revoked."""
        with self._backend.tx() as tx:
            return [self._end(tx, item, reason) for item in self._live(tx, host_id)]

    def expire(self) -> list[Assignment]:
        """End offers nobody claimed, claims that never started, running
        sandboxes nobody reports on and stop orders nobody confirmed (see the
        module table). Every end revokes the lease."""
        rules = (
            ("offered", "offered_at", self.offer_s, "offer_expired"),
            ("claimed", "claimed_at", self.start_s, "start_timeout"),
            ("running", "reported_at", self.report_s, "report_timeout"),
            ("stopping", "stop_requested_at", self.start_s, "stop_timeout"),
        )
        ended: list[Assignment] = []
        with self._backend.tx() as tx:
            for state, stamp, seconds, reason in rules:
                stale = self._backend.older(tx, self.venue, state, stamp, seconds)
                ended += [self._end(tx, item, reason) for item in stale]
        return ended

    # ── the host's side (``cur``: the transaction that spent its token) ──

    def claim(self, host_id: str, cur: Any = None) -> Claim:
        """At most one assignment for ``host_id``, its open stop orders and
        the ids of everything it holds."""
        with self._backend.tx(cur) as tx:
            host = self._backend.host(tx, self.venue, host_id)
            if host is None:
                return Claim(refusal=HOST_NOT_REGISTERED)
            if host.state != "active":
                return Claim(refusal=_CLAIM_REFUSALS[host.state])
            stops = self._backend.on_host(tx, self.venue, host_id, ("stopping",))
            claim = self._hand_again(tx, host_id, stops) or self._next(
                tx, host_id, stops
            )
            held = self._backend.on_host(tx, self.venue, host_id, HELD_STATES)
            claim.live = [item.assignment_id for item in held]
            return claim

    def report(
        self,
        host_id: str,
        assignment_id: str,
        event: str,
        reason: str = "",
        cur: Any = None,
    ) -> Outcome:
        """A host's ``started``, ``heartbeat`` or ``ended`` on its assignment."""
        with self._backend.tx(cur) as tx:
            item = self._own(tx, host_id, assignment_id)
            if item is None:
                return Outcome(refusal=NOT_FOUND)
            step = _after_report(item, event)
            if step is None:
                return Outcome(refusal=CONFLICT)
            state, stamps = step
            if state == "ended" and item.live:
                why = (reason or "ended")[:MAX_REASON]
                return Outcome(assignment=self._end(tx, item, f"host: {why}"))
            return Outcome(
                assignment=self._backend.save(tx, replace(item, state=state), stamps)
            )

    def ack_stop(self, host_id: str, assignment_id: str, cur: Any = None) -> Outcome:
        """The host tore the sandbox down after a stop order."""
        with self._backend.tx(cur) as tx:
            item = self._own(tx, host_id, assignment_id)
            if item is None:
                return Outcome(refusal=NOT_FOUND)
            if item.state == "ended":
                return Outcome(assignment=item)
            if item.state != "stopping":
                return Outcome(refusal=STOP_NOT_REQUESTED)
            return Outcome(
                assignment=self._end(tx, item, f"stopped: {item.stop_reason}")
            )

    # ── helpers ───────────────────────────────────────────────────────

    def _live(self, tx: Any, host_id: str) -> list[Assignment]:
        states = ("offered", "claimed", "running", "stopping")
        return self._backend.on_host(tx, self.venue, host_id, states)

    def _own(self, tx: Any, host_id: str, assignment_id: str) -> Assignment | None:
        """The assignment when it is this host's; another host's is unknown."""
        item = self._backend.one(tx, self.venue, assignment_id)
        return item if item is not None and item.host_id == host_id else None

    def _next(self, tx: Any, host_id: str, stops: list[Assignment]) -> Claim:
        """The host's oldest offer, handed out; or nothing."""
        offers = self._backend.on_host(tx, self.venue, host_id, ("offered",), 1)
        return self._hand_out(tx, offers[0], stops) if offers else Claim(stops=stops)

    def _hand_again(
        self, tx: Any, host_id: str, stops: list[Assignment]
    ) -> Claim | None:
        """The assignment this host claimed and never reported started,
        with a new token for the same lease; None when it holds none. One
        whose lease is no longer valid ends by name and is not handed out."""
        for item in self._backend.on_host(tx, self.venue, host_id, ("claimed",)):
            rekeyed = self.broker.rekey_lease(item.lease_id, actor=WORK_ACTOR)
            if rekeyed is None:
                self._end(tx, item, "lease_lost")
                continue
            lease, token = rekeyed
            self._audit("lease.rekey", item, lease_id=lease.lease_id)
            return Claim(assignment=item, token=token, lease=lease, stops=stops)
        return None

    def _hand_out(self, tx: Any, item: Assignment, stops: list[Assignment]) -> Claim:
        sandbox = item.sandbox
        if item.role == "mcp":
            lease, token = self.broker.issue_lease(
                item.job_id,
                "mcp-config",
                "mcp",
                host_id=item.host_id,
            )
        else:
            lease, token = self.broker.issue_lease(
                f"session-{item.session_id}",
                "inference-token",
                "inference",
                lease_seconds=int(sandbox["lease_seconds"]),
                owner_id=item.owner,
                session_id=item.session_id,
                source_ids=tuple(sandbox["source_ids"]),
                default_source_id=str(sandbox["default_source_id"]),
                project=item.project,
                max_lifetime_seconds=int(sandbox["max_lifetime_seconds"]),
                host_id=item.host_id,
            )
        claimed = replace(item, state="claimed", lease_id=lease.lease_id)
        saved = self._backend.save(tx, claimed, ("claimed_at",))
        self._audit("lease.issue", saved, lease_id=lease.lease_id)
        return Claim(assignment=saved, token=token, lease=lease, stops=stops)

    def _end(self, tx: Any, item: Assignment, reason: str) -> Assignment:
        self._revoke(item)
        ended = replace(item, state="ended", end_reason=reason[: MAX_REASON + 16])
        saved = self._backend.save(tx, ended, ("ended_at",))
        self._audit("host.assignment_ended", saved, detail=saved.end_reason)
        return saved

    def _revoke(self, item: Assignment) -> None:
        if item.lease_id:
            self.broker.revoke_lease(item.lease_id, actor=WORK_ACTOR)

    def _audit(self, event: str, item: Assignment, **details: Any) -> None:
        audit_venue(
            event,
            actor=f"host:{item.host_id}",
            session_id=item.session_id,
            owner=item.owner,
            project=item.project,
            scope="system",
            assignment_id=item.assignment_id,
            host_id=item.host_id,
            venue=item.venue,
            **details,
        )


__all__ = [
    "CLAIM_POLL_SECONDS",
    "HELD_STATES",
    "MAX_REASON",
    "REPORT_BEATS",
    "REPORT_EVENTS",
    "Assignment",
    "Claim",
    "HostWork",
    "Outcome",
    "WorkRefused",
    "assignment_view",
    "looks_like_secret",
    "mcp_document",
    "sandbox_document",
    "worker_document",
]
