"""The agent's state machine: heartbeat, claim, report, stop, back off.

One thread, one :meth:`Agent.tick` at a time. A tick does what is due and
returns; :meth:`Agent.run` sleeps between ticks. Each sandbox the host holds
is a :class:`Tracked` in one of three phases::

    running   report ``started`` once, then ``heartbeat``; watch the container
    stopping  tear the sandbox down (tried again until nothing is left)
    ended     tell the server: ``ack-stop`` for a stop it ordered, ``ended``
              with a reason for an end of the host's own, nothing when the
              server no longer knows the assignment

What is owed to the server stays in the phase until the server has it, so a
server that was away gets every report when it is back. While it is away the
agent backs off (:class:`Backoff`: doubling, capped, with jitter) and touches
no running sandbox, except that it keeps each sidecar's host token fresh
(``umrs.hosts.agent.relay``).

A claim is the one call that hands out a lease token, so the agent claims
only when it owes no first report: an assignment whose ``started`` did not
reach the server is still ``claimed`` there, and the next claim would hand
it out again with a new token. A claim answer's ``live`` names every
assignment the server holds for this host: a sandbox that is not in it is
torn down, and an assignment in it that has no sandbox here is reported
ended.

    409 host_draining   no new claims until a heartbeat says the drain is over
    409 host_down       heartbeat first, then claim again
    404 not_registered, 401 host_unenrolled
                        stop every sandbox, exit :data:`EXIT_REMOVED`
    401 host_token_expired | host_token_invalid
                        most often this host's clock: say so, try again
                        every :data:`SKEW_RETRY_SECONDS`
"""

from __future__ import annotations

import logging
import math
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from umrs.hosts.agent.client import (
    AgentError,
    Refusal,
    Removed,
    TokenRefused,
    Unreachable,
)
from umrs.hosts.agent.config import AgentConfig
from umrs.hosts.agent.guard import (
    ASSIGNMENT_ID,
    SESSION_ID,
    Offer,
    OfferRefused,
    assignment_id_of,
    read_offer,
)
from umrs.hosts.agent.mcp_role import McpRole
from umrs.hosts.agent.relay import REFRESH_SECONDS
from umrs.hosts.agent.sandbox import Found, Started
from umrs.hosts.mcp_launch import InlineMcpRuntime

logger = logging.getLogger(__name__)

RUNNING, STOPPING, ENDED = "running", "stopping", "ended"
#: How a torn-down sandbox is closed with the server.
ACK, REPORT, FORGET = "ack", "report", "forget"
EXIT_REMOVED = 3
SKEW_RETRY_SECONDS = 60.0
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_CAP_SECONDS = 60.0
MIN_PAUSE_SECONDS = 0.2
MAX_PAUSE_SECONDS = 5.0
MAX_REASON = 200
MAX_LIVE = 4096
_GONE = ("assignment_not_found", "assignment_conflict")
_NOT_REASON = re.compile(r"[^A-Za-z0-9 ._:/=,()-]")


def reason_text(text: str) -> str:
    """``text`` in the characters the report route takes for a reason."""
    return _NOT_REASON.sub("_", text)[:MAX_REASON]


def _bounded(value: Any, low: float, high: float, default: float) -> float:
    """An interval the server answered, kept where it cannot make the agent
    spin or fall silent."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if math.isnan(value):
        return default
    return min(high, max(low, float(value)))


class Backoff:
    """1, 2, 4 … seconds up to the cap, each shortened by up to half."""

    def __init__(
        self,
        rng: Callable[[], float] = random.random,
        base: float = BACKOFF_BASE_SECONDS,
        cap: float = BACKOFF_CAP_SECONDS,
    ) -> None:
        self._rng = rng
        self._base = base
        self._cap = cap
        self._failures = 0

    def next(self) -> float:
        delay = min(self._cap, self._base * 2 ** min(self._failures, 16))
        self._failures += 1
        return delay * (0.5 + 0.5 * self._rng())

    def reset(self) -> None:
        self._failures = 0


@dataclass
class Tracked:
    """One sandbox of this host and what the server is still owed for it."""

    assignment_id: str
    session_id: str
    phase: str = RUNNING
    started: bool = False
    close: str = REPORT
    reason: str = ""
    report_at: float = 0.0
    retry_at: float = 0.0
    #: When the sidecar's host token is next renewed (0 = at once).
    token_at: float = 0.0
    #: The original claim is needed by the MCP role for teardown; its lease
    #: token must not appear in a tracked-state repr.
    mcp_document: dict[str, Any] | None = field(default=None, repr=False)


def _live_ids(value: Any) -> set[str] | None:
    """The ``live`` list of a claim answer; None when the answer has none
    that can be read (an older server): nothing is then concluded from it."""
    if not isinstance(value, list) or len(value) > MAX_LIVE:
        return None
    if not all(isinstance(v, str) and ASSIGNMENT_ID.fullmatch(v) for v in value):
        return None
    return set(value)


def _after_start(offer: Offer, started: Started, now: float) -> Tracked:
    if started.ok:
        # The start wrote the sidecar's token: the next one is due later.
        return Tracked(
            offer.assignment_id, offer.session_id, token_at=now + REFRESH_SECONDS
        )
    return Tracked(
        offer.assignment_id,
        offer.session_id,
        phase=ENDED if started.clean else STOPPING,
        reason=f"provision_failed: {started.step}",
    )


def _skew_text(exc: TokenRefused) -> str:
    seen = (
        f"the server's clock is {exc.skew:+.0f} s from this host's"
        if exc.skew is not None
        else "the answer carried no date to compare"
    )
    return (
        f"the server refused this host's token ({exc.name}); {seen}. "
        "Check this host's clock first (a token lives 300 s and 30 s of skew "
        "are tolerated), then the site name and the key. "
        f"Next try in {SKEW_RETRY_SECONDS:.0f} s."
    )


class Agent:
    """``api``: :class:`~umrs.hosts.agent.client.HostApi`; ``sandboxes``:
    :class:`~umrs.hosts.agent.sandbox.Sandboxes`. ``clock`` is monotonic."""

    def __init__(
        self,
        config: AgentConfig,
        api: Any,
        sandboxes: Any,
        *,
        mcp_role: Any = None,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self._config = config
        self._api = api
        self._sandboxes = sandboxes
        self._mcp_role = mcp_role
        self._clock = clock
        self._backoff = Backoff(rng)
        self.tracked: dict[str, Tracked] = {}
        self.draining = False
        self.claiming = True
        self.removed = False
        self._recovered = False
        self._offline = False
        self._poll = 5.0
        self._beat_every = 30.0
        self._beat_at = self._claim_at = self._watch_at = self._retry_at = 0.0

    # ── one tick ──────────────────────────────────────────────────────

    def tick(self) -> None:
        now = self._clock()
        if self.removed:
            return
        self._renew_tokens(now)
        if now < self._retry_at:
            return
        try:
            self._round(now)
        except Unreachable as exc:
            delay = self._backoff.next()
            self._retry_at = now + delay
            logger.warning(
                "server not reachable (%s): next try in %.1f s; %d sandbox(es) untouched",
                exc.name,
                delay,
                len(self.tracked),
            )
        except TokenRefused as exc:
            self._retry_at = now + SKEW_RETRY_SECONDS
            logger.error(_skew_text(exc))
        except Removed as exc:
            self._leave(exc.name)

    def _round(self, now: float) -> None:
        self._beat(now)
        if not self._recover():
            self._retry_at = now + self._poll
            return
        self._watch(now)
        self._claim(now)
        for item in list(self.tracked.values()):
            self._advance(item, now)

    def _renew_tokens(self, now: float) -> None:
        """A fresh host token for the sidecar of each running sandbox, those
        of an earlier run included. It touches this host only, so it is done
        while the server is away too."""
        if not self._recover():
            return
        for item in self.tracked.values():
            if item.phase != RUNNING or not item.session_id or now < item.token_at:
                continue
            renewed = self._sandboxes.refresh(item.session_id)
            item.token_at = now + (REFRESH_SECONDS if renewed else self._poll)

    def _call(self, method: str, *args: Any) -> dict[str, Any]:
        """One call; any answer of the server, a refusal too, ends a backoff."""
        try:
            answer = getattr(self._api, method)(*args)
        except Refusal:
            self._backoff.reset()
            raise
        self._backoff.reset()
        return answer

    # ── the host ──────────────────────────────────────────────────────

    def _beat(self, now: float) -> None:
        if now < self._beat_at:
            return
        answer = self._call("heartbeat", self._config.profile)
        draining = bool(answer.get("draining"))
        if draining != self.draining:
            logger.info("host draining: %s", draining)
        self.draining = draining
        self._beat_every = _bounded(
            answer.get("heartbeat_seconds"), 5.0, 300.0, self._beat_every
        )
        self._beat_at = now + self._beat_every

    def _recover(self) -> bool:
        """Once: take up the sandboxes an earlier run of the agent started."""
        if self._recovered:
            return True
        found = self._sandboxes.found()
        if found is None:
            logger.warning("podman could not be asked for this host's sandboxes")
            return False
        for seen in found:
            self.tracked.setdefault(
                seen.assignment_id, Tracked(seen.assignment_id, seen.session_id)
            )
        if found:
            logger.info("took up %d sandbox(es) of an earlier run", len(found))
        self._recovered = True
        return True

    def _watch(self, now: float) -> None:
        """A worker container that ended, or is gone, ends its assignment."""
        if now < self._watch_at:
            return
        self._watch_at = now + self._poll
        found = self._sandboxes.found()
        if found is None:
            return
        alive = {seen.assignment_id: seen for seen in found}
        for item in self.tracked.values():
            if item.phase == RUNNING and item.mcp_document is None:
                self._check_alive(item, alive.get(item.assignment_id))

    @staticmethod
    def _check_alive(item: Tracked, seen: Found | None) -> None:
        if seen is not None and seen.running:
            return
        item.phase, item.close = STOPPING, REPORT
        item.reason = f"exited(code={seen.exit_code})" if seen else "sandbox_missing"
        logger.info("assignment %s: %s", item.assignment_id, item.reason)

    # ── one sandbox ───────────────────────────────────────────────────

    def _advance(self, item: Tracked, now: float) -> None:
        if item.phase == RUNNING:
            self._report(item, now)
        if item.phase == STOPPING:
            self._teardown(item, now)
        if item.phase == ENDED:
            self._close(item)

    def _report(self, item: Tracked, now: float) -> None:
        if item.started and now < item.report_at:
            return
        event = "heartbeat" if item.started else "started"
        try:
            answer = self._call("report", item.assignment_id, event)
        except Refusal as exc:
            self._unknown(item, exc)
            return
        item.started = True
        # Twice per heartbeat period: the route asks for one at least.
        item.report_at = now + self._beat_every / 2
        if answer.get("stop_requested"):
            item.phase = STOPPING
            item.close = FORGET if answer.get("state") == "ended" else ACK
            logger.info("assignment %s: stop ordered", item.assignment_id)

    @staticmethod
    def _unknown(item: Tracked, exc: Refusal) -> None:
        if exc.name not in _GONE:
            raise Unreachable(f"refused:{exc.name}")
        item.phase, item.close = STOPPING, FORGET
        logger.warning(
            "assignment %s: the server does not know it (%s): stopping its sandbox",
            item.assignment_id,
            exc.name,
        )

    def _teardown(self, item: Tracked, now: float) -> None:
        if now < item.retry_at:
            return
        if item.mcp_document is not None:
            try:
                self._role().teardown(item.mcp_document)
            except Exception as exc:  # noqa: BLE001 - runtime failures are retried
                logger.warning(
                    "assignment %s: MCP teardown failed (%s)",
                    item.assignment_id,
                    type(exc).__name__,
                )
                item.retry_at = now + self._poll
            else:
                item.phase = ENDED
            return
        if not item.session_id or self._sandboxes.stop(item.session_id):
            item.phase = ENDED
        else:
            item.retry_at = now + self._poll

    def _close(self, item: Tracked) -> None:
        try:
            self._send_close(item)
        except Refusal as exc:
            if item.close == ACK and exc.name == "stop_not_requested":
                item.close, item.reason = REPORT, item.reason or "stopped"
                return
            if exc.name not in _GONE:
                raise Unreachable(f"refused:{exc.name}") from None
        self.tracked.pop(item.assignment_id, None)

    def _send_close(self, item: Tracked) -> None:
        if item.close == ACK:
            self._call("ack_stop", item.assignment_id)
        elif item.close == REPORT:
            reason = reason_text(item.reason or "ended")
            self._call("report", item.assignment_id, "ended", reason)

    # ── new work ──────────────────────────────────────────────────────

    def _may_claim(self, now: float) -> bool:
        if not self.claiming or self.draining or now < self._claim_at:
            return False
        if any(not item.started for item in self.tracked.values()):
            return False  # a first report is owed: see the module text
        limit = self._config.max_sessions
        return not limit or len(self.tracked) < limit

    def _claim(self, now: float) -> None:
        if not self._may_claim(now):
            return
        self._claim_at = now + self._poll
        try:
            answer = self._call("claim")
        except Refusal as exc:
            self._claim_refused(exc)
            return
        self._poll = _bounded(answer.get("poll_seconds"), 1.0, 300.0, self._poll)
        self._claim_at = now + self._poll
        stops = answer.get("stops")
        for order in stops if isinstance(stops, list) else ():
            self._stop_order(order)
        if answer.get("assignment") is not None:
            self._accept(answer["assignment"])
        self._reconcile(_live_ids(answer.get("live")))

    def _reconcile(self, live: set[str] | None) -> None:
        """Hold this host's sandboxes against what the server holds for it."""
        if live is None:
            return
        for item in self.tracked.values():
            gone = item.assignment_id not in live
            if gone and item.phase == RUNNING and item.started:
                item.phase, item.close = STOPPING, FORGET
                logger.warning(
                    "assignment %s: the server no longer holds it: stopping its sandbox",
                    item.assignment_id,
                )
        for assignment_id in sorted(live - set(self.tracked)):
            logger.warning(
                "assignment %s: held by the server, no sandbox here", assignment_id
            )
            self.tracked[assignment_id] = Tracked(
                assignment_id, "", phase=ENDED, started=True, reason="sandbox_missing"
            )

    def _claim_refused(self, exc: Refusal) -> None:
        if exc.name == "host_draining":
            self.draining = True
            logger.info(
                "host draining: no new work; %d sandbox(es) go on", len(self.tracked)
            )
        elif exc.name == "host_down":
            self._beat_at = 0.0
        else:
            raise Unreachable(f"refused:{exc.name}")

    def _stop_order(self, order: Any) -> None:
        assignment_id = assignment_id_of(order)
        if self._stop_mcp_order(assignment_id):
            return
        session_id = order.get("session_id") if assignment_id else None
        if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
            logger.warning("a stop order without a usable id was ignored")
            return
        item = self.tracked.setdefault(
            assignment_id, Tracked(assignment_id, session_id, started=True)
        )
        if item.phase == RUNNING:
            item.phase, item.close = STOPPING, ACK
        logger.info("assignment %s: stop ordered", assignment_id)

    def _stop_mcp_order(self, assignment_id: str) -> bool:
        if not assignment_id:
            return False
        item = self.tracked.get(assignment_id)
        if item is None or item.session_id:
            return False
        if item.phase == RUNNING:
            item.phase, item.close = STOPPING, ACK
            logger.info("assignment %s: stop ordered", assignment_id)
        return True

    def _check_free(self, offer: Offer) -> None:
        sessions = {item.session_id for item in self.tracked.values()}
        if offer.assignment_id in self.tracked or offer.session_id in sessions:
            raise OfferRefused("already_running")

    def _accept(self, document: Any) -> None:
        assignment_id = assignment_id_of(document)
        if isinstance(document, dict) and document.get("role") == "mcp":
            self._accept_mcp(assignment_id, document)
            return
        try:
            offer = read_offer(document, self._config.allowed_images)
            self._check_free(offer)
        except (OfferRefused, TypeError, ValueError, KeyError) as exc:
            # Anything but a clean read is a refusal, never a crash.
            name = getattr(exc, "name", "assignment_invalid")
            logger.error(
                "assignment %s refused by this host: %s", assignment_id or "?", name
            )
            if assignment_id and assignment_id not in self.tracked:
                self.tracked[assignment_id] = Tracked(
                    assignment_id, "", phase=ENDED, reason=f"refused: {name}"
                )
            return
        logger.info(
            "assignment %s: starting sandbox %s", assignment_id, offer.session_id
        )
        started = self._sandboxes.start(offer)
        self.tracked[assignment_id] = _after_start(offer, started, self._clock())

    def _role(self) -> Any:
        """The injected MCP role, or the host runtime on first MCP claim."""
        if self._mcp_role is None:
            self._mcp_role = McpRole(
                InlineMcpRuntime(session_root=self._config.session_dir),
                allowed_images=self._config.allowed_images,
            )
        return self._mcp_role

    def _accept_mcp(self, assignment_id: str, document: dict[str, Any]) -> None:
        if assignment_id in self.tracked:
            self._mcp_refused(assignment_id, "already_running")
            return
        try:
            self._role().launch(document)
        except OfferRefused as exc:
            self._mcp_refused(assignment_id, exc.name)
        except Exception as exc:  # noqa: BLE001 - the role is a runtime boundary
            name = getattr(exc, "code", type(exc).__name__)
            logger.error("assignment %s: MCP launch failed (%s)", assignment_id, name)
            if assignment_id:
                self.tracked[assignment_id] = Tracked(
                    assignment_id,
                    "",
                    phase=ENDED,
                    reason=f"mcp_launch_failed: {name}",
                )
        else:
            logger.info("assignment %s: MCP instance started", assignment_id)
            self.tracked[assignment_id] = Tracked(
                assignment_id, "", mcp_document=document
            )

    def _mcp_refused(self, assignment_id: str, name: str) -> None:
        logger.error(
            "assignment %s refused by this host: %s", assignment_id or "?", name
        )
        if assignment_id and assignment_id not in self.tracked:
            self.tracked[assignment_id] = Tracked(
                assignment_id, "", phase=ENDED, reason=f"refused: {name}"
            )

    # ── leaving ───────────────────────────────────────────────────────

    def _leave(self, name: str) -> None:
        """The server does not know this host: nothing here may go on."""
        logger.error(
            "the server does not know this host (%s): stopping %d sandbox(es), then exit",
            name,
            len(self.tracked),
        )
        self.removed = True
        self.claiming = False
        for _attempt in range(3):
            left = list(self.tracked.values())
            for item in left:
                if self._stop_for_leave(item):
                    del self.tracked[item.assignment_id]
        for item in self.tracked.values():
            if item.mcp_document is not None:
                logger.error(
                    "MCP assignment %s could not be stopped", item.assignment_id
                )
            elif item.session_id:
                logger.error("sandbox %s could not be stopped", item.session_id)

    def _stop_for_leave(self, item: Tracked) -> bool:
        """Stop one tracked assignment while the host is being removed."""
        if item.mcp_document is not None:
            try:
                self._role().teardown(item.mcp_document)
            except Exception:  # noqa: BLE001 - removal retries below
                return False
            return True
        return bool(item.session_id and self._sandboxes.stop(item.session_id))

    def shutdown(self) -> None:
        """Told to end: claim nothing more, say a last word for each sandbox.
        The sandboxes are stopped only when the configuration says so."""
        self.claiming = False
        now = self._clock()
        for item in list(self.tracked.values()):
            self._last_word(item, now)

    def _last_word(self, item: Tracked, now: float) -> None:
        if self._config.stop_sandboxes_on_exit and item.phase == RUNNING:
            item.phase, item.close, item.reason = STOPPING, REPORT, "agent_shutdown"
        item.report_at = item.retry_at = 0.0
        if self._offline:
            if item.phase == STOPPING:
                self._teardown(item, now)
            return
        try:
            self._advance(item, now)
        except AgentError as exc:
            self._offline = True
            logger.warning("not reported at exit (%s)", exc.name)

    # ── the loop ──────────────────────────────────────────────────────

    def pause(self) -> float:
        """Seconds until something is due: never a busy loop."""
        due = max(self._retry_at, min(self._beat_at, self._claim_at, self._watch_at))
        wait = due - self._clock()
        return min(MAX_PAUSE_SECONDS, max(MIN_PAUSE_SECONDS, wait))

    def run(
        self,
        stop: threading.Event,
        wait: Callable[[float], Any] | None = None,
    ) -> int:
        """Tick until ``stop`` is set or the host is removed; the exit code."""
        sleep = wait or stop.wait
        while not stop.is_set() and not self.removed:
            self.tick()
            sleep(self.pause())
        if self.removed:
            return EXIT_REMOVED
        self.shutdown()
        return 0


__all__ = [
    "ACK",
    "ENDED",
    "EXIT_REMOVED",
    "FORGET",
    "REPORT",
    "RUNNING",
    "SKEW_RETRY_SECONDS",
    "STOPPING",
    "Agent",
    "Backoff",
    "Tracked",
    "reason_text",
]
