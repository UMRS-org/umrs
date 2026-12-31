"""The record of one cancellation (ADR-139 D-5).

An answer to a cancel request means the cancel was requested, not that the
work ended. This module holds the one shape every lane writes, so a reader
(the job routes, the workflow routes, later the job receipt) never has to
guess from a sentence what was known.

The record moves through ``cancel_requested`` (the request was taken),
``cancel_acknowledged`` (the scheduler accepted the cancel) and ``cancelled``
(the scheduler accepted the cancel and its accounting then reports the job
cancelled, or the work never reached a scheduler). A job that accounting
reports ended in another way, or cancelled although the scheduler never took
this cancel, keeps that state as its witness and is never called cancelled:
this cancel did not cause its end.

A durable job keeps the record under :data:`CANCEL_KEY` in the metrics of the
attempt the cancel ended; the step lane keeps the same shape under the same
key in the step's job record.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, NamedTuple

from umrs.knowledge.actors import AGENT_ACTOR, HUMAN_ACTOR, normalize_actor
from umrs.shared.compat_names import header_values
from umrs.shared.slurm_accounting import TERMINAL_STATES

#: The key of the record in attempt metrics and in a step's job record.
CANCEL_KEY = "cancel"

REQUESTED = "cancel_requested"
ACKNOWLEDGED = "cancel_acknowledged"
CANCELLED = "cancelled"
#: From the least to the most advanced.
STATES = (REQUESTED, ACKNOWLEDGED, CANCELLED)

#: Witness of work that no scheduler ever had: nothing can still run.
NOT_SUBMITTED = "not_submitted"
#: Witness of work that only ever runs in the server's own process, and of
#: which nothing was running: nothing can still run.
IN_PROCESS = "in_process"
#: Beside the record in a step job's facts: why the step lane sent the
#: scheduler's cancel. Only a cancel sent for the run's cancel names the
#: person who asked for that; the lane's own (a step deadline, a newer
#: attempt, cleaning up after a failure) names nobody.
CAUSE_KEY = "cancel_cause"
CAUSE_RUN_CANCELLED = "run_cancelled"
CAUSE_LANE = "lane"

_NO_SCHEDULER = frozenset({NOT_SUBMITTED, IN_PROCESS})
_SCHEDULER_CANCELLED = "CANCELLED"

#: Job types whose work only ever runs in the server's process.
_IN_PROCESS_JOB_TYPES = frozenset({"model_download", "cleanup"})


class Requester(NamedTuple):
    """Who asked for the cancel: the verified user id, the actor (``user``
    or ``agent``) when the request carried an origin actor header, and the
    reason the caller gave."""

    user_id: str | None = None
    actor: str | None = None
    reason: str | None = None


def _actor_of(headers: Mapping[str, str] | None) -> str | None:
    """The actor the request's headers name by the one actor rule
    (:func:`umrs.knowledge.actors.normalize_actor`: any value but ``user`` is
    an agent, under either header name); None when it carried neither."""
    sent = [value for value in header_values(headers or {}, "actor") if value]
    if not sent:
        return None
    agents = AGENT_ACTOR in map(normalize_actor, sent)
    return AGENT_ACTOR if agents else HUMAN_ACTOR


def cancel_requester(
    user_id: str | None,
    headers: Mapping[str, str] | None = None,
    reason: str | None = None,
) -> Requester:
    """The requester of a cancel request, for every cancel route: its
    verified *user_id*, and the actor its *headers* name. The actor is only
    recorded: it does not change who may cancel."""
    return Requester(user_id or None, _actor_of(headers), reason or None)


class AtCancel(NamedTuple):
    """What a job's attempts say when its cancel committed: *ended*, the
    attempt the cancel ended; else *earlier*, the last attempt that reached
    a backend before (a job waiting for a retry, or one cancelled again):
    its work may still run there."""

    ended: Any = None
    earlier: Any = None

    @property
    def attempt(self) -> Any:
        """The attempt whose work may still run, None when there is none."""
        return self.ended or self.earlier


def _ended_by(job: Any, attempt: Any) -> bool:
    """The cancel of *job* ended *attempt* (not: it ended before)."""
    since = getattr(job, "last_state_change_at", None)
    ended_at = getattr(attempt, "ended_at", None)
    by_cancel = str(getattr(attempt, "exit_reason", "") or "").startswith("cancelled: ")
    return bool(by_cancel and since and ended_at and ended_at >= since)


def at_cancel(job: Any, attempts: Iterable[Any]) -> AtCancel:
    """Sort the *attempts* of just cancelled *job* (:class:`AtCancel`). The
    one rule for "the attempt this cancel ended", for the store's event and
    for the record: of several, the one with the highest number."""
    ended = earlier = None
    for attempt in sorted(attempts, key=lambda a: getattr(a, "attempt_no", 0)):
        if _ended_by(job, attempt):
            ended = attempt
        elif getattr(attempt, "backend_ref", None):
            earlier = attempt
    return AtCancel(ended, None if ended else earlier)


def timestamp(when: datetime | None = None) -> str:
    """*when* (now without one) as the job events write a time: ISO 8601 in
    UTC. A time without a zone is the job store's, which is UTC."""
    when = when or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.isoformat()


def opened(
    requester: Requester | None = None,
    *,
    requested_at: datetime | None = None,
    scheduler_job_id: str | None = None,
) -> dict[str, Any]:
    """A new record in ``cancel_requested``: nothing else is known yet."""
    who = requester or Requester()
    return {
        "state": REQUESTED,
        "requested_at": timestamp(requested_at),
        "requested_by": who.user_id or None,
        "actor": who.actor or None,
        "reason": who.reason or None,
        "scheduler_job_id": scheduler_job_id or None,
        "acknowledged_at": None,
        "confirmed_at": None,
        "witness": None,
    }


def _ended(witness: str) -> bool:
    """*witness* names an end: a fixed word of this module, or scheduler
    states (comma separated for the tasks of an array) that are all final."""
    if witness in _NO_SCHEDULER:
        return True
    states = set(witness.split(","))
    return bool(witness) and states <= TERMINAL_STATES


def _confirms(witness: str, acknowledged: bool) -> bool:
    """*witness* confirms this cancel: the work had no scheduler, or the
    scheduler had accepted the cancel and reports the job (for an array: at
    least one of its tasks, the others having ended on their own) cancelled.
    A job reported cancelled without an accepted cancel of ours was ended by
    somebody else."""
    if witness in _NO_SCHEDULER:
        return True
    return acknowledged and _SCHEDULER_CANCELLED in witness.split(",")


def advance(
    record: dict[str, Any],
    *,
    acknowledged: bool = False,
    witness: str | None = None,
    at: datetime | None = None,
) -> dict[str, Any]:
    """A copy of *record* moved forward by what is now known; it never moves
    back and keeps the first time and the first witness it was given.

    *acknowledged*: the scheduler accepted the cancel. *witness*: what
    confirmed the end. The record becomes ``cancelled`` only by a witness of
    work that had no scheduler, or by a ``CANCELLED`` witness after an
    accepted cancel (:func:`_confirms`); any other end (``COMPLETED``,
    ``FAILED``, ``TIMEOUT``, or ``CANCELLED`` without an accepted cancel) is
    kept as the witness and the state stays. A witness that names no end
    (``RUNNING``) is ignored."""
    moved = dict(record)
    when = timestamp(at)
    if acknowledged and not moved.get("acknowledged_at"):
        moved["acknowledged_at"] = when
        if moved.get("state") == REQUESTED:
            moved["state"] = ACKNOWLEDGED
    if witness and not moved.get("witness") and _ended(witness):
        moved["witness"], moved["confirmed_at"] = witness, when
        if _confirms(witness, bool(moved.get("acknowledged_at"))):
            moved["state"] = CANCELLED
    return moved


def with_requester(record: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    """A copy of *record* that names who asked, from the cancel *request* a
    route kept (:func:`opened` keys), for a lane that sends the scheduler's
    cancel without knowing the caller. ``requested_at`` stays the time the
    lane sent the cancel; what the record already names stays too."""
    named = dict(record)
    if not named.get("requested_by"):
        for key in ("requested_by", "actor", "reason"):
            named[key] = request.get(key) or named.get(key)
    return named


def _job_type(job: Any) -> str:
    job_type = getattr(job, "job_type", "")
    return str(getattr(job_type, "value", job_type) or "")


def for_job(
    job: Any,
    requester: Requester | None,
    seen: AtCancel | None = None,
    *,
    scheduler_job_id: str | None = None,
) -> dict[str, Any]:
    """The record of durable *job* at the moment its cancel committed;
    *seen*: its attempts then (:func:`at_cancel`). An attempt the cancel
    ended may still run where it was sent, also in the server's own process,
    which stops cooperatively: ``cancel_requested``. Without one, a job of a
    type that only runs in the server's process is ``cancelled`` at once, and
    so is any job none of whose attempts ever reached a backend; a job with
    an earlier attempt that did may still run there."""
    since = getattr(job, "last_state_change_at", None)
    since = since if isinstance(since, datetime) else None
    record = opened(requester, requested_at=since, scheduler_job_id=scheduler_job_id)
    seen = seen or AtCancel()
    if seen.ended is not None:
        return record
    if _job_type(job) in _IN_PROCESS_JOB_TYPES:
        return advance(record, witness=IN_PROCESS, at=since)
    if seen.earlier is not None:
        return record
    return advance(record, witness=NOT_SUBMITTED, at=since)


def awaits_witness(record: Any, since: datetime) -> bool:
    """*record* is one a scheduler may still be asked about: it accepted the
    cancel at or after *since* and nothing has confirmed the end yet. A
    record whose scancel was refused is only requested and never waits:
    no later answer can say that this cancel ended the job. A time that
    cannot be read counts as too old."""
    if not isinstance(record, dict) or record.get("state") != ACKNOWLEDGED:
        return False
    if record.get("witness"):
        return False
    try:
        at = datetime.fromisoformat(str(record.get("acknowledged_at")))
    except ValueError:
        return False
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return at >= since


def least_advanced(states: Iterable[str | None]) -> str | None:
    """The state an answer about several records may give: the one furthest
    from the end. None when there is none."""
    known = [state for state in states if state in STATES]
    return min(known, key=STATES.index) if known else None


__all__ = [
    "ACKNOWLEDGED",
    "CANCELLED",
    "CANCEL_KEY",
    "CAUSE_KEY",
    "CAUSE_LANE",
    "CAUSE_RUN_CANCELLED",
    "IN_PROCESS",
    "NOT_SUBMITTED",
    "REQUESTED",
    "STATES",
    "AtCancel",
    "Requester",
    "advance",
    "at_cancel",
    "awaits_witness",
    "cancel_requester",
    "for_job",
    "least_advanced",
    "opened",
    "timestamp",
    "with_requester",
]
