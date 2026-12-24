"""Whose waiting import takes the transfer worker's next free slot.

A slot is one place for a file at the worker. While attempts of more than one
owner wait, an owner holds at most half of the slots, and the waiting owners
take turns, so one large import does not hold back everybody else's. An owner
who waits alone may hold them all.

A destination check without an answer sets aside only the files of that owner
in that project: the fault may be theirs alone (a storage binding this server
cannot open), and it may last, so the pause doubles each time up to a limit.
When the checks of two owners in a row have no answer, the fault is likely
everybody's and nothing is chosen for a while.
"""

from __future__ import annotations

import itertools
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

#: An attempt nobody asked about for this long and for more than this many
#: rounds of questions (cancelled, superseded) waits no more. The time alone
#: does not tell: one round over many attempts may take longer.
STALE_SECONDS = 60.0
STALE_ROUNDS = 2
#: The same for a refused attempt: its refusal is kept until it is told.
REFUSED_SECONDS = 3600.0
#: Owners in a row whose checks had no answer before nobody is checked.
SHARED_FAULT_OWNERS = 2
#: The longest an owner's files are set aside, in first pauses.
LONGEST_PAUSES = 16


@dataclass
class _Waiting:
    job: Any  # umrs.jobs.models.Job
    order: int
    seen: float
    #: The round of questions it was last asked about in.
    round: int
    #: When it was last chosen, counted in turns (0: never).
    tried: int = 0
    #: Why it is never handed over, once that is known.
    refusal: str | None = None


def _whose(job: Any) -> tuple[str, str]:
    """Whose files one unanswered check sets aside: owner and project."""
    return job.user_id, job.project_id or ""


class Turns:
    """The attempts that wait here, and who holds the worker's slots. Not
    thread-safe: the caller holds its own lock."""

    def __init__(self) -> None:
        self._waiting: dict[str, _Waiting] = {}
        self._owners: dict[str, str] = {}
        self._last: dict[str, int] = {}
        self._count = itertools.count(1)
        self._round = 0
        #: Until when an owner's files in a project are set aside, and for how
        #: long. A key stays after that time, until a check is answered.
        self._aside: dict[tuple[str, str], tuple[float, float]] = {}
        self._quiet_until = 0.0
        #: Owners newly without an answer since the last check that had one.
        self._unanswered: set[str] = set()

    def wait(self, attempt_id: str, job: Any) -> None:
        """*attempt_id* was asked about and the worker does not have it."""
        now = time.monotonic()
        entry = self._waiting.get(attempt_id)
        if entry is None:
            entry = _Waiting(job, next(self._count), now, self._round)
            self._waiting[attempt_id] = entry
        elif entry.round == self._round:  # asked about again: a new round
            self._round += 1
        entry.job, entry.seen, entry.round = job, now, self._round

    def taken(self, attempt_id: str, owner: str) -> None:
        """The worker has *attempt_id*, an attempt of *owner*."""
        self._waiting.pop(attempt_id, None)
        self._owners[attempt_id] = owner

    def forget_all_but(self, known: Iterable[str]) -> None:
        """Drop the owners of attempts the worker no longer names."""
        kept = set(known)
        self._owners = {k: v for k, v in self._owners.items() if k in kept}

    def refuse(self, attempt_id: str, reason: str) -> None:
        self._waiting[attempt_id].refusal = reason

    def tell_refusal(self, attempt_id: str) -> str | None:
        """Why *attempt_id* is refused, or None. A refusal is told once: an
        attempt asked about again after that is checked again."""
        entry = self._waiting.get(attempt_id)
        if entry is None or entry.refusal is None:
            return None
        return self._waiting.pop(attempt_id).refusal

    def unanswered(self, job: Any, seconds: float, everybody: bool = False) -> None:
        """The check for *job* had no answer: its owner's files in that
        project are set aside, for *seconds* the first time, or nothing is
        chosen for *seconds* when the fault is *everybody*'s."""
        now, whose = time.monotonic(), _whose(job)
        if everybody:
            self._quiet_until = now + seconds
            return
        _, pause = self._aside.get(whose, (0.0, 0.0))
        if not pause:
            # A fault known before says nothing about the others' checks.
            self._unanswered.add(job.user_id)
        if len(self._unanswered) >= SHARED_FAULT_OWNERS:
            self._quiet_until = now + seconds
            pause = pause or seconds  # not this owner's fault: it does not grow
        else:
            pause = min(2 * pause, LONGEST_PAUSES * seconds) or seconds
        self._aside[whose] = (now + pause, pause)

    def answered(self, job: Any) -> None:
        """The check for *job* had an answer, whichever."""
        self._aside.pop(_whose(job), None)
        self._unanswered.clear()

    def _is_stale(self, entry: _Waiting, now: float) -> bool:
        limit = STALE_SECONDS if entry.refusal is None else REFUSED_SECONDS
        return now - entry.seen > limit and self._round - entry.round > STALE_ROUNDS

    def _drop_stale(self, now: float) -> None:
        self._waiting = {
            k: v for k, v in self._waiting.items() if not self._is_stale(v, now)
        }
        owners = {_whose(entry.job) for entry in self._waiting.values()}
        self._aside = {k: v for k, v in self._aside.items() if k in owners}

    def _candidates(self) -> dict[str, _Waiting]:
        now = time.monotonic()
        if now < self._quiet_until:
            return {}
        self._drop_stale(now)
        return {
            k: v
            for k, v in self._waiting.items()
            if v.refusal is None
            and self._aside.get(_whose(v.job), (now, 0.0))[0] <= now
        }

    def _may_hold_more(
        self, owners: set[str], running: Iterable[str], slots: int
    ) -> set[str]:
        if len(owners) < 2:
            return owners
        held = Counter(self._owners.get(attempt_id) for attempt_id in running)
        half = max(1, slots // 2)
        return {owner for owner in owners if held[owner] < half}

    def choose(self, running: Iterable[str], slots: int) -> tuple[str, Any] | None:
        """The attempt whose turn it is, with its job; this uses the turn,
        whatever comes of it. *running* are the attempts that hold one of
        the *slots*."""
        waiting = self._candidates()
        owners = {entry.job.user_id for entry in waiting.values()}
        allowed = self._may_hold_more(owners, running, slots)
        turns = [
            (self._last.get(entry.job.user_id, 0), entry.tried, entry.order, attempt_id)
            for attempt_id, entry in waiting.items()
            if entry.job.user_id in allowed
        ]
        if not turns:
            return None
        attempt_id = min(turns)[-1]
        entry = waiting[attempt_id]
        entry.tried = self._last[entry.job.user_id] = next(self._count)
        return attempt_id, entry.job


__all__ = ["STALE_ROUNDS", "STALE_SECONDS", "Turns"]
