"""Whose waiting import takes the transfer worker's next free slot.

A slot is one place for a file at the worker. While attempts of more than one
owner wait, an owner holds at most half of the slots, and the waiting owners
take turns, so one large import does not hold back everybody else's. An owner
who waits alone may hold them all.
"""

from __future__ import annotations

import itertools
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

#: An attempt nobody asked about for this long (cancelled, superseded) waits
#: no more.
STALE_SECONDS = 60.0


@dataclass
class _Waiting:
    job: Any  # umrs.jobs.models.Job
    order: int
    seen: float
    #: When it was last chosen, counted in turns (0: never).
    tried: int = 0
    #: Why it is never handed over, once that is known.
    refusal: str | None = None


class Turns:
    """The attempts that wait here, and who holds the worker's slots. Not
    thread-safe: the caller holds its own lock."""

    def __init__(self) -> None:
        self._waiting: dict[str, _Waiting] = {}
        self._owners: dict[str, str] = {}
        self._last: dict[str, int] = {}
        self._count = itertools.count(1)

    def wait(self, attempt_id: str, job: Any) -> None:
        """*attempt_id* was asked about and the worker does not have it."""
        now = time.monotonic()
        entry = self._waiting.get(attempt_id)
        if entry is None:
            entry = _Waiting(job, next(self._count), now)
            self._waiting[attempt_id] = entry
        entry.job, entry.seen = job, now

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

    def refusal(self, attempt_id: str) -> str | None:
        entry = self._waiting.get(attempt_id)
        return None if entry is None else entry.refusal

    def _candidates(self) -> dict[str, _Waiting]:
        oldest = time.monotonic() - STALE_SECONDS
        self._waiting = {k: v for k, v in self._waiting.items() if v.seen >= oldest}
        return {k: v for k, v in self._waiting.items() if v.refusal is None}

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


__all__ = ["STALE_SECONDS", "Turns"]
