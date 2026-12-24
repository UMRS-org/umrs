"""A bound on calls that wait for a remote: so many at once in all, and so
many for one key (a user, a source). A call over the bound is refused at
once: a queue would let one slow remote hold up everybody."""

from __future__ import annotations

import contextlib
import threading
from collections import Counter
from collections.abc import Iterator


class SlotsFull(RuntimeError):
    """No slot is free for this call."""


class Slots:
    def __init__(self, total: int, each: int) -> None:
        self._total, self._each = total, each
        self._lock = threading.Lock()
        self._held: Counter[str] = Counter()

    @contextlib.contextmanager
    def hold(self, key: str) -> Iterator[None]:
        """One slot of *key*, or :class:`SlotsFull`."""
        with self._lock:
            if self._held[key] >= self._each or self._held.total() >= self._total:
                raise SlotsFull(key)
            self._held[key] += 1
        try:
            yield
        finally:
            with self._lock:
                self._held[key] -= 1
                self._held += Counter()  # drop the keys that hold none


__all__ = ["Slots", "SlotsFull"]
