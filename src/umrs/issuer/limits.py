"""Requests per minute and at once by one key. In memory: the issuer is one
process."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from ipaddress import ip_address, ip_network

from .refusal import Refusal

_WINDOW_SEC = 60
_MAX_KEYS = 100_000


def address_key(host: str) -> str:
    """One household or host of IPv6 addresses counts as one client (/64)."""
    try:
        address = ip_address(host)
    except ValueError:
        return host
    mapped = getattr(address, "ipv4_mapped", None)
    if address.version == 4 or mapped:
        return str(mapped or address)
    return str(ip_network(f"{address}/64", strict=False))


class RateLimit:
    """Counts per whole minute, so memory never holds more than one minute."""

    def __init__(self, per_minute: int, clock: Callable[[], float]) -> None:
        self._per_minute = per_minute
        self._now = clock
        self._window = 0
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    def _count(self, key: str, now: int) -> int:
        """This request's number in the current minute."""
        with self._lock:
            if now // _WINDOW_SEC != self._window:
                self._window = now // _WINDOW_SEC
                self._counts.clear()
            full = len(self._counts) >= _MAX_KEYS and key not in self._counts
            if not full:
                self._counts[key] += 1
            return self._per_minute + 2 if full else self._counts[key]

    def allows(self, key: str) -> bool:
        return self._count(key, int(self._now())) <= self._per_minute

    def check(self, key: str, *, user: str = "") -> None:
        now = int(self._now())
        count = self._count(key, now)
        if count > self._per_minute:
            raise Refusal(
                "rate_limited",
                "Too many requests; try again in a minute",
                # Only the first of a minute is worth an audit row.
                detail="first" if count == self._per_minute + 1 else "repeated",
                user=user,
                retry_after=_WINDOW_SEC - now % _WINDOW_SEC,
            )


class OpenRequests:
    """Requests one address may have open at once. One event loop uses it."""

    def __init__(self, most: int) -> None:
        self._most = most
        self._open: Counter[str] = Counter()

    @contextmanager
    def one_more(self, key: str) -> Iterator[None]:
        if self._open[key] >= self._most:
            raise Refusal(
                "rate_limited",
                "Too many requests at once; try again",
                detail="at_once",
                retry_after=1,
            )
        self._open[key] += 1
        try:
            yield
        finally:
            self._open[key] -= 1
            if not self._open[key]:
                del self._open[key]
