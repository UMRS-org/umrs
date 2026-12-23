"""Requests per minute by one key. In memory: the issuer is one process."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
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

    def check(self, key: str, *, user: str = "") -> None:
        now = int(self._now())
        with self._lock:
            if now // _WINDOW_SEC != self._window:
                self._window = now // _WINDOW_SEC
                self._counts.clear()
            full = len(self._counts) >= _MAX_KEYS and key not in self._counts
            if not full:
                self._counts[key] += 1
            count = self._counts[key]
        if full or count > self._per_minute:
            raise Refusal(
                "rate_limited",
                "Too many requests; try again in a minute",
                # Only the first of a minute is worth an audit row.
                detail="first" if count == self._per_minute + 1 else "repeated",
                user=user,
                retry_after=_WINDOW_SEC - now % _WINDOW_SEC,
            )
