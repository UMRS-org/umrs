"""Small, process-local JSON store for ephemeral UMRS status data.

The previous DiskCache implementation persisted pickle payloads even though the
servers clear both stores at boot. This mapping keeps only JSON bytes in memory,
returns fresh values on every read, and never creates or reads cache files.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any

_MISSING = object()


class EphemeralStore:
    """A bounded, lock-protected LRU mapping with JSON copy semantics."""

    def __init__(self, *, size_limit: int):
        if size_limit <= 0:
            raise ValueError("size_limit must be positive")
        self._size_limit = size_limit
        self._size = 0
        self._entries: OrderedDict[str | int, bytes] = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def _encode(value: Any) -> bytes:
        return json.dumps(
            value, allow_nan=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")

    @staticmethod
    def _decode(payload: bytes) -> Any:
        return json.loads(payload)

    def __setitem__(self, key: str | int, value: Any) -> None:
        if not isinstance(key, (str, int)):
            raise TypeError("EphemeralStore keys must be strings or integers")
        payload = self._encode(value)
        if len(payload) > self._size_limit:
            raise ValueError("value exceeds the store size limit")
        with self._lock:
            previous = self._entries.pop(key, None)
            self._size -= len(previous) if previous is not None else 0
            while self._entries and self._size + len(payload) > self._size_limit:
                _, evicted = self._entries.popitem(last=False)
                self._size -= len(evicted)
            self._entries[key] = payload
            self._size += len(payload)

    def __getitem__(self, key: str | int) -> Any:
        with self._lock:
            payload = self._entries[key]
            self._entries.move_to_end(key)
        return self._decode(payload)

    def get(self, key: str | int, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def pop(self, key: str | int, default: Any = _MISSING) -> Any:
        with self._lock:
            if key not in self._entries:
                if default is _MISSING:
                    raise KeyError(key)
                return default
            payload = self._entries.pop(key)
            self._size -= len(payload)
        return self._decode(payload)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries

    def __iter__(self) -> Iterator[str | int]:
        with self._lock:
            return iter(list(self._entries))

    def iterkeys(self) -> Iterator[str | int]:
        """Compatibility with the old status-store iteration surface."""
        return iter(self)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._size = 0

    def close(self) -> None:
        """Release all entries; no external resource remains open."""
        self.clear()
