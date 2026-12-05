"""Process-global trust store access and startup-local archive reconciliation.

The published store is used by routes and ordinary archive participants. During
startup, however, the previous global must already be cleared while the new
store's transaction is still uncommitted. A context-local override lets that
one replay use the existing participant without publishing the candidate store.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_trust_store = None
_reconciling_trust: ContextVar[Any | None] = ContextVar("reconciling_trust", default=None)


def set_trust_store(store: Any) -> None:
    """Install the process trust store, or clear it with ``None``."""
    global _trust_store
    _trust_store = store


def get_trust_store():
    """Return the startup-local candidate, then the published store."""
    reconciling = _reconciling_trust.get()
    return _trust_store if reconciling is None else reconciling


@contextmanager
def reconciliation_trust_store(store: Any) -> Iterator[None]:
    """Expose an uncommitted startup store only inside this replay context."""
    token = _reconciling_trust.set(store)
    try:
        yield
    finally:
        _reconciling_trust.reset(token)


__all__ = ["get_trust_store", "reconciliation_trust_store", "set_trust_store"]
