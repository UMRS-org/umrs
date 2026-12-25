"""One transaction for a knowledge bundle (DEC-D41-032, S-D41a).

The restore writes through ``KnowledgeStore`` methods that each take a pool
connection of their own. :func:`one_transaction` hands the engine the same
store bound to a single connection inside a single transaction, so a
collision or a database error found at any plane leaves nothing behind.
:func:`one_snapshot` does the same for the reads of an export, so its tables
are of one moment.
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import AsyncIterator
from typing import Any

from .bundle_collisions import BundleFormatError


class _SavepointConnection:
    """The transaction's connection; each statement runs in a savepoint, so
    a row Postgres refuses fails alone (row-level fault isolation) and the
    transaction stays usable."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    async def _guarded(self, method: str, *args: Any, **kwargs: Any) -> Any:
        async with self._conn.transaction():
            return await getattr(self._conn, method)(*args, **kwargs)

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        return await self._guarded("execute", *args, **kwargs)

    async def fetch(self, *args: Any, **kwargs: Any) -> Any:
        return await self._guarded("fetch", *args, **kwargs)

    async def fetchrow(self, *args: Any, **kwargs: Any) -> Any:
        return await self._guarded("fetchrow", *args, **kwargs)

    async def fetchval(self, *args: Any, **kwargs: Any) -> Any:
        return await self._guarded("fetchval", *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


class _Held:
    def __init__(self, conn: _SavepointConnection) -> None:
        self._conn = conn

    async def __aenter__(self) -> _SavepointConnection:
        return self._conn

    async def __aexit__(self, *_exc: object) -> bool:
        return False


class _PinnedPool:
    """A pool whose every ``acquire`` is the one transaction's connection."""

    def __init__(self, conn: Any) -> None:
        self._conn = _SavepointConnection(conn)
        self._open = True

    def acquire(self, **_kwargs: Any) -> _Held:
        return _Held(self._conn)

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.execute(*args, **kwargs)

    async def fetch(self, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetch(*args, **kwargs)

    async def fetchrow(self, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetchrow(*args, **kwargs)

    async def fetchval(self, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetchval(*args, **kwargs)

    def is_closing(self) -> bool:
        return not self._open

    def release(self) -> None:
        self._open = False


def _database_errors() -> tuple[type[Exception], ...]:
    try:
        from asyncpg import PostgresError
    except ImportError:  # pragma: no cover — asyncpg ships with umrs
        return ()
    return (PostgresError,)


def _pin(store: Any, conn: Any) -> tuple[Any, _PinnedPool]:
    """A copy of ``store`` whose pool is this one connection."""
    pinned = _PinnedPool(conn)
    bound = copy.copy(store)
    bound._pool = pinned
    return bound, pinned


@contextlib.asynccontextmanager
async def one_snapshot(store: Any) -> AsyncIterator[Any]:
    """``store`` bound to one read-only transaction that sees the database as
    it is now, whatever others commit meanwhile. A store without a pool, or
    whose connections have no transactions (test doubles), is yielded as it
    is."""
    pool = getattr(store, "_pool", None)
    if pool is None:
        yield store
        return
    async with pool.acquire() as conn:
        if not hasattr(conn, "transaction"):
            yield store
            return
        bound, pinned = _pin(store, conn)
        try:
            async with conn.transaction(isolation="repeatable_read", readonly=True):
                yield bound
        finally:
            pinned.release()


@contextlib.asynccontextmanager
async def one_transaction(store: Any) -> AsyncIterator[Any]:
    """``store`` bound to one connection inside one transaction: the restore
    commits whole or leaves the database unchanged.

    A database error that escapes the restore rolls everything back and is
    raised as :class:`BundleFormatError`. A store without a pool, or whose
    connections have no transactions (test doubles), is yielded as it is.
    """
    pool = getattr(store, "_pool", None)
    if pool is None:
        yield store
        return
    async with pool.acquire() as conn:
        if not hasattr(conn, "transaction"):
            yield store
            return
        bound, pinned = _pin(store, conn)
        # An import adds rows and never changes one (ADR-032 #4).
        bound._insert_only = True
        try:
            async with conn.transaction():
                yield bound
        except _database_errors() as exc:
            raise BundleFormatError(
                f"import aborted, nothing was written: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            pinned.release()


__all__ = ["one_snapshot", "one_transaction"]
