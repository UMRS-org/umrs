"""Which store is the authority for user accounts (hub step U-2).

``UMRS_USER_STORE_AUTHORITY`` is ``json`` (the default: the user files are
the authority and the ``users`` table mirrors them, as before this module)
or ``pg`` (the ``users`` rows of the store's venue are the authority and the
user files are an export for rollback).

Under ``pg`` nothing falls back to the files: a database that cannot be
reached, or a setting that is neither value, raises
:class:`UserStoreUnavailable`. That class is deliberately no
``UserStoreError``: callers read ``UserStoreError`` as "no such user", and an
unreadable authority must never be mistaken for an absent account.

Owner: the UMRS hub work (gap row D-47). End date: the switch goes when the
last venue has run on ``pg`` through one release; ``json`` then remains only
for a stand-alone server without a database.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

AUTHORITY_ENV = "UMRS_USER_STORE_AUTHORITY"
JSON_AUTHORITY = "json"
PG_AUTHORITY = "pg"
_AUTHORITIES = (JSON_AUTHORITY, PG_AUTHORITY)


class UserStoreUnavailable(RuntimeError):
    """The account authority cannot answer (never "no such user")."""


def user_store_authority() -> str:
    """``json`` or ``pg``. Unset or blank is ``json``; any other text is
    refused, so a typing error cannot select the files unnoticed."""
    raw = os.environ.get(AUTHORITY_ENV, "").strip().lower()
    if not raw:
        return JSON_AUTHORITY
    if raw not in _AUTHORITIES:
        raise UserStoreUnavailable(
            f"{AUTHORITY_ENV}={raw!r} is not one of {', '.join(_AUTHORITIES)}"
        )
    return raw


def pg_is_authority() -> bool:
    return user_store_authority() == PG_AUTHORITY


class _ConnPerCallPool:
    """psycopg2 pool shape over one DSN: a fresh connection per lease."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def getconn(self) -> Any:
        import psycopg2

        from umrs.shared.pg_settings import pg_connect_kwargs

        return psycopg2.connect(self._dsn, **pg_connect_kwargs("user-store"))

    def putconn(self, conn: Any) -> None:
        conn.close()


def default_pool() -> Any:
    """A pool over this process's own database settings, for a process that
    never wired the lane (the admin CLI, a server before its sidecar)."""
    from umrs.api._asyncpg_pool import _resolve_knowledge_dsn

    dsn, _ = _resolve_knowledge_dsn()
    if not dsn:
        raise UserStoreUnavailable(
            "no database is configured for the user accounts "
            "(set the server's database settings)"
        )
    return _ConnPerCallPool(dsn)


def _close_after_failure(conn: Any) -> None:
    try:
        conn.rollback()
    except Exception:  # noqa: BLE001, S110 — the first failure is the one reported
        pass


def _failure_name(exc: Exception) -> str:
    """The error class, and its SQLSTATE when the server sent one. Never the
    driver's text: a unique violation quotes the row's values in it."""
    code = getattr(exc, "pgcode", None)
    name = type(exc).__name__
    return f"{name}, SQLSTATE {code}" if code else name


def run_pg(pool: Any, work: Callable[[Any], Any]) -> Any:
    """``work(cursor)`` on one connection, committed. Every failure, the
    connection included, is a :class:`UserStoreUnavailable`, raised ``from
    None`` so that no traceback prints the driver's text either."""
    try:
        conn = pool.getconn()
    except Exception as exc:  # noqa: BLE001 — re-raised without the driver's text
        raise UserStoreUnavailable(
            f"the user accounts database cannot be reached ({_failure_name(exc)})"
        ) from None
    try:
        result = work(conn.cursor())
        conn.commit()
        return result
    except UserStoreUnavailable:
        _close_after_failure(conn)
        raise
    except Exception as exc:  # noqa: BLE001 — re-raised without the driver's text
        _close_after_failure(conn)
        raise UserStoreUnavailable(
            f"the user accounts database refused the request ({_failure_name(exc)})"
        ) from None
    finally:
        pool.putconn(conn)


__all__ = [
    "AUTHORITY_ENV",
    "JSON_AUTHORITY",
    "PG_AUTHORITY",
    "UserStoreUnavailable",
    "default_pool",
    "pg_is_authority",
    "run_pg",
    "user_store_authority",
]
