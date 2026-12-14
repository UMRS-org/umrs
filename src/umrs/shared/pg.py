"""Shared synchronous Postgres pool helper.

Lightweight companion to ``umrs.server.job_tracking_handler``'s pool builder:
this helper never creates databases or touches the admin connection — it only
opens a small ``ThreadedConnectionPool`` against an already-provisioned UMRS
database. Foundation-layer modules (research satellites, knowledge) use it so
they do not need to import from ``umrs.server``.

Environment variables (same names as the durable jobs bootstrap):

  DB_HOST                     (default 127.0.0.1)
  DB_PORT / POSTGRES_PORT     (default 5432)
  UMRS_DB / UMRS_JOBS_DB / POSTGRES_DB  (default umrs_db)
  DB_USER / DB_SUPERUSER / POSTGRES_USER      (default postgres)
  DB_PASSWORD / DB_SUPERUSER_PASSWORD / POSTGRES_PASSWORD (default postgres)
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import psycopg2
from psycopg2 import pool as pg_pool
from psycopg2 import sql as pg_sql

logger = logging.getLogger(__name__)

_pool_lock = threading.Lock()
_default_pool: Any = None


class BlockingThreadedConnectionPool(pg_pool.ThreadedConnectionPool):
    """A ThreadedConnectionPool whose getconn() waits for a free connection.

    psycopg2 raises PoolError("connection pool exhausted") at once when all
    maxconn connections are in use. Under load (many batch threads and pool
    workers asking at the same time) this failed task creation and bucket
    ownership checks although a connection would be back within
    milliseconds. Here each pool has its own semaphore with one token per
    connection (maxconn tokens): getconn() takes a token, sleeping until one
    is returned, and putconn() gives it back, waking the oldest waiting
    thread. Waiters are woken in FIFO order, but a thread arriving at that
    moment may take the token first (no strict ordering).

    acquire_timeout bounds the wait: a thread that already holds a
    connection and asks the same pool for another one could otherwise wait
    forever if every thread does the same. A warning is logged after
    _WARN_AFTER_S of waiting (the pool is saturated); at the timeout an
    ERROR is logged and PoolError is raised as before.
    """

    _WARN_AFTER_S = 10.0  # warning when a getconn() has waited this long

    def __init__(self, minconn, maxconn, *args, acquire_timeout=60.0, **kwargs):
        self._slots = threading.BoundedSemaphore(maxconn)
        self._acquire_timeout = acquire_timeout
        super().__init__(minconn, maxconn, *args, **kwargs)

    def _describe(self) -> str:
        name = self._kwargs.get("application_name", "") or "?"
        return f"pool={name} maxconn={self.maxconn} thread={threading.current_thread().name}"

    def _acquire_slot(self) -> None:
        """Take a token; warn after _WARN_AFTER_S, ERROR and PoolError at the timeout."""
        if self._slots.acquire(timeout=min(self._WARN_AFTER_S, self._acquire_timeout)):
            return
        if self._acquire_timeout > self._WARN_AFTER_S:
            logger.warning(
                "PG pool saturated: waiting for a free connection for %.0f s (%s)",
                self._WARN_AFTER_S,
                self._describe(),
            )
            if self._slots.acquire(timeout=self._acquire_timeout - self._WARN_AFTER_S):
                return
        logger.error(
            "PG POOL STARVED: no free connection after %.0f s (%s). All %d "
            "connections stayed in use: a thread holding a connection may be "
            "asking this pool for a second one, connections may not be "
            "returned (missing putconn), or PostgreSQL is blocked. Raising "
            "PoolError.",
            self._acquire_timeout,
            self._describe(),
            self.maxconn,
        )
        raise pg_pool.PoolError(
            f"no free connection after {self._acquire_timeout:.0f} s ({self._describe()})"
        )

    def getconn(self, key=None):
        self._acquire_slot()
        try:
            return super().getconn(key)
        except BaseException:
            self._slots.release()  # no connection handed out: give the token back
            raise

    def putconn(self, conn=None, key=None, close=False):
        try:
            super().putconn(conn, key, close)
        finally:
            self._slots.release()  # wakes the next waiting thread


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def pg_configured_from_env() -> bool:
    """Return True when the environment points at a Postgres instance.

    Cheap check only — does not open a connection. ``DB_HOST`` must be set
    explicitly so local dev/CI without a database keeps using in-memory
    stores instead of paying connection timeouts at 127.0.0.1.
    """
    return bool(os.environ.get("DB_HOST") or os.environ.get("DATABASE_URL"))


# min_conn == max_conn: psycopg2 closes a returned connection as soon as
# min_conn idle ones are in the pool and reopens one, under the pool lock,
# at the next getconn(); keeping all max_conn connections open avoids these
# reconnects (same reason as create_server_db_pool in umrs.server.sql).
def build_sync_pool_from_env(*, min_conn: int = 4, max_conn: int = 4) -> Any:
    """Build a ThreadedConnectionPool from process environment.

    Raises:
        ImportError: If psycopg2 is unavailable.
        psycopg2.Error: If the database is unreachable.
    """
    from umrs.shared.pg_settings import pg_connect_kwargs

    dsn = os.environ.get("DATABASE_URL")
    # R-14 session hygiene: application_name + idle-in-transaction reaper.
    kwargs: dict[str, Any] = {
        "minconn": min_conn,
        "maxconn": max_conn,
        **pg_connect_kwargs("sync-pool"),
    }
    # Blocking pool: callers wait for a free connection instead of getting
    # "connection pool exhausted" (see BlockingThreadedConnectionPool).
    if dsn:
        return BlockingThreadedConnectionPool(dsn=dsn, **kwargs)
    return BlockingThreadedConnectionPool(
        host=_env_first("DB_HOST", default="127.0.0.1"),
        port=_env_first("DB_PORT", "POSTGRES_PORT", default="5432"),
        dbname=_env_first("UMRS_DB", "UMRS_JOBS_DB", "POSTGRES_DB", default="umrs_db"),
        user=_env_first("DB_USER", "DB_SUPERUSER", "POSTGRES_USER", default="postgres"),
        password=_env_first(
            "DB_PASSWORD",
            "DB_SUPERUSER_PASSWORD",
            "POSTGRES_PASSWORD",
            default="postgres",
        ),
        # Local container deployments do not support SSL (matches the durable
        # jobs bootstrap which uses sslmode=disable).
        sslmode="disable",
        **kwargs,
    )


def get_default_sync_pool() -> Any:
    """Process-wide lazily-built pool shared by satellite PG stores."""
    global _default_pool
    with _pool_lock:
        if _default_pool is None:
            _default_pool = build_sync_pool_from_env()
    return _default_pool


def reset_default_sync_pool() -> None:
    """Close and drop the shared pool (test teardown / reload hooks)."""
    global _default_pool
    with _pool_lock:
        if _default_pool is not None:
            try:
                _default_pool.closeall()
            except Exception:
                logger.warning("Failed to close shared PG pool", exc_info=True)
            _default_pool = None


def resolve_satellite_pool(backend: str, db_pool: Any, label: str) -> Any:
    """Shared pool-selection logic for research-satellite store factories.

    Args:
        backend: ``"pg"`` or ``"auto"`` ("memory" is handled by callers).
        db_pool: Explicit pool; when given it always wins.
        label: Log label for fallback warnings.

    Returns:
        A connection pool, or None when the caller should use in-memory.

    Raises:
        Exception: For backend ``"pg"`` when no pool can be built.
    """
    if db_pool is not None:
        return db_pool
    if backend == "pg":
        return get_default_sync_pool()
    if not pg_configured_from_env():
        return None
    try:
        return get_default_sync_pool()
    except Exception:
        logger.warning(
            "%s: Postgres unavailable, falling back to in-memory store",
            label,
            exc_info=True,
        )
        return None


# Six boot-time stores (model, MCP, audit, governance, session, trust) kept a
# connection leased for the process lifetime, so the old maxconn=10 left four
# for every request (2026-09-27: MCP, audit, research sessions and companion
# trust + approval inbox now borrow per call; model and governance still lease)
# — live rccs 2026-09-24: "connection pool exhausted" 500s
# on /umrs/knowledge/graphs. umrs-front: 4 servers x 32 fits max_connections
# 500 with the other pools (151 connections in use at the time).
_DURABLE_POOL_MAX_DEFAULT = 32


def durable_pool_max() -> int:
    """``UMRS_DB_POOL_MAX`` (default 32, floor 10)."""
    try:
        value = int(os.environ.get("UMRS_DB_POOL_MAX", "") or _DURABLE_POOL_MAX_DEFAULT)
    except ValueError:
        return _DURABLE_POOL_MAX_DEFAULT
    return max(value, 10)


def build_durable_job_db_pool_from_env():
    """Bootstrap a thread-safe durable jobs connection pool from process env."""
    db_host = os.environ.get("DB_HOST", "127.0.0.1")
    db_port = os.environ.get("DB_PORT", os.environ.get("POSTGRES_PORT", "5432"))
    db_name = os.environ.get("UMRS_JOBS_DB", os.environ.get("POSTGRES_DB", "umrs_db"))
    db_user = os.environ.get(
        "DB_SUPERUSER", os.environ.get("POSTGRES_USER", "postgres")
    )
    db_password = os.environ.get(
        "DB_SUPERUSER_PASSWORD",
        os.environ.get("POSTGRES_PASSWORD", "postgres"),
    )

    # sslmode=disable: local container doesn't support SSL and the default
    # 'prefer' mode can fail during early startup with "error response during
    # SSL exchange".
    from umrs.shared.pg_settings import pg_connect_kwargs

    admin_conn = psycopg2.connect(
        dbname="postgres",
        user=db_user,
        password=db_password,
        host=db_host,
        port=db_port,
        sslmode="disable",
        **pg_connect_kwargs("admin"),
    )
    admin_conn.autocommit = True
    try:
        with admin_conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
            exists = cur.fetchone()
            if not exists:
                cur.execute(
                    pg_sql.SQL("CREATE DATABASE {}").format(pg_sql.Identifier(db_name))
                )
    finally:
        admin_conn.close()

    # R-14 session hygiene: application_name identifies this pool in
    # pg_stat_activity; idle-in-transaction holders are reaped server-side.
    db_pool = pg_pool.ThreadedConnectionPool(
        minconn=1,
        maxconn=durable_pool_max(),
        dbname=db_name,
        user=db_user,
        password=db_password,
        host=db_host,
        port=db_port,
        sslmode="disable",
        **pg_connect_kwargs("durable-jobs"),
    )
    logger.info(
        "Durable jobs database pool ready (db=%s host=%s port=%s)",
        db_name,
        db_host,
        db_port,
    )
    return db_pool
