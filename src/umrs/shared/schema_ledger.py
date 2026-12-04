"""Shared guards for the stores whose schema is boot-time DDL (2026-12-04).

The model registry, audit and governance stores keep their own version
ledger and run their DDL from ``ensure_*`` functions. Both the server boot
and the migration runner (``python -m umrs.migrations`` /
``umrs-server admin migrate``) call those functions, on the live shared
database, while other fronts are serving. Two rules keep that safe:

* :func:`current_ledger_version` is the fast path: a catalog read plus one
  ledger SELECT, so a database already at the code's version gets no DDL and
  no table lock. ``CREATE INDEX IF NOT EXISTS`` takes a SHARE lock before it
  checks whether the index exists, which queued every writer behind an idle
  transaction on a busy front.
* :func:`schema_ddl_lock` serialises the slow path across processes. Two
  sessions racing ``CREATE TABLE IF NOT EXISTS`` for the same new table fail
  with a UniqueViolation on ``pg_type``; a session-level advisory lock makes
  the server boot and the migration runner take turns on a fresh database.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator, Sequence
from typing import Any

from psycopg2 import sql
from psycopg2.extensions import TRANSACTION_STATUS_INERROR

logger = logging.getLogger(__name__)

# pg_advisory_lock key shared by every boot-time schema ensure ("UMRS").
SCHEMA_DDL_LOCK_KEY = 0x554D5253


class SchemaNewerThanCodeError(RuntimeError):
    """The stored schema version is newer than this code (a rollback).

    A RuntimeError, as before, so existing handlers keep working; the
    migration runner catches this one and goes on with the numbered files,
    the way the server boot already tolerates it.
    """


def current_ledger_version(cur: Any, ledger: str, tables: Sequence[str]) -> int | None:
    """The ledger's version when the ledger and every table exist, else None.

    Read-only: ``to_regclass`` catalog lookups and ``SELECT version`` (an
    ACCESS SHARE lock on the small ledger table only).
    """
    cur.execute(
        "SELECT count(*) FROM unnest(%s::text[]) AS name WHERE to_regclass(name) IS NULL",
        ([ledger, *tables],),
    )
    if cur.fetchone()[0]:
        return None
    cur.execute(
        sql.SQL("SELECT version FROM {} WHERE id = 1").format(sql.Identifier(ledger))
    )
    row = cur.fetchone()
    return None if row is None else int(row[0])


@contextlib.contextmanager
def schema_ddl_lock(conn: Any) -> Iterator[None]:
    """Hold the shared session advisory lock for a store's schema DDL."""
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_lock(%s)", (SCHEMA_DDL_LOCK_KEY,))
    try:
        yield
    finally:
        _release_schema_ddl_lock(conn)


def _release_schema_ddl_lock(conn: Any) -> None:
    """Unlock; a failed transaction is rolled back first, a dead session needs nothing.

    The guarded bodies commit their own work, so only an aborted transaction
    (which would refuse the unlock) is rolled back; nothing pending is lost.
    """
    try:
        if conn.get_transaction_status() == TRANSACTION_STATUS_INERROR:
            conn.rollback()
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_unlock(%s)", (SCHEMA_DDL_LOCK_KEY,))
        conn.commit()
    except Exception:  # a closed session has already released it
        logger.debug("schema DDL lock release skipped (session gone)", exc_info=True)
