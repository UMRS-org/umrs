"""Boot-time check for numbered migrations the database has not applied.

Before 2026-12-04 the server booted on a database behind its code without a
word: nothing on the startup path read ``schema_migrations``, and the first
sign was an ``UndefinedTable`` / ``UndefinedColumn`` on some later request.
The HTTP sidecar now runs :func:`check_pending_migrations` on its pool before
any store's boot DDL: one ERROR line names the count, the first pending
version and the command that applies them. ``UMRS_REQUIRE_MIGRATED=1`` turns
the warning into a refusal (:class:`PendingMigrationsError`); the default
stays warn-only, so a host that migrates after the restart (the umrs-front
converge) keeps booting. Never set the flag on such a host: the server would
stop before the converge could apply the migration it is waiting for.

The ledger read is read-only (``to_regclass`` + ``SELECT``): a server role
without CREATE on the schema must not see every migration as pending, and a
read error reaches the "pending migrations unknown" branch instead of
looking like an empty ledger.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

REQUIRE_MIGRATED_ENV = "UMRS_REQUIRE_MIGRATED"
MIGRATE_COMMAND = (
    "umrs-server admin migrate --db-url <this database>"
    " (or: python -m umrs.migrations --db-url <this database>)"
)
_TRUE = frozenset({"1", "true", "yes", "on"})


class PendingMigrationsError(RuntimeError):
    """``UMRS_REQUIRE_MIGRATED=1`` and the database is not fully migrated."""


def migrations_required() -> bool:
    """True when ``UMRS_REQUIRE_MIGRATED`` asks the boot to refuse."""
    return os.environ.get(REQUIRE_MIGRATED_ENV, "").strip().lower() in _TRUE


def pending_migrations_message(pending: list[tuple[str, Any]]) -> str:
    """The one operator line: count, first pending version, the command."""
    first_version, first_path = pending[0]
    first_name = getattr(first_path, "name", str(first_path))
    return (
        f"UMRS database has {len(pending)} pending migration(s); first pending "
        f"version {first_version} ({first_name}). Apply them with: "
        f"{MIGRATE_COMMAND}. ({REQUIRE_MIGRATED_ENV}=1 makes this fatal; set it "
        "only where migrations run before the server starts, never on a host "
        "that migrates after the restart such as the umrs-front converge.)"
    )


def _read_pending(db_pool: Any) -> list[tuple[str, Any]]:
    """Unapplied migration files, read without DDL; errors propagate."""
    from umrs.migrations import _borrow_connection, _pending_up_to

    conn, return_to_pool = _borrow_connection(db_pool)
    try:
        applied = _read_applied_versions(conn)
    finally:
        if return_to_pool:
            db_pool.putconn(conn)
    return _pending_up_to(applied, None)


def _read_applied_versions(conn: Any) -> set:
    """``schema_migrations`` versions; an absent ledger means nothing applied."""
    from umrs.migrations import get_applied_migrations

    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('schema_migrations')")
            exists = cur.fetchone()[0] is not None
            applied = get_applied_migrations(cur) if exists else set()
    finally:
        conn.rollback()  # end the read transaction; never hand back an aborted one
    return applied


def check_pending_migrations(db_pool: Any) -> int:
    """Log (or, when required, refuse) a database behind the code.

    Returns the number of pending migrations. Raises
    :class:`PendingMigrationsError` when :func:`migrations_required` and the
    ledger shows pending versions or cannot be read at all.
    """
    try:
        pending = _read_pending(db_pool)
    except Exception as exc:  # boot keeps going unless required
        message = (
            f"Could not read the UMRS migration ledger ({type(exc).__name__}); "
            "pending migrations unknown. Check with: umrs-server admin migrate "
            "--check --db-url <this database>"
        )
        logger.error(message)
        if migrations_required():
            raise PendingMigrationsError(message) from exc
        return 0
    if not pending:
        return 0
    message = pending_migrations_message(pending)
    logger.error(message)
    if migrations_required():
        raise PendingMigrationsError(message)
    return len(pending)
