"""Research-session archive participation and startup archive replay.

ADR-035 item 8: archiving a research session revokes its session-scope trust
rows and writes the ``companion_session_archives`` tombstone in core's archive
transaction. Startup replays every already-archived core row and then sweeps
existing tombstones, recovering archives made while this extension was disabled.
"""

from __future__ import annotations

from typing import Any

STARTUP_ARCHIVED_BY = "r4.startup"
_ARCHIVED_RESEARCH_SESSIONS = (
    "SELECT session_id FROM research_sessions "
    "WHERE status = 'archived' OR archived_at IS NOT NULL ORDER BY session_id"
)


def revoke_trust_on_archive(cur: Any, session_id: str, archived_by: str) -> None:
    """Tombstone and revoke on core's cursor; enabled-but-unwired fails closed."""
    from umrs_r4.trust.access import get_trust_store

    trust_store = get_trust_store()
    if trust_store is None:
        raise RuntimeError("R4 companion trust store is not initialized")
    trust_store.archive_session_conn(
        cur.connection,
        session_id,
        archived_by=archived_by,
    )


def _archived_research_session_ids(cur: Any) -> list[str]:
    """Read every archived core row on the caller's startup transaction."""
    cur.execute(_ARCHIVED_RESEARCH_SESSIONS)
    return [str(row[0]) for row in cur.fetchall()]


def reconcile_archives_on_startup(store: Any, conn: Any) -> None:
    """Replay core archives and old tombstones on one uncommitted connection."""
    from umrs_r4.trust.access import reconciliation_trust_store

    with reconciliation_trust_store(store):
        cur = conn.cursor()
        try:
            for session_id in _archived_research_session_ids(cur):
                revoke_trust_on_archive(cur, session_id, STARTUP_ARCHIVED_BY)
        finally:
            cur.close()
    store.reconcile_existing_archives_conn(conn)
