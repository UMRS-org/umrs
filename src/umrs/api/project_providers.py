"""``allow_provider`` / ``remove_provider`` on a project (migration 0164).

The two PATCH actions of ``/umrs/projects/{project_id}`` that change the
project's own list of allowed provider hosts, and the read behind the
project answer's ``allowed_providers``. The caller is already known to be
the project's owner or an admin (``projects._authorize_patch``); the rules
for an entry and the function every gate asks live in
``umrs.shared.project_providers``.

Each change is one audit event, ``project.provider_allowed`` or
``project.provider_removed``: who, which project, which host, and whether
the list changed.
"""

from __future__ import annotations

import logging
from typing import Any

from umrs.shared.project_providers import (
    MAX_PROVIDER_HOSTS,
    ProviderEntryError,
    provider_entry_host,
)

from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

PROVIDER_ACTIONS = ("allow_provider", "remove_provider")

_EVENTS = {
    "allow_provider": "project.provider_allowed",
    "remove_provider": "project.provider_removed",
}
_SELECT = "SELECT host FROM project_allowed_providers WHERE project_id = %s ORDER BY host"
_INSERT = (
    "INSERT INTO project_allowed_providers (project_id, host, added_by)"
    " VALUES (%s, %s, %s) ON CONFLICT (project_id, host) DO NOTHING"
)
_LOCK = "SELECT project_id FROM projects WHERE project_id = %s FOR UPDATE"
_DELETE = "DELETE FROM project_allowed_providers WHERE project_id = %s AND host = %s"


def list_hosts(conn: Any, project_id: str) -> list[str]:
    """The project's stored hosts, sorted (raises when the table is unreadable)."""
    cur = conn.cursor()
    cur.execute(_SELECT, (project_id,))
    return [str(row[0]) for row in cur.fetchall()]


def hosts_or_none(conn: Any, project_id: str) -> list[str] | None:
    """The list for a project answer; ``None`` when it cannot be read (the
    gates then allow nothing, and the answer must not say "empty")."""
    try:
        return list_hosts(conn, project_id)
    except Exception:
        logger.warning("provider list unreadable for project %s", project_id, exc_info=True)
        conn.rollback()
        return None


def _entry_host(raw: Any) -> str:
    try:
        return provider_entry_host(raw)
    except ProviderEntryError as exc:
        raise_typed(
            PlatformError.projects(
                "bad_request",
                f"provider_host_refused: the host {exc.reason}; give one exact "
                "host such as api.example.com (no wildcard, no user name, "
                "http(s) only)",
                reason="provider_host_refused",
            )
        )


def _allow(conn: Any, project_id: str, host: str, actor: str) -> bool:
    """Add *host*; False when it was already listed."""
    current = list_hosts(conn, project_id)
    if host in current:
        return False
    if len(current) >= MAX_PROVIDER_HOSTS:
        raise_typed(
            PlatformError.projects(
                "bad_request",
                f"provider_list_full: a project holds at most {MAX_PROVIDER_HOSTS} "
                "provider hosts; remove one first",
                reason="provider_list_full",
            )
        )
    conn.cursor().execute(_INSERT, (project_id, host, actor))
    return True


def _remove(conn: Any, project_id: str, host: str) -> bool:
    """Remove *host*; False when it was not listed."""
    if host not in list_hosts(conn, project_id):
        return False
    conn.cursor().execute(_DELETE, (project_id, host))
    return True


def _audit(action: str, row: dict[str, Any], identity: Any, host: str, changed: bool) -> None:
    from .audit_events import emit_audit

    actor = (identity.user_id or "").strip()
    emit_audit(
        _EVENTS[action],
        actor=actor,
        project_id=row["project_id"],
        outcome="success",
        scope="project",
        details={
            "host": host,
            "changed": changed,
            "data_class": str(row.get("data_class") or ""),
            "owner_id": row["owner_id"],
            "by_admin": bool(identity.is_admin) and actor != row["owner_id"],
        },
    )


def _apply(conn: Any, project_id: str, action: str, host: str, actor: str) -> bool:
    """One change in one transaction; the project row is locked so that two
    changes at once cannot both pass the size check."""
    try:
        conn.cursor().execute(_LOCK, (project_id,))
        if action == "allow_provider":
            changed = _allow(conn, project_id, host, actor)
        else:
            changed = _remove(conn, project_id, host)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return changed


def change_provider_list(
    conn: Any, row: dict[str, Any], action: str, raw_host: Any, identity: Any
) -> dict[str, Any]:
    """Apply one action and audit it; the changed host and the list after it.

    A refused entry (400) changes nothing and emits nothing. Repeating an
    action is not an error: ``changed`` is then false. The audit event is
    written as soon as the change is committed, before the list is read back
    (``allowed_providers`` is ``None`` when that read fails).
    """
    host = _entry_host(raw_host)
    actor = (identity.user_id or "").strip()
    changed = _apply(conn, row["project_id"], action, host, actor)
    _audit(action, row, identity, host, changed)
    hosts = hosts_or_none(conn, row["project_id"])
    return {"action": action, "host": host, "changed": changed, "allowed_providers": hosts}


__all__ = ["PROVIDER_ACTIONS", "change_provider_list", "hosts_or_none", "list_hosts"]
