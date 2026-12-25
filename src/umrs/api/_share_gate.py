"""ADR-118 D-8 (K-14): sharing a project's knowledge outside the project.

Any writer of a graph (until 2026-11-24) or of a Scientific Catalog (until
2026-12-24) could replace its access list, so one call exposed a sensitive
project to another project. Now an entry the request ADDS that reaches
outside the resource's project (another project, a circle of another project,
a same-project circle whose roster holds a non-member, ``system``, a user who
is not a live member) needs the project owner or an admin AND a project whose
``data_class`` is ``non_sensitive``. Narrowing, keeping the stored entries
and in-project audiences (the project itself, its circles, its members)
stay open to every writer. Project-less graphs (personal, system) keep
their own owner/admin ladder unchanged. Facts that cannot be read fail
closed: no owner, no class, no membership.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NoReturn

from fastapi import Request

from ._access import circle_insider_project, user_in_project
from .jobs import CallerIdentity
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShareTarget:
    """The resource whose access list is being replaced."""

    noun: str  # "graph" | "catalog", as the refusal names it
    ref: str
    project_id: str
    access: list[str]  # the stored list
    error: Callable[..., PlatformError]  # the family's typed error
    confirmed: list[str] = field(default_factory=list)  # catalogs only (0169)


_PROJECT_SHARE_FACTS_SQL = (
    "SELECT owner_id, data_class FROM projects WHERE project_id = %s"
)
_CIRCLE_ROSTER_SQL = (
    "SELECT cm.user_id FROM circle_members cm"
    " JOIN circles c ON c.project_id = cm.project_id AND c.circle_id = cm.circle_id"
    " WHERE cm.project_id = %s AND cm.circle_id = %s AND c.status = 'active'"
    " ORDER BY cm.user_id"
)
_SHARE_RULE = "ADR-118 D-8"


def _pool_fetch(
    request: Request, sql: str, params: tuple[Any, ...], *, many: bool
) -> Any:
    """One read on the request pool; None when the pool is absent or the
    read fails (each caller decides what unreadable means: fail closed)."""
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        return None
    conn = pool.getconn()
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        return cur.fetchall() if many else cur.fetchone()
    except Exception:  # unreadable is answered by the caller (fail closed)
        logger.warning(
            "share gate read failed (%s)", sql.split(" FROM ")[0], exc_info=True
        )
        return None
    finally:
        pool.putconn(conn)


def project_share_facts(request: Request, project_id: str) -> tuple[str, str]:
    """(owner_id, data_class) of the resource's project; ``("", "")`` when the
    row is absent or unreadable."""
    row = _pool_fetch(request, _PROJECT_SHARE_FACTS_SQL, (project_id,), many=False)
    if not row:
        return "", ""
    return str(row[0] or ""), str(row[1] or "")


def _user_outside(request: Request, user: str, project_id: str, owner: str) -> bool:
    """A user is inside only as the project owner or an ADR-097 live member
    (``_access.user_in_project``, the one membership read; unreadable is
    outside)."""
    return user != owner and not user_in_project(request, user, project_id)


def _roster_outside(request: Request, ref: str, project_id: str, owner: str) -> bool:
    """A same-project circle is inside only when every member of its active
    roster is inside. Anyone may open a personal circle in any project and a
    circle manager may add any user (KN-S4 review, 2026-11-24), so the
    ``project/`` prefix alone proves nothing. An unreadable roster is outside."""
    roster = _circle_roster(request, ref)
    if roster is None:
        return True
    return any(_user_outside(request, user, project_id, owner) for user in roster)


def _entry_outside(request: Request, entry: str, project_id: str, owner: str) -> bool:
    """Does one access entry reach readers outside the resource's project?"""
    from umrs.shared.access_scopes import parse_access_entry

    scope = parse_access_entry(entry)
    if scope.kind == "project":
        return scope.id.partition("/")[0] != project_id
    if scope.kind == "circle":
        if scope.id.partition("/")[0] != project_id:
            return True
        return _roster_outside(request, scope.id, project_id, owner)
    if scope.kind == "user":
        return _user_outside(request, scope.id, project_id, owner)
    return True  # system: every authenticated caller


def _share_refusal(
    target: ShareTarget, outside: list[str], data_class: str, *, owner_ok: bool
) -> PlatformError:
    """The typed 403 naming why the outside entries are refused."""
    named = ", ".join(outside)
    if not owner_ok:
        return target.error(
            "forbidden",
            f"sharing {target.noun} {target.ref} outside project "
            f"{target.project_id!r} ({named}) is limited to the project owner or an "
            f"admin ({_SHARE_RULE})",
        )
    shown = data_class or "unknown"
    return target.error(
        "forbidden",
        f"project {target.project_id!r} has data_class {shown!r}: its {target.noun}s "
        f"are not shared outside the project ({named}); only a non_sensitive project "
        f"may ({_SHARE_RULE})",
    )


def _added_entries(access: list[str], stored: list[str]) -> list[str]:
    """Entries the request adds (stored ones are kept, not re-granted)."""
    return [entry for entry in access if entry not in stored]


def _is_project_owner_or_admin(identity: CallerIdentity, owner: str) -> bool:
    """A platform admin, or the caller named as the project row's owner."""
    user = identity.user_id or ""
    return bool(identity.is_admin) or bool(user and user == owner)


def _outside_entries(
    request: Request, added: list[str], project_id: str, owner: str
) -> list[str]:
    """The added entries that reach readers outside the resource's project."""
    return [e for e in added if _entry_outside(request, e, project_id, owner)]


def enforce_share_gate(
    request: Request, target: ShareTarget, access: list[str], identity: CallerIdentity
) -> None:
    """ADR-118 D-8: refuse added outside-project entries unless the caller
    is the project owner or an admin and the project is non_sensitive."""
    added = _added_entries(access, target.access)
    if not target.project_id or not added:
        return
    owner, data_class = project_share_facts(request, target.project_id)
    owner_ok = _is_project_owner_or_admin(identity, owner)
    if owner_ok and data_class == "non_sensitive":
        return
    outside = _outside_entries(request, added, target.project_id, owner)
    if outside:
        raise_typed(_share_refusal(target, outside, data_class, owner_ok=owner_ok))


def confirmed_entries(
    request: Request, target: ShareTarget, access: list[str], identity: CallerIdentity
) -> list[str]:
    """The entries of the new list that the project owner or an admin decided:
    all of them when such a caller sends the list for a ``non_sensitive``
    project, else those already confirmed. Another writer keeps an old entry
    without confirming it."""
    owner, data_class = project_share_facts(request, target.project_id)
    if _is_project_owner_or_admin(identity, owner) and data_class == "non_sensitive":
        return list(access)
    return [entry for entry in access if entry in target.confirmed]


def raise_access_changed(target: ShareTarget) -> NoReturn:
    """409: another request replaced the list after the gate judged it."""
    raise_typed(
        target.error(
            "conflict",
            f"the access list of {target.noun} {target.ref} changed during this "
            "request; nothing was written. Read the list and send the change again",
        ),
        cause=None,
    )


def _circle_roster(request: Request, ref: str) -> list[str] | None:
    """Members of an active circle (``project/circle``); None = unreadable."""
    project_id, _, circle_id = ref.partition("/")
    rows = _pool_fetch(request, _CIRCLE_ROSTER_SQL, (project_id, circle_id), many=True)
    return None if rows is None else [str(r[0]) for r in rows]


def _circle_readers(request: Request, ref: str, project_id: str) -> dict[str, Any]:
    """A circle entry's readers. Where the KN-S4b read gate admits only
    insiders of the circle's project (``circle_insider_project``), roster
    members outside it are listed as ``not_admitted``, not as readers."""
    roster = _circle_roster(request, ref)
    inside = circle_insider_project(ref, project_id)
    if roster is None or not inside:
        return {"users": roster}
    admitted = [u for u in roster if user_in_project(request, u, inside)]
    return {"users": admitted, "not_admitted": [u for u in roster if u not in admitted]}


def _entry_readers(request: Request, entry: str, project_id: str) -> dict[str, Any]:
    """Who one stored access entry admits (circle rosters resolved)."""
    from umrs.shared.access_scopes import parse_access_entry

    scope = parse_access_entry(entry)
    row: dict[str, Any] = {"scope": entry, "kind": scope.kind}
    if scope.kind == "user":
        row["users"] = [scope.id]
    elif scope.kind == "circle":
        row.update(_circle_readers(request, scope.id, project_id))
    elif scope.kind == "project":
        row["audience"] = f"live members of project {scope.id}"
    else:
        row["audience"] = "every authenticated caller"
    return row


def project_tier(project_id: str) -> str:
    """The readers a project resource has without any access entry."""
    return f"live members of project {project_id}"


def effective_readers(
    request: Request, project_id: str, access: list[str], *, tier: str
) -> dict[str, Any]:
    """ADR-118 D-8: who can read a resource now: its tier plus each access
    entry, circle rosters included."""
    return {
        "tier": tier,
        "entries": [_entry_readers(request, entry, project_id) for entry in access],
    }
