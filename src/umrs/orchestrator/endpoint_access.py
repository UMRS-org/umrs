"""Endpoint access scopes — who may route inference to an endpoint (ADR-078).

An endpoint row carries ``metadata["access"]``: a list of scope strings in the
canonical grammar (``umrs.shared.scope_grammar``)::

    user:<user_id>        that user only
    project:<project_id>  callers whose verified project is that project
    circle:<project_id>/<circle_id>
                          members of that (active) circle
    system                every authenticated caller

A row without the key keeps the historical rule: ``project:<owning project>``
only — nothing becomes shared by accident.

The *access base* (ADR-122 D-4) is what a row admits before its stored list:
``metadata["access_base"]`` is ``"project"`` (also every row without the key;
the owning project is implicit, it is where the endpoint was provisioned and
is billed) or ``"owner"`` (the implicit scope is ``user:<metadata.owner_id>``
and the owning project is NOT included; a row without an owner id admits
nobody implicitly). The stored ``access`` list adds to either base.

Access governs *use* (routing, model listing, warm reuse). Lifecycle writes
(deprovision, refresh, re-scoping) stay with the owning project or an admin;
on an owner-base row they belong to the owner or an admin, not to the project.
Sharing spends only the owner's GPU, so the owner may name any user, project
or circle; ``system`` (everyone's model list) is admin-only.

Project-keyed registry selection never returns an owner-base row (ADR-122
D-5): such a row is reached only through the caller-aware functions here
(``can_use`` / ``is_shared_with`` / ``usable_endpoints``).

The policy itself is the shared one-guard module
(``umrs.shared.access_scopes``, ADR-080); this module keeps the
endpoint-specific surface (metadata key, owning-project implicit scope, the
EndpointCaller/AccessError names ADR-078 landed with).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..shared.access_scopes import (
    MAX_ACCESS_ENTRIES,
    AccessListError,
    ResourceCaller,
    scopes_admit,
    stored_access_scopes,
)
from ..shared.access_scopes import (
    validate_access as _validate_access,
)
from ..shared.scope_grammar import Scope

ACCESS_KEY = "access"
#: ADR-122 D-4: what the row admits before its stored list.
ACCESS_BASE_KEY = "access_base"
OWNER_BASE = "owner"
PROJECT_BASE = "project"
ACCESS_BASES = (OWNER_BASE, PROJECT_BASE)
#: ADR-122 D-5: which catalog entry the row serves (``catalog_ref``). Model
#: names are not unique across scopes and owners; this is.
CATALOG_REF_KEY = "catalog_ref"
#: ADR-122 D-4: ``scheduler.own_model_endpoints.widest_access``.
WIDEST_ACCESS_KEY = "scheduler.own_model_endpoints.widest_access"
WIDEST_ACCESS_VALUES = ("owner", "project", "any")
DEFAULT_WIDEST_ACCESS = "project"

__all__ = [
    "ACCESS_BASES",
    "ACCESS_BASE_KEY",
    "ACCESS_KEY",
    "CATALOG_REF_KEY",
    "DEFAULT_WIDEST_ACCESS",
    "MAX_ACCESS_ENTRIES",
    "OWNER_BASE",
    "PROJECT_BASE",
    "WIDEST_ACCESS_KEY",
    "WIDEST_ACCESS_VALUES",
    "AccessError",
    "EndpointCaller",
    "can_use",
    "catalog_ref",
    "endpoint_owner_id",
    "endpoint_scopes",
    "is_owner_base",
    "is_shared_with",
    "may_manage",
    "owner_base_metadata",
    "project_base_rows",
    "served_entry_metadata",
    "serves_catalog_ref",
    "serves_user_model",
    "usable_endpoints",
    "validate_access",
    "widening_refusal",
]


class AccessError(AccessListError):
    """An access list the caller may not set (or that is malformed)."""


class EndpointCaller(ResourceCaller):
    """The routing caller: verified identity + lazily resolved circles."""


def _metadata(endpoint: Any) -> dict[str, Any]:
    raw = getattr(endpoint, "metadata", None)
    return raw if isinstance(raw, dict) else {}


def is_owner_base(endpoint: Any) -> bool:
    """Is the row's access base ``owner`` (ADR-122 D-4)? Absent key = project."""
    return _metadata(endpoint).get(ACCESS_BASE_KEY) == OWNER_BASE


def endpoint_owner_id(endpoint: Any) -> str:
    """The user recorded as the row's owner ("" when none)."""
    return str(_metadata(endpoint).get("owner_id") or "").strip()


def _base_scopes(endpoint: Any) -> list[Scope]:
    """The implicit scope of the row's access base.

    Owner base without an owner id: no implicit scope at all (fail closed).
    """
    if not is_owner_base(endpoint):
        return [Scope(kind="project", id=str(endpoint.project_id or ""))]
    owner_id = endpoint_owner_id(endpoint)
    return [Scope(kind="user", id=owner_id)] if owner_id else []


def endpoint_scopes(endpoint: Any) -> list[Scope]:
    """The endpoint's effective access list: its base scope plus the stored list."""
    scopes = _base_scopes(endpoint)
    for scope in stored_access_scopes(_metadata(endpoint).get(ACCESS_KEY)):
        if scope not in scopes:
            scopes.append(scope)
    return scopes


def can_use(endpoint: Any, caller: EndpointCaller) -> bool:
    """May this caller route requests to the endpoint?"""
    return scopes_admit(endpoint_scopes(endpoint), caller)


def is_shared_with(endpoint: Any, caller: EndpointCaller) -> bool:
    """Usable by the caller, and not found by project-keyed selection.

    That is a row of another project the caller was granted, or an owner-base
    row of the caller's own project whose list admits the caller (ADR-122:
    project-keyed selection skips owner-base rows, so every caller-aware
    "shared" path is how they are reached).
    """
    if endpoint.project_id == caller.project_id and not is_owner_base(endpoint):
        return False
    return can_use(endpoint, caller)


def may_manage(endpoint: Any, *, user_id: str | None, is_admin: bool) -> bool:
    """Lifecycle on an owner-base row: its owner or an admin (ADR-122 D-4).

    A project-base row is not decided here (True): its project ladder is.
    """
    if is_admin or not is_owner_base(endpoint):
        return True
    owner_id = endpoint_owner_id(endpoint)
    return bool(owner_id) and owner_id == str(user_id or "").strip()


def project_base_rows(endpoints: Iterable[Any]) -> list[Any]:
    """Rows a consumer with no caller identity may consider: never an
    owner-base one (ADR-122 D-5), whatever project filter it then applies."""
    return [ep for ep in endpoints if not is_owner_base(ep)]


def owner_base_metadata(
    model_scope: Any, user_id: str | None, tier: Any = None
) -> dict[str, str]:
    """Row metadata for an endpoint serving a ``model_scope`` catalog model.

    A user-scope model starts owner-only (ADR-122 D-4): the row records its
    owner and the owner base. Any other scope, a system-tier endpoint, or no
    user to own the row adds nothing (project base).
    """
    if str(model_scope or "") != "user" or not user_id or str(tier) == "system":
        return {}
    return {"owner_id": str(user_id), ACCESS_BASE_KEY: OWNER_BASE}


# ── ADR-122 D-5: which catalog entry a row serves ───────────────────────────


def catalog_ref(model_scope: Any, owner_id: Any = None, project_id: Any = None) -> str:
    """The identity of a catalog entry among entries of one name:
    ``user:<owner>``, ``project:<project>`` or ``system``."""
    scope = str(model_scope or "system")
    if scope == "user":
        return f"user:{owner_id or ''}"
    if scope == "project":
        return f"project:{project_id or ''}"
    return "system"


def serves_catalog_ref(endpoint: Any, ref: str) -> bool:
    """Does the row serve the catalog entry ``ref`` names (ADR-122 D-5)?

    Reuse by model name alone answered a caller with an endpoint serving a
    different entry of that name (a system model for the caller's own, or
    another owner's). A row that records what it serves must match. A row
    without the record (registered before the record existed) is taken for
    a user-scope entry only when that user owns the row, and for any project
    or system entry: the best such a row can say, and it ages out with the
    row. ``ref == ""`` (the name resolves to no entry) never matches a row
    recorded as serving a user's model.
    """
    recorded = str(_metadata(endpoint).get(CATALOG_REF_KEY) or "")
    if not ref:
        return not recorded.startswith("user:")
    if recorded:
        return recorded == ref
    if ref.startswith("user:"):
        return f"user:{endpoint_owner_id(endpoint)}" == ref
    return True


def served_entry_metadata(
    entry: dict[str, Any], user_id: str | None, tier: Any = None
) -> dict[str, str]:
    """Row metadata a provision seam records for the catalog entry it
    serves: which entry (``catalog_ref``) and, for a user-scope one, the
    owner base (``owner_base_metadata``)."""
    scope = entry.get("scope")
    ref = catalog_ref(scope, entry.get("owner_id"), entry.get("project_id"))
    return {CATALOG_REF_KEY: ref, **owner_base_metadata(scope, user_id, tier)}


def serves_user_model(endpoint: Any) -> bool:
    """Is this an own-model endpoint (it records a user-scope catalog entry)?"""
    return str(_metadata(endpoint).get(CATALOG_REF_KEY) or "").startswith("user:")


# ── ADR-122 D-4: the site cap on widening an own-model endpoint ─────────────


def _within_project(scope: Scope, owner_id: str, project_id: str) -> bool:
    """Is the entry inside the owning project (or the owner themself)?"""
    if scope.kind == "user":
        return bool(owner_id) and scope.id == owner_id
    if scope.kind == "project":
        return bool(project_id) and scope.id == project_id
    if scope.kind == "circle":
        return bool(project_id) and scope.id.startswith(f"{project_id}/")
    return False


def widening_refusal(
    cap: str, *, base: str, access: Iterable[Any], owner_id: str, project_id: str
) -> str | None:
    """Why this base and access list exceed the site cap, or None.

    The cap (``scheduler.own_model_endpoints.widest_access``) bounds who an
    own-model endpoint may be opened to: ``owner`` = its owner only (owner
    base, no entry naming anyone else); ``project`` = nobody outside the
    owning project (either base; entries may name the owning project or its
    circles; another project, a circle of one, another user by id or
    ``system`` is above the cap, because a user id proves no membership);
    ``any`` = no cap. An unknown cap value is read as ``owner``.
    """
    if cap == "any":
        return None
    suffix = (
        f"than this site allows for an own-model endpoint ({WIDEST_ACCESS_KEY}={cap})"
    )
    if cap != PROJECT_BASE and base != OWNER_BASE:
        return f"access_base={base} is wider {suffix}"
    for scope in stored_access_scopes(list(access)):
        inside = _within_project(scope, owner_id, project_id)
        if not inside or (cap != PROJECT_BASE and scope.kind != "user"):
            return f"access entry {scope} is wider {suffix}"
    return None


def validate_access(raw: Any, caller: EndpointCaller) -> list[str]:
    """Normalize a requested access list; AccessError when it is not grantable.

    ``None`` → ``[]`` (owning project only). Duplicates collapse; order kept.
    """
    try:
        return _validate_access(raw, caller)
    except AccessListError as exc:
        raise AccessError(str(exc)) from exc


def usable_endpoints(
    endpoints: Iterable[Any], caller: EndpointCaller, *, shared_only: bool = False
) -> list[Any]:
    """Filter registry rows to those the caller may use (optionally only shared ones)."""
    check = is_shared_with if shared_only else can_use
    return [ep for ep in endpoints if check(ep, caller)]
