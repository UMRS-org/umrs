"""API-side glue for endpoint access scopes (ADR-078).

The policy lives in ``umrs.orchestrator.endpoint_access`` (pure). This module
binds it to request identity: the caller's circles come from the shared
``umrs_db_pool`` (looked up lazily, only for circle scopes) and roster recipes
may carry a default ``access`` list.
"""

from __future__ import annotations

import logging
from typing import Any

from ..orchestrator.endpoint_access import (
    ACCESS_BASE_KEY,
    DEFAULT_WIDEST_ACCESS,
    OWNER_BASE,
    PROJECT_BASE,
    WIDEST_ACCESS_VALUES,
    AccessError,
    EndpointCaller,
    endpoint_owner_id,
    is_owner_base,
    may_manage,
    serves_user_model,
    validate_access,
    widening_refusal,
)
from ._access import circle_finder_for, circles_resolver_for
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)


def caller_for(
    raw_request: Any, *, user_id: str | None, project_id: str, is_admin: bool
) -> EndpointCaller:
    return EndpointCaller(
        user_id=user_id or "",
        project_id=project_id or "",
        is_admin=is_admin,
        circles_resolver=circles_resolver_for(raw_request, user_id or ""),
        circle_finder=circle_finder_for(raw_request),
    )


def _roster_access(model: str, variant: str | None) -> Any:
    from ..orchestrator.provision_roster import resolve_model_recipe

    # Not resolve_model_provision_defaults: it strips the full entry, which
    # silently dropped `access` for every roster provision (live 2026-10-01).
    return (resolve_model_recipe(model, variant) or {}).get("access")


def provision_access(request: Any, caller: EndpointCaller) -> list[str]:
    """The access list a provision records.

    An explicit ``request.access`` must be grantable (typed 403 otherwise).
    Without one, the roster recipe's ``access`` applies when the caller may
    grant it; otherwise the endpoint stays with its owning project.
    """
    if request.access is not None:
        try:
            return validate_access(request.access, caller)
        except AccessError as exc:
            raise_typed(
                PlatformError.endpoints("forbidden", f"access: {exc}"), cause=None
            )
    recipe = _roster_access(request.model, request.variant)
    if recipe is None:
        return []
    try:
        return validate_access(recipe, caller)
    except AccessError as exc:
        logger.info(
            "roster access for %s not applied for this caller: %s", request.model, exc
        )
        return []


def checked_access(raw: Any, caller: EndpointCaller) -> list[str]:
    """Validate an access update (typed 403/400 on refusal)."""
    try:
        return validate_access(raw, caller)
    except AccessError as exc:
        raise_typed(PlatformError.endpoints("forbidden", f"access: {exc}"), cause=None)
    return []  # pragma: no cover - raise_typed never returns


# ── ADR-122 D-4: the access base ────────────────────────────────────────────


def _default_access_base(request: Any, model_entry: dict[str, Any] | None) -> str:
    """A user-scope model starts owner-only; project and system models do not.

    A system-tier endpoint (admin-only: the relay's service replicas) is
    never owner-only by default, whatever model it serves.
    """
    if getattr(request, "tier", None) == "system":
        return PROJECT_BASE
    scope = str((model_entry or {}).get("scope") or "")
    return OWNER_BASE if scope == "user" else PROJECT_BASE


def provision_access_base(
    request: Any, model_entry: dict[str, Any] | None, requesting_user: str | None
) -> str:
    """The access base a provision records (ADR-122 D-4).

    An explicit ``request.access_base`` wins; without one the catalog entry's
    scope decides. ``owner`` needs a requesting user to own the row: asked
    for explicitly without one it is a typed 400; as the default for a caller
    with no identity at all (mvp, where the model-scope check is degraded
    too) the row stays with its project, logged.
    """
    explicit = getattr(request, "access_base", None)
    base = explicit or _default_access_base(request, model_entry)
    if base != OWNER_BASE:
        return PROJECT_BASE
    if requesting_user:
        return OWNER_BASE
    if explicit:
        raise_typed(
            PlatformError.endpoints(
                "bad_request",
                "access_base=owner needs an authenticated user to own the endpoint",
            ),
            cause=None,
        )
    logger.warning(
        "user-scope model %s provisioned without a caller identity: "
        "the endpoint stays project-base (mvp mode)",
        getattr(request, "model", "?"),
    )
    return PROJECT_BASE


def record_access_base(metadata: dict[str, Any], access_base: str) -> None:
    """Write the non-default base next to the owner (only with an owner id)."""
    if access_base == OWNER_BASE and metadata.get("owner_id"):
        metadata[ACCESS_BASE_KEY] = OWNER_BASE


def manageable_rows(
    endpoints: list[Any], *, user_id: str | None, is_admin: bool
) -> list[Any]:
    """Lifecycle listing: an owner-base row shows to its owner or an admin."""
    return [
        ep for ep in endpoints if may_manage(ep, user_id=user_id, is_admin=is_admin)
    ]


def access_base_update(
    requested: str | None, endpoint: Any, *, user_id: str | None, is_admin: bool
) -> dict[str, Any]:
    """The metadata change of an access-base switch ({} = keep; typed refusal).

    Only the row's recorded owner or an admin switches the base, and
    ``owner`` needs a recorded owner (else the row would admit nobody).
    """
    if requested is None:
        return {}
    owner_id = endpoint_owner_id(endpoint)
    if not (is_admin or (owner_id and owner_id == (user_id or ""))):
        raise_typed(
            PlatformError.endpoints(
                "forbidden", "access_base: only the endpoint's owner or an admin"
            ),
            cause=None,
        )
    if requested == OWNER_BASE and not owner_id:
        raise_typed(
            PlatformError.endpoints(
                "bad_request", "access_base=owner: the endpoint records no owner"
            ),
            cause=None,
        )
    return {ACCESS_BASE_KEY: requested}


# ── ADR-122 D-4: the site cap on widening an own-model endpoint ─────────────


def widest_access_cap() -> str:
    """``scheduler.own_model_endpoints.widest_access`` of this site.

    No site file, an unreadable one or an unknown value: the ADR default
    (``project``), never ``any``.
    """
    try:
        from ..orchestrator.site_config import load_site_config

        cap = load_site_config().scheduler.own_model_endpoints.widest_access
    except Exception:  # noqa: BLE001 - an unreadable site file must not open the cap
        return DEFAULT_WIDEST_ACCESS
    return cap if cap in WIDEST_ACCESS_VALUES else DEFAULT_WIDEST_ACCESS


def _refuse_above_cap(refusal: str | None) -> None:
    if refusal:
        raise_typed(PlatformError.endpoints("forbidden", refusal), cause=None)


def enforce_provision_cap(
    model_entry: dict[str, Any] | None,
    *,
    base: str,
    access: list[str],
    owner_id: str | None,
    project_id: str,
    is_admin: bool,
) -> None:
    """Typed 403 when a provision of the caller's own (user-scope) model asks
    for more than the site cap. Admins (the operator) are not capped; a
    caller with no identity (mvp) owns nothing to cap."""
    scope = str((model_entry or {}).get("scope") or "")
    if is_admin is True or scope != "user" or not owner_id:
        return
    _refuse_above_cap(
        widening_refusal(
            widest_access_cap(),
            base=base,
            access=access,
            owner_id=str(owner_id),
            project_id=project_id,
        )
    )


def enforce_update_cap(
    endpoint: Any, change: dict[str, Any], *, is_admin: bool
) -> None:
    """Typed 403 when an access change on an own-model endpoint would leave
    it wider than the site cap (the base after the change, the new list)."""
    if is_admin is True or not serves_user_model(endpoint):
        return
    current = OWNER_BASE if is_owner_base(endpoint) else PROJECT_BASE
    _refuse_above_cap(
        widening_refusal(
            widest_access_cap(),
            base=str(change.get(ACCESS_BASE_KEY) or current),
            access=change.get("access") or [],
            owner_id=endpoint_owner_id(endpoint),
            project_id=str(endpoint.project_id or ""),
        )
    )
