"""Resolve knowledge-stage models through the site's service-role map.

A front may declare ordered ADR-106 role aliases (or concrete model names) in
``site.yaml``::

    extra:
      service_roles:
        knowledge_extraction: [svc-fast, svc-chat]
        knowledge_ocr: [svc-ocr]

An absent stage keeps the consumer's existing defaults. A present stage,
including an empty list, is authoritative: its candidates are tried in the
declared order and there is no fallback to an unrelated model. Every registry
lookup goes through :mod:`umrs.orchestrator.registry_route`, so the sensitive-
project admission gate remains the only route to an endpoint.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def load_site_config() -> Any:
    """Return the running site config, or ``None`` when no site file exists."""
    from umrs.orchestrator.site_config import get_site_config

    try:
        return get_site_config()
    except FileNotFoundError:
        return None


def configured_roles(stage: str) -> tuple[str, ...] | None:
    """The ordered roles for *stage*, or ``None`` when the stage is absent."""
    try:
        config = load_site_config()
    except Exception:  # an unreadable map must not select another model
        logger.warning(
            "site config unavailable: knowledge service roles unresolved", exc_info=True
        )
        return ()
    return _roles_from_config(config, stage)


def _roles_from_config(config: Any, stage: str) -> tuple[str, ...] | None:
    extra = getattr(config, "extra", None)
    if not isinstance(extra, dict) or "service_roles" not in extra:
        return None
    mapping = extra["service_roles"]
    if not isinstance(mapping, dict):
        return ()
    if stage not in mapping:
        return None
    return _role_names(mapping[stage])


def _role_names(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(role for entry in raw if (role := str(entry).strip()))


def _row_names(row: Any) -> set[str]:
    from umrs.orchestrator import registry_route

    return {
        name
        for name in (getattr(row, "model", None), registry_route.served_name(row))
        if name
    }


def _row_rank(
    row: Any,
    preferred: list[set[str]],
    avoided: set[str],
    *,
    mapped: bool,
) -> int | None:
    names = _row_names(row)
    for index, role_names in enumerate(preferred):
        if names & role_names:
            return index
    if mapped:
        return None
    return len(preferred) + 1 if names & avoided else len(preferred)


def resolve_service_role_candidates(
    project_id: str,
    stage: str,
    *,
    role: str,
    default_roles: tuple[str, ...] = (),
    avoid_roles: tuple[str, ...] = (),
    rows: Any = None,
) -> list[Any]:
    """Return admitted rows in site-configured role order.

    ``default_roles`` and ``avoid_roles`` preserve a consumer's existing
    ranking when *stage* is not configured. Once configured, only rows named
    by that stage are returned. ``RegistryRouteRefused`` deliberately
    propagates to the consumer's existing named-skip handling.
    """
    from umrs.orchestrator import registry_route

    configured = configured_roles(stage)
    mapped = configured is not None
    roles = configured if mapped else default_roles
    preferred = [registry_route.wanted_names(name) for name in roles]
    avoided: set[str] = set()
    if not mapped:
        for name in avoid_roles:
            avoided.update(registry_route.wanted_names(name))
    candidates = registry_route.resolve_candidates(project_id, role=role, rows=rows)
    ranked: list[tuple[int, int, Any]] = []
    for position, row in enumerate(candidates):
        rank = _row_rank(row, preferred, avoided, mapped=mapped)
        if rank is not None:
            ranked.append((rank, position, row))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [row for _rank, _position, row in ranked]
