"""Resolve the request venue only behind the gateway's signed identity.

The edge derives ``X-UMRS-Venue`` from its trusted path prefix.  The header
is not an authentication credential: it is considered only together with a
valid ``X-Verified-HMAC`` identity tuple, just like the other gateway-added
identity headers.  Unsigned callers retain this server's own venue.
"""

from __future__ import annotations

import contextvars
import os
import re

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

from umrs.config.venues import venue_map, venues_file

from . import _verified_headers

VENUE_HEADER = "x-umrs-venue"
_VENUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_request_venue: contextvars.ContextVar[str] = contextvars.ContextVar(
    "umrs_request_venue", default=""
)


def server_venue() -> str:
    """The venue configured for this UMRS process, or the legacy empty lane."""
    from umrs.orchestrator.site_config import this_site_name

    return this_site_name().strip()


def _edge_identity_is_trusted(request: Request) -> bool:
    """Require a valid signed identity, including its signed admin flag."""
    headers = request.headers
    user_id = (headers.get("x-user-id") or "").strip()
    project_id = (headers.get("x-verified-project-id") or "").strip()
    signature = headers.get("x-verified-hmac")
    if not user_id or not project_id or not signature:
        return False
    is_admin = (headers.get("x-verified-is-admin") or "").strip() == "true"
    return _verified_headers.verified_headers_trusted(
        strict=True,
        secret=_verified_headers.handshake_secret(),
        presented_hmac=signature,
        user_id=user_id,
        project_id=project_id,
        is_admin=is_admin,
    )


def _has_gateway_url(venue: str) -> bool:
    """Use the existing per-venue URL convention as a venue declaration."""
    from umrs.cli.admin.main import venue_gateway_url_env

    return bool(os.environ.get(venue_gateway_url_env(venue), "").strip())


def _declared_venues() -> set[str]:
    """The declarations in the environment, used while there is no venues file."""
    declared = set(_csv_env("UMRS_KNOWN_VENUES"))
    declared.update(_venue_env_values())
    for cluster in _csv_env("UMRS_FRONT_CLUSTERS"):
        declared.update((cluster, f"{cluster}-front"))
    return declared


def _csv_env(name: str) -> list[str]:
    return [item for item in os.environ.get(name, "").split(",") if item.strip()]


def _is_venue_env_key(key: str) -> bool:
    return (
        key.startswith("UMRS_")
        and key.endswith("_VENUE")
        and key != "UMRS_CLAIM_EMPTY_VENUE"
    )


def _venue_env_values() -> set[str]:
    """Venue values and per-venue public URL declarations in the environment."""
    declared = {
        value.strip()
        for key, value in os.environ.items()
        if _is_venue_env_key(key) and value.strip()
    }
    declared.update(
        key[len("UMRS_") : -len("_PUBLIC_GATEWAY_URL")].lower().replace("_", "-")
        for key, value in os.environ.items()
        if key.startswith("UMRS_") and key.endswith("_PUBLIC_GATEWAY_URL") and value.strip()
    )
    return declared


def known_venues() -> set[str]:
    """The venues of the venues file, or the local site and the declared ones."""
    mapped = set(venue_map(server_venue()))
    return mapped if venues_file() else mapped | _declared_venues()


def _is_known_venue(venue: str, local: str) -> bool:
    if venue in venue_map(local):
        return True
    if venues_file():
        return False
    return venue in _declared_venues() or _has_gateway_url(venue)


def resolve_request_venue(request: Request) -> str:
    """Return the trusted edge venue, or this server's own venue."""
    local = server_venue()
    presented = request.headers.get(VENUE_HEADER)
    if presented is None:
        return local
    if not _edge_identity_is_trusted(request):
        return local
    venue = presented.strip()
    if not _VENUE_RE.fullmatch(venue) or not _is_known_venue(venue, local):
        raise HTTPException(
            status_code=400,
            detail=f"unknown_venue: {venue!r} is not configured on this gateway",
        )
    return venue


def request_venue(request: Request) -> str:
    """FastAPI dependency form for routers mounted without the sidecar."""
    cached = getattr(request.state, "venue", None)
    if cached is not None:
        _request_venue.set(cached)
        return cached
    value = resolve_request_venue(request)
    request.state.venue = value
    _request_venue.set(value)
    return value


def current_request_venue() -> str:
    """The resolved venue for the active HTTP request, empty outside that request."""
    return _request_venue.get()


class RequestVenueMiddleware(BaseHTTPMiddleware):
    """Resolve once per request and expose the value to handlers and audits."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        try:
            venue = resolve_request_venue(request)
        except HTTPException as exc:
            # User middleware runs outside FastAPI's exception middleware.
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=exc.headers,
            )
        request.state.venue = venue
        request.scope["venue"] = venue
        token = _request_venue.set(venue)
        try:
            return await call_next(request)
        finally:
            _request_venue.reset(token)


__all__ = [
    "RequestVenueMiddleware",
    "current_request_venue",
    "known_venues",
    "request_venue",
    "resolve_request_venue",
    "server_venue",
]
