"""Check a gateway-signed admin identity against this venue's user record.

Many routes read the signed admin header themselves. This middleware runs
before all of them (mode: ``umrs.admin.venue_admin``). In ``enforce`` it
refuses the request instead of clearing the flag: the signed project may have
been granted only because the caller was an admin.
"""

from __future__ import annotations

from fastapi import Request
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

from umrs.admin import venue_admin

from . import _verified_headers

#: Every spelling some route reads as true.
_TRUE = frozenset({"1", "true", "yes", "on"})


def _presented_admin(request: Request) -> str:
    """The user id of an admin identity the routes would accept (signed, or
    unsigned outside strict mode), else "". What they refuse is left to them,
    so a bad signature is their 401 as before."""
    headers = request.headers
    if (headers.get("x-verified-is-admin") or "").strip().lower() not in _TRUE:
        return ""
    user_id = (headers.get("x-user-id") or "").strip()
    signed = _verified_headers.verified_headers_trusted(
        strict=_verified_headers._strict_mode_env(),
        secret=_verified_headers.handshake_secret(),
        presented_hmac=(headers.get("x-verified-hmac") or "").strip() or None,
        user_id=user_id,
        project_id=(headers.get("x-verified-project-id") or "").strip(),
        is_admin=True,
    )
    return user_id if signed else ""


def _is_standing_lookup(request: Request) -> bool:
    """The gateway's own question "what is this caller here?". It is signed
    with the credential's role and answers the caller's own row only."""
    return (
        request.method == "GET"
        and request.url.path.rstrip("/") == "/umrs/projects"
        and request.query_params.getlist("standing_only") == ["true"]
    )


def _refusal(role: str) -> JSONResponse:
    if role == venue_admin.UNKNOWN:
        status, code, text = 503, "venue_role_unavailable", "the user record is unreadable"
    else:
        status, code, text = 403, "venue_admin_required", "not an admin at this venue"
    return JSONResponse(
        status_code=status, content={"detail": {"error": code, "message": text}}
    )


class VenueAdminMiddleware(BaseHTTPMiddleware):
    """Refuse a signed admin identity whose record here is not an admin."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        mode = venue_admin.venue_admin_mode()
        user_id = "" if mode == "off" else _presented_admin(request)
        if user_id and not _is_standing_lookup(request):
            role = await run_in_threadpool(
                venue_admin.checked_role, user_id, "gateway_header"
            )
            if mode == "enforce" and role != venue_admin.ADMIN:
                return _refusal(role)
        return await call_next(request)


__all__ = ["VenueAdminMiddleware"]
