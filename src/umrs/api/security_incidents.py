"""Admin surface for Security Watch incidents (ADR-088 S-D61b, W3 precondition).

Deliberately outside the general gateway route map: the operator CLI reaches
UMRS directly with the shared admin credential. There is no route that
acknowledges, releases or executes a shadow action.

The one write is a human label on a shadow action (append-only). A label is a
measurement: it changes no incident, no admission and no notification, and it
writes no audit event, because the watch's own model reads audit events and
must never learn a verdict. The label and precision routes take an admin
bearer token or a signed gateway identity; an unsigned admin flag is refused
whatever the server's trust mode, and the venue rule (``UMRS_VENUE_ADMIN``) is
checked on the route itself.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from umrs.admin import venue_admin
from umrs.security_watch.incidents import MAX_LABEL_NOTE, IncidentStore
from umrs.security_watch.precision import precision_report
from umrs.security_watch.rules import SEVERITIES

from . import _verified_headers
from .admin_auth import require_session_admin
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/admin/security", tags=["admin-security"])


def _store(request: Request) -> IncidentStore:
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        raise HTTPException(
            status_code=503, detail="security incident store unavailable"
        )
    return IncidentStore(pool=pool)


def _unavailable(exc: Exception) -> None:
    raise HTTPException(
        status_code=503, detail="security incident store unavailable"
    ) from exc


@router.get("/incidents", response_model=dict[str, Any])
def list_security_incidents(
    request: Request,
    admin: Annotated[str, Depends(require_session_admin)],
    venue: Annotated[str, Query(max_length=96)] = "",
    rule_id: Annotated[str, Query(max_length=64)] = "",
    severity: Annotated[str, Query(max_length=16)] = "",
    limit: Annotated[int, Query(ge=1)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Newest incidents; no content fields. # auth: admin(jwt|verified-admin)"""
    del admin
    if severity and severity not in SEVERITIES:
        raise HTTPException(status_code=400, detail="unknown incident severity")
    try:
        rows = _store(request).list(
            venue=venue.strip(),
            rule_id=rule_id.strip(),
            severity=severity,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:  # noqa: BLE001 — database failures become one typed 503
        _unavailable(exc)
    return {"incidents": [row.as_dict() for row in rows], "count": len(rows)}


@router.get("/incidents/{incident_id}", response_model=dict[str, Any])
def get_security_incident(
    incident_id: str,
    request: Request,
    admin: Annotated[str, Depends(require_session_admin)],
) -> dict[str, Any]:
    """One incident and its shadow-only proposals. # auth: admin(jwt|verified-admin)"""
    del admin
    store = _store(request)
    try:
        row = store.get(incident_id)
        if row is None:
            raise HTTPException(status_code=404, detail="security incident not found")
        actions = store.actions_for(incident_id)
        enrichment = store.enrichment_for(incident_id)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 — database failures become one typed 503
        _unavailable(exc)
    return {
        **row.as_dict(),
        "shadow_actions": [action.as_dict() for action in actions],
        "enrichment": enrichment.as_dict() if enrichment is not None else None,
    }


class LabelBody(BaseModel):
    """A verdict and an optional note. Who and when are the server's to say."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["correct", "wrong", "unclear"]
    note: str = Field(default="", max_length=MAX_LABEL_NOTE)


def _require_signed_identity(
    uid: str | None, pid: str | None, is_admin: str | None, sig: str | None
) -> None:
    """Without a bearer token the gateway identity must be signed, always."""
    signed = _verified_headers.verified_headers_trusted(
        strict=True,
        secret=_verified_headers.handshake_secret(),
        presented_hmac=(sig or "").strip() or None,
        user_id=uid,
        project_id=pid,
        is_admin=(is_admin or "").strip() == "true",
    )
    if not signed:
        raise_typed(
            PlatformError.companionvenue(
                "unauthorized",
                "labels need an admin bearer token or a signed gateway admin identity",
            )
        )


def _require_venue_admin(admin: str) -> None:
    """The venue rule on the route itself, not only in the middleware."""
    role = venue_admin.checked_role(admin, "security_label")
    if role == venue_admin.ADMIN or venue_admin.venue_admin_mode() != "enforce":
        return
    if role == venue_admin.UNKNOWN:
        raise HTTPException(status_code=503, detail="the user record is unreadable")
    raise_typed(PlatformError.companionvenue("forbidden", "not an admin at this venue"))


def require_label_admin(
    authorization: str | None = Header(None),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
) -> str:
    """The labelling admin's user id, else a typed 401/403."""
    from .endpoints import _jwt_claims

    identity = (x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac)
    if _jwt_claims(authorization, required=False) is None:
        _require_signed_identity(*identity)
    admin = require_session_admin(authorization, *identity)
    _require_venue_admin(admin)
    return admin


@router.post(
    "/incidents/{incident_id}/actions/{action_id}/label",
    response_model=dict[str, Any],
    status_code=201,
)
def label_shadow_action(
    incident_id: str,
    action_id: str,
    body: LabelBody,
    request: Request,
    admin: Annotated[str, Depends(require_label_admin)],
) -> dict[str, Any]:
    """Append one human label; switches nothing. # auth: admin(jwt|signed-admin)+venue"""
    store = _store(request)
    try:
        label = store.label_action(
            incident_id=incident_id,
            action_id=action_id,
            verdict=body.verdict,
            labelled_by=admin,
            note=body.note,
        )
    except Exception as exc:  # noqa: BLE001 — database failures become one typed 503
        _unavailable(exc)
    if label is None:
        raise HTTPException(status_code=404, detail="shadow action not found")
    return label.as_dict()


@router.get("/incidents/{incident_id}/labels", response_model=dict[str, Any])
def list_shadow_action_labels(
    incident_id: str,
    request: Request,
    admin: Annotated[str, Depends(require_label_admin)],
) -> dict[str, Any]:
    """Every label of one incident, oldest first. # auth: admin(jwt|signed-admin)+venue"""
    del admin
    try:
        labels = _store(request).labels_for(incident_id)
    except Exception as exc:  # noqa: BLE001 — database failures become one typed 503
        _unavailable(exc)
    return {"labels": [label.as_dict() for label in labels], "count": len(labels)}


@router.get("/precision", response_model=dict[str, Any])
def shadow_precision(
    request: Request,
    admin: Annotated[str, Depends(require_label_admin)],
    venue: Annotated[str, Query(max_length=96)] = "",
) -> dict[str, Any]:
    """Measured precision per action type. # auth: admin(jwt|signed-admin)+venue"""
    del admin
    try:
        report = precision_report(_store(request), venue=venue.strip())
    except Exception as exc:  # noqa: BLE001 — database failures become one typed 503
        _unavailable(exc)
    return report
