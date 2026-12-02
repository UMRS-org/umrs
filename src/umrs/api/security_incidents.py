"""Admin read surface for Security Watch incidents (ADR-088 S-D61b).

Read-only and deliberately outside the general gateway route map: the operator
CLI reaches UMRS directly with the shared admin credential. There is no route
that acknowledges, releases or executes a shadow action.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from umrs.security_watch.incidents import IncidentStore
from umrs.security_watch.rules import SEVERITIES

from .admin_auth import require_session_admin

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
) -> dict[str, Any]:
    """Newest incidents; no content fields. # auth: admin(jwt|verified-admin)"""
    del admin
    if severity and severity not in SEVERITIES:
        raise HTTPException(status_code=400, detail="unknown incident severity")
    try:
        rows = _store(request).list(
            venue=venue.strip(), rule_id=rule_id.strip(), severity=severity, limit=limit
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
