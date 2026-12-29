"""This site's capability record and its check-up (ADR-141 D-3, D-4).

Two routes beside ``GET /umrs/sites/me``:

- ``GET /umrs/sites/me/capabilities`` serves, to any verified caller, the
  site's execution flags (ADR-139 D-7) and its one measured capability
  record. The status is ``never`` without a record, ``stale`` when the record
  is older than ``UMRS_SITE_CHECKUP_MAX_AGE_DAYS`` (default 0: never stale)
  and ``measured`` otherwise. A stale record is served with its mark, not
  withheld.
- ``POST /umrs/sites/me/checkup`` runs the login-node survey on the site's
  remote step lane, stores the record in place of the earlier one and answers
  with the same body. It is an admin's own act: a request marked as an agent
  or made inside a work level is refused (D-4: never on an agent's request
  alone). The store is read once before the survey starts, so a server whose
  database does not answer refuses at once instead of after a survey of up to
  three minutes. A survey that could not read the scheduler's partitions is
  refused and the earlier record is kept.

The body holds only what the capability record and the flags hold. Nothing of
``site.yaml`` is copied into it: measured facts and flags never carry a key
path, a login or a host name.

Refusals reuse registered codes: ``scopeidentity.unauthorized`` (no verified
caller), ``auth.admin_required``, ``hpcaccess.person_required``,
``projects.unavailable`` (no store, or a store that does not answer, as the
site account store answers), ``workflows.lane_unavailable`` (no remote step
lane) and ``workflows.bad_gateway`` (the cluster's survey failed, was
unreadable or lacks the partitions).

Every refusal detail is a fixed sentence. The text of an exception goes to the
server log only: through the executor it can hold the whole ssh command line
(key path, service login, login host, helper path).
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from ._scope_identity import get_caller_scope
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/sites", tags=["sites"])

MAX_AGE_ENV = "UMRS_SITE_CHECKUP_MAX_AGE_DAYS"
STEP_LANE = "slurm-remote"


class SiteCapabilitiesResponse(BaseModel):
    site: str | None = None
    status: str = Field(..., description="measured | stale | never")
    flags: dict[str, bool] = Field(
        default_factory=dict, description="Execution flags (ADR-139 D-7)"
    )
    record: dict[str, Any] | None = Field(
        None, description="The measured capability record, or null before a check-up"
    )


# ── seams ────────────────────────────────────────────────────────────────
# Each seam imports its module when called, so a test replaces the seam and a
# server without one of the modules still imports this router.


def _load_site() -> Any:
    from .sites import _load_site as load

    return load()


def _store() -> Any:
    """This venue's capability store, or None when there is no database."""
    from umrs.server.site_capability_store import get_site_capability_store

    return get_site_capability_store()


def _flags(site: Any) -> dict[str, bool]:
    from umrs.server.site_checkup import execution_flags

    return execution_flags(site)


def _lane_available() -> bool:
    from umrs.server.step_trust import hpc_lane_available

    return hpc_lane_available()


def _executor() -> Any:
    from umrs.server.step_executor import build_step_executor

    return build_step_executor(name=STEP_LANE)


def _survey(executor: Any) -> dict[str, Any]:
    from umrs.server.site_checkup import run_login_survey

    return run_login_survey(executor)


def _usable(survey: dict[str, Any]) -> bool:
    """Whether the survey holds enough to stand in place of the earlier record."""
    from umrs.server.site_checkup import survey_is_usable

    return survey_is_usable(survey)


def _checkup_error() -> type[Exception]:
    from umrs.server.site_checkup import CheckupError

    return CheckupError


def _record(site_name: str, survey: dict[str, Any], flags: dict[str, bool]) -> dict:
    from umrs.server.site_checkup import build_record

    return build_record(site_name, survey, flags, measured_at=_utc_now())


def _is_stale(record: dict[str, Any], max_age_days: float) -> bool:
    from umrs.server.site_checkup import is_stale

    return is_stale(record, now=time.time(), max_age_days=max_age_days)


# ── helpers ──────────────────────────────────────────────────────────────


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _max_age_days() -> float:
    """The site's stated record age in days; unset, unreadable or <= 0 is 0."""
    try:
        days = float(os.environ.get(MAX_AGE_ENV, "").strip() or 0)
    except ValueError:
        logger.warning("%s is not a number; records are never stale", MAX_AGE_ENV)
        return 0.0
    return days if days > 0 else 0.0


def _status(record: dict[str, Any] | None) -> str:
    if record is None:
        return "never"
    days = _max_age_days()
    if days > 0 and _is_stale(record, days):
        return "stale"
    return "measured"


def _site_name(site: Any) -> str | None:
    return str(getattr(site, "name", "") or "") or None


def _body(
    site: Any, flags: dict[str, bool], record: dict[str, Any] | None
) -> SiteCapabilitiesResponse:
    return SiteCapabilitiesResponse(
        site=_site_name(site), status=_status(record), flags=flags, record=record
    )


def _require_admin_person(request: Request, caller: Any) -> None:
    """A check-up is an admin's own act (ADR-141 D-4).

    The venue rule applies after the credential says admin, as on the ops
    routes. An agent-marked or scoped request is refused whatever its role.
    """
    from umrs.shared.compat_names import is_agent_request, is_scoped_request

    from .admin_auth import require_venue_admin

    if not caller.is_admin:
        raise_typed(
            PlatformError.auth("admin_required", "a site check-up requires an admin")
        )
    require_venue_admin(caller.user_id, "http_site_checkup")
    if is_agent_request(request.headers) or is_scoped_request(request.headers):
        raise_typed(
            PlatformError.hpcaccess(
                "person_required",
                "a site check-up is a person's own act: run the check-up "
                "command yourself, not through the assistant",
            )
        )


def _refuse_no_store(detail: str, cause: Exception | None = None) -> None:
    raise_typed(PlatformError.projects("unavailable", detail), cause=cause)


def _served_record() -> dict[str, Any] | None:
    """The stored record for a read; None when the store has none or fails.

    The flags need no database, so a read still answers them with status
    ``never`` while the store is down. The cause goes to the log.
    """
    try:
        store = _store()
        return store.get() if store is not None else None
    except Exception:  # any store failure reads as "no record"
        logger.warning("site capabilities: the store did not answer", exc_info=True)
        return None


def _ready_store() -> Any:
    """The store, proven to answer a read, before the survey runs.

    The survey takes up to three minutes; a store that is missing, unreachable
    or without its table refuses the check-up before that time is spent.
    """
    try:
        store = _store()
        if store is not None:
            store.get()
    except Exception as exc:  # unreachable database, missing table
        logger.warning("site check-up: the store did not answer", exc_info=True)
        _refuse_no_store(
            "site capability store unavailable: the database did not answer; "
            "no check-up was run",
            exc,
        )
    if store is None:
        _refuse_no_store(
            "site capability store unavailable: this server has no database"
        )
    return store


def _put(store: Any, record: dict[str, Any]) -> None:
    """Store the record; a failed write is the typed "no store" refusal."""
    try:
        store.put(record)
    except Exception as exc:  # the database went away after the probe
        logger.warning("site check-up: the record was not stored", exc_info=True)
        _refuse_no_store(
            "site capability store unavailable: the measured record was not stored",
            exc,
        )


def _lane_executor() -> Any:
    """The site's remote step executor; refused when no lane is configured."""
    if not _lane_available():
        raise_typed(
            PlatformError.workflows(
                "lane_unavailable",
                "this site has no remote step lane: a check-up has nothing to run on",
            )
        )
    try:
        return _executor()
    except Exception as exc:  # any build failure means no usable lane
        logger.warning("site check-up: the step lane did not build", exc_info=True)
        raise_typed(
            PlatformError.workflows(
                "lane_unavailable",
                "this site's remote step lane is not usable for a check-up",
            ),
            cause=exc,
        )


def _measured(executor: Any) -> dict[str, Any]:
    """The checked, usable survey answer; anything else is a typed refusal."""
    try:
        survey = _survey(executor)
    except _checkup_error() as exc:
        logger.warning("site check-up: the survey failed", exc_info=True)
        raise_typed(
            PlatformError.workflows(
                "bad_gateway", "the site check-up failed; nothing was stored"
            ),
            cause=exc,
        )
    if not _usable(survey):
        logger.warning(
            "site check-up: the survey lacks the partitions; errors=%s",
            survey.get("errors"),
        )
        raise_typed(
            PlatformError.workflows(
                "bad_gateway",
                "the survey could not read the scheduler's partitions; "
                "the earlier record is kept",
            )
        )
    return survey


# ── routes ───────────────────────────────────────────────────────────────


@router.get("/me/capabilities", response_model=SiteCapabilitiesResponse)
def site_capabilities(request: Request) -> SiteCapabilitiesResponse:
    """This site's execution flags and its measured capability record.

    # auth: verified
    # Any verified caller; anonymous refused (see body).
    """
    caller = get_caller_scope(request)
    if not caller.user_id:
        raise_typed(
            PlatformError.scopeidentity(
                "unauthorized", "verified identity required for the site capabilities"
            )
        )
    site = _load_site()
    return _body(site, _flags(site), _served_record())


@router.post("/me/checkup", response_model=SiteCapabilitiesResponse)
def site_checkup(request: Request) -> SiteCapabilitiesResponse:
    """Measure this site now and store the record in place of the earlier one.

    # auth: verified
    # Admin only, and the admin's own act (see _require_admin_person).
    """
    caller = get_caller_scope(request)
    if not caller.user_id:
        raise_typed(
            PlatformError.scopeidentity(
                "unauthorized", "verified identity required for a site check-up"
            )
        )
    _require_admin_person(request, caller)
    store = _ready_store()
    survey = _measured(_lane_executor())
    site = _load_site()
    flags = _flags(site)
    record = _record(_site_name(site) or "", survey, flags)
    _put(store, record)
    logger.info(
        "site check-up stored: site=%s by=%s digest=%s",
        record.get("site"),
        caller.user_id,
        record.get("digest"),
    )
    return _body(site, flags, record)
