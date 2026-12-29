"""This site's capability record and its check-up (ADR-141 D-3, D-4).

Three routes beside ``GET /umrs/sites/me``:

- ``GET /umrs/sites/me/capabilities`` serves, to any verified caller, the
  site's execution flags (ADR-139 D-7) and its one measured capability
  record. The status is ``never`` without a record, ``stale`` when the record
  is older than ``UMRS_SITE_CHECKUP_MAX_AGE_DAYS`` (default 0: never stale)
  and ``measured`` otherwise. A stale record is served with its mark, not
  withheld.
- ``POST /umrs/sites/me/checkup`` runs the login-node survey on the site's
  remote step lane, stores the record in place of the earlier one, starts the
  round that measures one compute node of each declared partition and answers
  with the same body. It is an admin's own act: a request marked as an agent
  or made inside a work level is refused (D-4: never on an agent's request
  alone). The store is read once before the survey starts, so a server whose
  database does not answer refuses at once instead of after a survey of up to
  three minutes. A survey that could not read the scheduler's partitions is
  refused and the earlier record is kept.
- ``GET /umrs/sites/me/capabilities/drift`` answers, to an admin in person
  only, the drift report: the site's declared profile beside the stored
  record (ADR-141 slice 6). It quotes declared values, which are not public
  at every site, so it is refused as the check-up is: to a caller who is not
  an admin and to a request marked as an agent or made inside a work level.
  Nothing is stored and nothing is measured. A store that is missing or does
  not answer is the typed refusal, never status ``never``; a site declaration
  that cannot be read answers no partition and says ``unreadable``.

One round runs at a time. A check-up is refused while a round runs and for a
short time after one started; the rule is read before the survey and applied
again by the store when the round is written. The request never waits for a
job: the answer holds each partition's compute entry as ``pending`` (or as
not measured, with its reason) and a later read shows what the round stored.

The body of the first two routes holds only what the capability record and
the flags hold. Nothing of ``site.yaml`` is copied into it: measured facts and flags never carry a key
path, a login or a host name. The round's private progress (its id, work
directories and job ids) is never served.

Refusals reuse registered codes: ``scopeidentity.unauthorized`` (no verified
caller), ``auth.admin_required``, ``hpcaccess.person_required``,
``projects.unavailable`` (no store, or a store that does not answer, as the
site account store answers), ``workflows.lane_unavailable`` (no remote step
lane), ``workflows.conflict`` (a round is running or ran a short time ago)
and ``workflows.bad_gateway`` (the cluster's survey failed, was unreadable or
lacks the partitions, or the round could not start).

``resume_round_at_boot`` is the server's boot hook: a round that the stored
progress says is running belongs to a server that stopped, and is chased to
its end in a daemon thread. It lives here, beside the seams it shares with
the route, so that it loads without the model server's own imports.

Every refusal detail is a fixed sentence. The text of an exception goes to the
server log only: through the executor it can hold the whole ssh command line
(key path, service login, login host, helper path).
"""

from __future__ import annotations

import logging
import os
import threading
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

#: What the round rule answers, and the fixed sentence of each refusal.
_BLOCKED = {
    "running": (
        "a site check-up is already running; read its progress on the "
        "capabilities route"
    ),
    "too_soon": "a site check-up ran a short time ago; try again in a few minutes",
}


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


def _record(
    site_name: str,
    survey: dict[str, Any],
    flags: dict[str, bool],
    compute: dict[str, dict[str, Any]],
) -> dict:
    from umrs.server.site_checkup import build_record

    return build_record(
        site_name, survey, flags, measured_at=_utc_text(_now()), compute=compute
    )


def _drift(site: Any, record: dict[str, Any] | None, status: str) -> dict[str, Any]:
    """The drift report: the declared profile beside the stored record."""
    from umrs.server.site_drift import drift_report

    return drift_report(site, record, status=status)


def _is_stale(record: dict[str, Any], max_age_days: float) -> bool:
    from umrs.server.site_checkup import is_stale

    return is_stale(record, now=time.time(), max_age_days=max_age_days)


def _now() -> float:
    return time.time()


def _round_block(progress: dict[str, Any] | None, now: float) -> str:
    """ "" when a round may start, else ``running`` or ``too_soon``."""
    from umrs.server.site_checkup_round import round_block

    return round_block(progress, now=now)


def _targets(site: Any, survey: dict[str, Any]) -> list[Any]:
    """The declared partitions a round measures, each with its job request."""
    from umrs.server.site_checkup import compute_targets

    return compute_targets(site, survey)


def _initial_compute(
    targets: list[Any], earlier: dict[str, Any] | None
) -> dict[str, dict[str, Any]]:
    from umrs.server.site_checkup import initial_compute

    return initial_compute(targets, earlier)


def _initial_progress(
    targets: list[Any], *, started_by: str, now: float
) -> dict[str, Any]:
    """The private progress of a new round, under a new round id."""
    from umrs.server.site_checkup_round import initial_progress, new_round_id

    return initial_progress(
        new_round_id(), targets, started_by=started_by, started_at=now
    )


def _run_round_thread(
    executor: Any, store: Any, targets: list[Any], round_id: str
) -> Any:
    from umrs.server.site_checkup_round import start_round_thread

    return start_round_thread(executor, store, targets, round_id)


def _not_measured(
    record: dict[str, Any], partition: str, reason: str, at: str
) -> dict[str, Any]:
    from umrs.server.site_checkup import with_not_measured

    return with_not_measured(record, partition, reason, at=at)


def _interrupted(record: dict[str, Any], partition: str, at: str) -> dict[str, Any]:
    return _not_measured(record, partition, "interrupted", at)


def _resume_round(executor: Any, store: Any) -> None:
    """Chase the round the store holds to its end; nothing is submitted."""
    from umrs.server.site_checkup_round import resume_round

    resume_round(executor, store)


def _resume_round_thread(executor: Any, store: Any) -> threading.Thread:
    thread = threading.Thread(
        target=_resume_round,
        args=(executor, store),
        name="umrs-site-checkup",
        daemon=True,
    )
    thread.start()
    return thread


# ── helpers ──────────────────────────────────────────────────────────────


def _utc_text(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


#: The acts of an admin in person: the venue rule's surface label of each,
#: with its two fixed refusal sentences (not an admin, not a person).
_CHECKUP_SURFACE = "http_site_checkup"
_DRIFT_SURFACE = "http_site_drift"
_PERSON_ACTS = {
    _CHECKUP_SURFACE: (
        "a site check-up requires an admin",
        (
            "a site check-up is a person's own act: run the check-up "
            "command yourself, not through the assistant"
        ),
    ),
    _DRIFT_SURFACE: (
        "the site drift report requires an admin",
        (
            "the site drift report is for a person: run the drift "
            "command yourself, not through the assistant"
        ),
    ),
}


def _require_admin_person(
    request: Request, caller: Any, surface: str = _CHECKUP_SURFACE
) -> None:
    """A check-up, or a read of the drift report, is an admin's own act
    (ADR-141 D-4, D-5).

    The venue rule applies after the credential says admin, as on the ops
    routes. An agent-marked or scoped request is refused whatever its role.
    """
    from umrs.shared.compat_names import is_agent_request, is_scoped_request

    from .admin_auth import require_venue_admin

    not_admin, not_person = _PERSON_ACTS[surface]
    if not caller.is_admin:
        raise_typed(PlatformError.auth("admin_required", not_admin))
    require_venue_admin(caller.user_id, surface)
    if is_agent_request(request.headers) or is_scoped_request(request.headers):
        raise_typed(PlatformError.hpcaccess("person_required", not_person))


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


def _ready_store() -> tuple[Any, dict[str, Any] | None, dict[str, Any] | None]:
    """The store with its record and its round progress, before the survey.

    The survey takes up to three minutes; a store that is missing, unreachable
    or without its table or round column refuses the check-up before that
    time is spent.
    """
    earlier = progress = None
    try:
        store = _store()
        if store is not None:
            earlier, progress = store.get(), store.progress()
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
    return store, earlier, progress


def _drift_record() -> dict[str, Any] | None:
    """The stored record for the drift report, or None when none is stored.

    A store that is missing or does not answer is refused as ``_ready_store``
    refuses it: reading it as "no record" would say that no check-up was ever
    run. The round's progress is not read.
    """
    try:
        store = _store()
        record = store.get() if store is not None else None
    except Exception as exc:  # unreachable database, missing table
        logger.warning("site drift: the store did not answer", exc_info=True)
        _refuse_no_store(
            "site capability store unavailable: the database did not answer; "
            "no drift report was made",
            exc,
        )
    if store is None:
        _refuse_no_store(
            "site capability store unavailable: this server has no database"
        )
    return record


def _refuse_blocked(block: str) -> None:
    """Refuse when the round rule answered ``running`` or ``too_soon``."""
    if block in _BLOCKED:
        raise_typed(PlatformError.workflows("conflict", _BLOCKED[block]))


def _needs_jobs(targets: list[Any]) -> bool:
    """Whether a target is to be measured by a job (it has no refusal)."""
    return any(not target.refusal for target in targets)


def _start_round(
    store: Any, record: dict[str, Any], progress: dict[str, Any], now: float
) -> None:
    """Write the record and the round's progress in the store's one statement.

    The store applies the round rule again: a round that started during the
    survey refuses this one and nothing is written. A failed write is the
    typed "no store" refusal.
    """
    try:
        outcome = store.start_round(record, progress, now=now)
    except Exception as exc:  # the database went away after the probe
        logger.warning("site check-up: the record was not stored", exc_info=True)
        _refuse_no_store(
            "site capability store unavailable: the measured record was not stored",
            exc,
        )
    _refuse_blocked(outcome)


def _close_unstarted(store: Any, round_id: str, targets: list[Any], now: float) -> None:
    """End a round whose thread did not start: no job was submitted.

    Each entry that waited for a job reads ``interrupted`` and the progress
    reads done, so the next check-up is not held back by a round nobody runs.
    """
    at = _utc_text(now)

    def change(record: dict, progress: dict) -> tuple[dict, dict]:
        for target in targets:
            if not target.refusal:
                record = _interrupted(record, target.partition, at)
        return record, {**progress, "state": "done"}

    try:
        store.amend(round_id, change)
    except Exception:  # the round then ends when it expires
        logger.warning("site check-up: the round was not closed", exc_info=True)


def _chase(
    executor: Any, store: Any, targets: list[Any], round_id: str, now: float
) -> None:
    """Start the thread that runs the round's jobs; the request does not wait."""
    try:
        _run_round_thread(executor, store, targets, round_id)
    except Exception as exc:  # no thread: the round has nobody to run it
        logger.warning("site check-up: the round did not start", exc_info=True)
        _close_unstarted(store, round_id, targets, now)
        raise_typed(
            PlatformError.workflows(
                "bad_gateway",
                "the site check-up stored the login part but could not start "
                "its compute jobs; run the check-up again later",
            ),
            cause=exc,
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


# ── boot ─────────────────────────────────────────────────────────────────


def _running_round() -> tuple[Any, str]:
    """The store and the id of the round it says is running, else ``(None, "")``.

    A store that does not build or does not answer is logged and reads as no
    round: the boot goes on.
    """
    try:
        store = _store()
        progress = store.progress() if store is not None else None
    except Exception:  # boot must survive the check-up round
        logger.warning("site check-up round not resumed", exc_info=True)
        return None, ""
    if not isinstance(progress, dict) or progress.get("state") != "running":
        return None, ""
    return store, str(progress.get("round") or "")


def _pending(record: Any) -> list[str]:
    """The partitions whose compute entry still waits for its job."""
    compute = record.get("compute") if isinstance(record, dict) else None
    if not isinstance(compute, dict):
        return []
    return [
        name
        for name, entry in compute.items()
        if isinstance(entry, dict) and entry.get("state") == "pending"
    ]


def _close_unchased(store: Any, round_id: str, reason: str) -> None:
    """End a running round that nobody follows, through the store alone.

    Each entry still pending is stored as not measured with *reason* (earlier
    measured facts are kept, as for every soft reason) and the progress reads
    done, so a read does not show a job being awaited and the next check-up
    is not held back. No job is cancelled here: without the lane there is no
    way to, and each job ends at its own time limit and deadline.
    """
    at = _utc_text(_now())

    def change(record: dict, progress: dict) -> tuple[dict, dict]:
        for partition in _pending(record):
            record = _not_measured(record, partition, reason, at)
        return record, {**progress, "state": "done"}

    try:
        store.amend(round_id, change)
    except Exception:  # the round then ends when it expires
        logger.warning("site check-up: the round was not closed", exc_info=True)


def resume_round_at_boot() -> threading.Thread | None:
    """Follow the round a stopped server left running; never raises.

    Without a store, a progress or a running round nothing is done. With a
    running round the step lane is built and the round is chased in a daemon
    thread. A lane that does not build closes the round as ``unreachable``
    and a thread that does not start closes it as ``interrupted``; the cause
    goes to the log only.
    """
    store, round_id = _running_round()
    if store is None:
        return None
    try:
        executor = _executor()
    except Exception:  # no lane: nobody can follow the jobs
        logger.warning(
            "site check-up round not resumed: the step lane did not build",
            exc_info=True,
        )
        _close_unchased(store, round_id, "unreachable")
        return None
    try:
        return _resume_round_thread(executor, store)
    except Exception:  # no thread: the round has nobody to run it
        logger.warning(
            "site check-up round not resumed: its thread did not start",
            exc_info=True,
        )
        _close_unchased(store, round_id, "interrupted")
        return None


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

    The login part is measured during the request. The compute part is
    measured by a round of jobs after the answer: its entries read pending.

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
    store, earlier, progress = _ready_store()
    _refuse_blocked(_round_block(progress, _now()))
    executor = _lane_executor()
    survey = _measured(executor)
    site = _load_site()
    flags = _flags(site)
    targets = _targets(site, survey)
    compute = _initial_compute(targets, earlier)
    record = _record(_site_name(site) or "", survey, flags, compute)
    now = _now()
    progress = _initial_progress(targets, started_by=caller.user_id, now=now)
    jobs = _needs_jobs(targets)
    if not jobs:
        # Nothing to submit: the round is written already ended.
        progress["state"] = "done"
    _start_round(store, record, progress, now)
    logger.info(
        "site check-up stored: site=%s by=%s digest=%s round=%s jobs=%s",
        record.get("site"),
        caller.user_id,
        record.get("digest"),
        progress.get("round"),
        jobs,
    )
    if jobs:
        _chase(executor, store, targets, str(progress.get("round") or ""), now)
    return _body(site, flags, record)


@router.get("/me/capabilities/drift")
def site_drift(request: Request) -> dict[str, Any]:
    """The drift report: this site's declared profile beside its record.

    Read only: nothing is stored, measured or granted.

    # auth: verified
    # Admin only, and the admin's own act (see _require_admin_person).
    """
    caller = get_caller_scope(request)
    if not caller.user_id:
        raise_typed(
            PlatformError.scopeidentity(
                "unauthorized", "verified identity required for the site drift report"
            )
        )
    _require_admin_person(request, caller, _DRIFT_SURFACE)
    record = _drift_record()
    return _drift(_load_site(), record, _status(record))
