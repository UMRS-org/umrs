"""Release state of run-started endpoints in the endpoint API (ADR-123 slice 2).

* :func:`release_fields_for`: the ``release`` (``run`` | ``kept`` |
  ``releasing`` | None) and ``run_leases`` (count) of each row, from the
  registry's run-release store by physical job, plus ``started_by_run`` (the
  run that started it) only for a viewer who manages the row: its owner, an
  admin, or a member of its project allowed to manage it. A user of a row
  shared with them from another project sees no run id.
* :func:`keep_run_endpoint`: ``POST /endpoints/{job_id}/keep``'s state
  change, after the route's identity, lookup and owner checks.
* :func:`adopt_reused`: a provision answered with a run-started row (warm
  reuse, shared reuse, an in-flight dedupe) for a caller that is not a
  workflow's ensure keeps the row: a person who reuses it is never cut off
  when the run ends (its finite window still bounds the cost).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from ..orchestrator.endpoint_access import endpoint_owner_id, may_manage
from ..orchestrator.run_release_store import (
    RUN,
    STARTED_BY_RUN_KEY,
    RunReleasing,
    physical_job_id,
)
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)


def viewer_manages(
    endpoint: Any, *, project_id: str | None, user_id: Any, is_admin: Any
) -> bool:
    """Owner, admin, or a project member allowed to manage the row."""
    if is_admin is True:
        return True
    user = user_id if isinstance(user_id, str) else ""
    if user and endpoint_owner_id(endpoint) == user:
        return True
    return (
        project_id is not None
        and endpoint.project_id == project_id
        and may_manage(endpoint, user_id=user or None, is_admin=False)
    )


def _views(registry: Any, endpoints: list[Any]) -> dict[str, tuple[str, int]]:
    """Store views by physical job; a store error shows no release state."""
    try:
        return registry.run_release.views({physical_job_id(e) for e in endpoints})
    except Exception as exc:  # noqa: BLE001 - a listing never fails on it
        logger.warning("run release state unavailable: %s", exc)
        return {}


def release_fields_for(
    registry: Any,
    endpoints: Iterable[Any],
    *,
    project_id: str | None,
    user_id: Any,
    is_admin: Any,
) -> list[dict[str, Any]]:
    """Per row (same order): ``release``, ``run_leases`` and, for a viewer
    who manages the row, ``started_by_run``."""
    rows = list(endpoints)
    views = _views(registry, rows)
    out: list[dict[str, Any]] = []
    for row in rows:
        state, leases = views.get(physical_job_id(row), (None, 0))
        fields: dict[str, Any] = {"release": state, "run_leases": leases}
        tag = (row.metadata or {}).get(STARTED_BY_RUN_KEY)
        if tag and viewer_manages(
            row, project_id=project_id, user_id=user_id, is_admin=is_admin
        ):
            fields["started_by_run"] = str(tag)
        out.append(fields)
    return out


def refuse_unless_owner(endpoint: Any, *, user_id: Any, is_admin: Any) -> None:
    """Keep hands the run's cost to the owner: only the owner or an admin
    (stricter than the lifecycle rule, which lets project members act)."""
    if is_admin is True:
        return
    owner = endpoint_owner_id(endpoint)
    if owner and isinstance(user_id, str) and owner == user_id:
        return
    raise_typed(
        PlatformError.endpoints(
            "forbidden",
            "only the endpoint's owner or an admin may keep it past its run",
        )
    )


def _conflict(reason: str, message: str, cause: Exception | None = None) -> None:
    """409 whose message leads with a stable reason token (the error code
    header stays ``endpoints.conflict``; no new wire code)."""
    raise_typed(
        PlatformError.endpoints("conflict", f"{reason}: {message}", reason=reason),
        cause=cause,
    )


def keep_run_endpoint(registry: Any, endpoint: Any, *, actor: str) -> dict[str, Any]:
    """Turn a run-started row's release ``run`` into ``kept`` (idempotent).

    409 ``not_run_started`` when no run release covers the row, 409
    ``no_window`` when the row has no hard deadline (kept rows stay finite),
    409 ``endpoint_releasing`` once the janitor claimed it."""
    from ..orchestrator.serve_window import is_hard_deadline

    store = registry.run_release
    job = physical_job_id(endpoint)
    not_started = f"{endpoint.job_id} was not started by a run; nothing to keep"
    row = store.get(job)
    if row is None:
        _conflict("not_run_started", not_started)
    if not is_hard_deadline(endpoint):
        _conflict("no_window", f"{endpoint.job_id} has no serving window to keep")
    try:
        state = store.keep(job, actor, "kept")
    except RunReleasing as exc:
        _conflict(
            "endpoint_releasing", f"{endpoint.job_id} is already being stopped", exc
        )
    if state is None:
        _conflict("not_run_started", not_started)
    kept = store.get(job) or row
    return {
        "job_id": endpoint.job_id,
        "started_by_run": row.started_by_run,
        "execution_id": row.started_by_run,
        "release": state,
        "kept_by": kept.kept_by,
        "owner_id": row.owner_id,
        "project_id": row.project_id,
    }


#: ``reason`` of a row kept because someone else reused it.
REUSED = "reused"


def _adopt(registry: Any, job_id: str, user: str) -> None:
    endpoint = registry.get_by_job_id(job_id)
    if endpoint is None:
        return
    store = registry.run_release
    job = physical_job_id(endpoint)
    row = store.get(job)
    if row is None or row.state != RUN:
        return
    try:
        store.keep(job, user, REUSED)
    except RunReleasing:
        return  # too late: the reuse answer names a row being stopped
    logger.info("run-started endpoint %s reused by %s; kept past its run", job, user)


def adopt_reused(registry: Any, job_id: Any, request: Any, user: Any) -> None:
    """Keep a ``release: run`` row handed to a caller that is not a run's
    ensure (``request._run_started`` unset). Never raises."""
    if not job_id or getattr(request, "_run_started", False) is True:
        return
    try:
        _adopt(registry, str(job_id), user if isinstance(user, str) else "")
    except Exception as exc:  # noqa: BLE001 - a reuse never fails on it
        logger.warning("run release: adoption of %s not recorded: %s", job_id, exc)
