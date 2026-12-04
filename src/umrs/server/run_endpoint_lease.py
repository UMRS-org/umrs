"""A run's interest in the endpoints it uses (ADR-123 slice 2, 2C/2D).

The runner writes interest only; the janitor alone stops rows
(:mod:`umrs.orchestrator.run_release_pass`). A lease is keyed by the
PHYSICAL job (a co-served row's primary), the run's execution id and its
dispatch token (:attr:`ExecutionRecord.dispatch_token`), and is written only
where a release row exists (a ``keep: run`` row a run started): on any other
row :meth:`add_lease` answers ``untracked`` and writes nothing.

* At run start (:func:`lease_key_interest` per key, from the run's endpoint
  plan, ADR-123 slice 3; :func:`lease_run_interest` for a whole step list):
  every usable or starting row of every key of the run, so a row an earlier
  run started is not stopped under this one. ``model``-only steps are left
  out (ADR-123 O9: the router does not route them through the registry).
  The plan drops the lease on a job once the last consumer of every key
  mapped to it is done (:func:`drop_run_lease`).
* At routing (:func:`resolve_leased`): the row a step was routed to. A row
  being released answers ``releasing``: routing is asked again (the claim
  marks the row DRAINING, which routing never picks), at most
  :data:`ROUTING_ATTEMPTS` times, then the step fails by name.
* At run end (:func:`release_run_endpoints`, the runner's ``finally``): the
  dispatch's own leases go; a superseded dispatch never drops its
  successor's (other token).

Every store error is logged and never fails the run: a lease missing only
lets the janitor stop a row sooner, and the finite window bounds the rest.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from umrs.orchestrator.run_release_store import LEASE_RELEASING, physical_job_id

from .step_router import RoutingDecision, StepRouter, StepRoutingError

logger = logging.getLogger(__name__)

#: Routing tries for a step whose chosen row is being released.
ROUTING_ATTEMPTS = 3


def _store() -> Any:
    from umrs.orchestrator.endpoint_registry import get_registry

    return get_registry().run_release


def _registry() -> Any:
    from umrs.orchestrator.endpoint_registry import get_registry

    return get_registry()


def _token(record: Any) -> str:
    return str(getattr(record, "dispatch_token", "") or "")


def _add_lease(job_id: str, record: Any, project_id: str) -> str:
    try:
        return str(
            _store().add_lease(job_id, record.execution_id, _token(record), project_id)
        )
    except Exception as exc:  # noqa: BLE001 - bookkeeping never fails a run
        logger.warning("run lease on %s not recorded: %s", job_id, exc)
        return "error"


# ── run start: interest ──────────────────────────────────────────────────


def _interest_key(spec: Mapping[str, Any], router: StepRouter) -> Any:
    """``(names, variant)`` a routed (not ``model``-only) step leases."""
    from .step_endpoint_ensure import routed_step, step_policy

    step = routed_step(dict(spec))
    if step is None or not (step.requires or step.model_type):
        return None
    names = [
        str(c.get("name")) for c in router.registry_candidates(step) if c.get("name")
    ]
    return (tuple(names), step_policy(spec).variant) if names else None


def _interest_jobs(
    steps: Iterable[Mapping[str, Any]], router: StepRouter, project_id: str
) -> list[str]:
    keys = {key for key in (_interest_key(s, router) for s in steps) if key}
    jobs: list[str] = []
    for names, variant in sorted(keys, key=repr):
        for job in router.usable_job_ids(list(names), project_id, variant):
            if job not in jobs:
                jobs.append(job)
    return jobs


def lease_run_interest(
    steps: Iterable[Mapping[str, Any]],
    router: StepRouter,
    *,
    project_id: str,
    record: Any,
) -> dict[str, str]:
    """Lease every usable row of every key of the run (``job -> answer``)."""
    try:
        jobs = _interest_jobs(steps, router, project_id)
    except Exception as exc:  # noqa: BLE001 - interest is best effort
        logger.warning("run %s: interest leases skipped: %s", record.execution_id, exc)
        return {}
    return {job: _add_lease(job, record, project_id) for job in jobs}


def lease_key_interest(
    names: Iterable[str],
    variant: str | None,
    router: StepRouter,
    *,
    project_id: str,
    record: Any,
) -> dict[str, str]:
    """Lease every usable row of one key (``job -> answer``; ADR-123 slice 3:
    the run's endpoint plan tracks the jobs per key, to drop them once the
    key's last consumer is done)."""
    try:
        jobs = router.usable_job_ids(list(names), project_id, variant)
    except Exception as exc:  # noqa: BLE001 - interest is best effort
        logger.warning("run %s: interest leases skipped: %s", record.execution_id, exc)
        return {}
    return {job: _add_lease(job, record, project_id) for job in jobs}


def drop_run_lease(job_id: str, record: Any) -> None:
    """Drop this dispatch's lease on one job (its last consumer is done);
    never raises (the run-end drop and the janitor cover a miss)."""
    try:
        _store().drop_lease(job_id, record.execution_id, _token(record))
    except Exception as exc:  # noqa: BLE001 - bookkeeping never fails a run
        logger.warning("run lease on %s not dropped: %s", job_id, exc)


def physical_of(job_id: str) -> str:
    """The physical job of a registry row id (itself when no row is known)."""
    try:
        row = _registry().get_by_job_id(job_id)
    except Exception:  # noqa: BLE001 - the id itself is the best guess
        row = None
    return physical_job_id(row) if row else job_id


# ── routing ──────────────────────────────────────────────────────────────


def lease_decision(record: Any, decision: RoutingDecision, project_id: str) -> str:
    """Lease the row *decision* routes to (``ok`` when there is nothing to
    lease: no registry row, no record)."""
    job = str(getattr(decision, "endpoint_id", "") or "")
    if not job or record is None or not getattr(record, "execution_id", None):
        return "ok"
    row = _registry().get_by_job_id(job)
    return _add_lease(physical_job_id(row) if row else job, record, project_id)


def resolve_leased(
    resolve: Callable[[], RoutingDecision],
    *,
    record: Any,
    project_id: str | None,
    step_name: str,
) -> RoutingDecision:
    """``resolve()``, leasing the chosen row; again while the row chosen is
    being released (bounded), then a :class:`StepRoutingError`."""
    job = ""
    for _attempt in range(ROUTING_ATTEMPTS):
        decision = resolve()
        if lease_decision(record, decision, project_id or "") != LEASE_RELEASING:
            return decision
        job = decision.endpoint_id or ""
    raise StepRoutingError(
        f"Step '{step_name}': endpoint {job} is being stopped (the run that "
        "started it has ended) and no other endpoint serves the step yet; "
        "trigger the run again to start one."
    )


# ── run end ──────────────────────────────────────────────────────────────


def release_run_endpoints(record: Any) -> list[str]:
    """Drop this dispatch's leases (the runner's ``finally``); never raises."""
    try:
        return list(_store().drop_leases_of(record.execution_id, _token(record)))
    except Exception as exc:  # noqa: BLE001 - the janitor prunes it later
        logger.warning("run %s: leases not dropped: %s", record.execution_id, exc)
        return []
