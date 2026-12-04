"""The janitor's release of run-started endpoints (ADR-123 slice 2, 2E).

A row a workflow run started with ``endpoint.keep: run`` has a release row
(:mod:`umrs.orchestrator.run_release_store`) in state ``run``. Runners write
only interest (leases); this pass, on the server's main loop, is the one
place that stops such a row, and only through ``service.deprovision`` (the
backend identity, ``deprovision_requested_at``; ADR-058). Per row:

1. Settle its leases through the injected run-state oracle (the
   orchestrator never imports server code): a lease of an ended (or
   replaced) dispatch is pruned; one whose run cannot be found is pruned
   only after ``unknown_grace_sec`` (a durable re-dispatch may still bring
   the run back); an active run's lease stays. No oracle: leases stay.
2. Busy guard: no request in flight (on the job or its co-served rows) and
   idle for at least ``linger_sec``.
3. ``store.claim`` (only with no lease of the row's own project), then
   ``registry.mark_draining`` (routing stops choosing it) and
   ``deprovision``. GONE: the release row goes and the release hook
   records it. STOPPING: the row stays ``releasing`` and is polled.
   UNACHIEVED: the durable lineage is cancelled, the hook records the
   failure, and the next pass deprovisions again.

A ``releasing`` row is polled, never cancelled twice (E2): it is
deprovisioned again only when the last try was UNACHIEVED, or when no
deprovision was ever requested (the claim's process died first); otherwise
the pass asks the backend whether the job ended and then removes the row.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

from .run_release_store import ReleaseRow, RunReleaseStore

logger = logging.getLogger(__name__)


class RunState(str, Enum):
    """What the run-state oracle knows about a lease's run dispatch."""

    ACTIVE = "active"
    TERMINAL = "terminal"
    UNKNOWN = "unknown"


#: ``(execution_id, dispatch_token) -> RunState``.
RunStateFn = Callable[[str, str], RunState]
#: ``(release row, outcome)``: audit and governance of a release.
ReleaseHook = Callable[[ReleaseRow, str], None]

#: Outcomes the release hook is told about.
RELEASED = "gone"
UNACHIEVED = "cancellation-unachieved"

#: Backend states of a job that has let go of its allocation ("unknown"
#: is not one: the next pass asks again).
_ENDED_JOB_STATES = frozenset({"failed", "stopped"})


@dataclass(frozen=True)
class ReleaseSettings:
    linger_sec: int = 300
    unknown_grace_sec: int = 1800


def _utc(value: datetime | None) -> datetime | None:
    """Aware UTC (the registry keeps naive UTC, Postgres aware)."""
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _outcome_value(outcome: Any) -> str:
    return str(getattr(outcome, "value", outcome) or "")


def _is_service_row(endpoint: Any) -> bool:
    from .service_controller import DIGEST_KEY

    return bool((endpoint.metadata or {}).get(DIGEST_KEY))


def _has_ended(endpoint: Any) -> bool:
    from .endpoint_registry import ENDED_STATUSES

    return endpoint.status in ENDED_STATUSES


class RunReleasePass:
    """One janitor pass over the release rows of one registry."""

    def __init__(
        self,
        registry: Any,
        store: RunReleaseStore,
        *,
        deprovision: Callable[[str], Awaitable[Any]],
        job_status: Callable[[str], Awaitable[Any]] | None = None,
        run_state: RunStateFn | None = None,
        on_release: ReleaseHook | None = None,
        cancel_lineage: Callable[[Any], None] | None = None,
        settings: ReleaseSettings | None = None,
        retry: set[str] | None = None,
        now: Callable[[], datetime] = _now,
    ) -> None:
        self.registry = registry
        self.store = store
        self._deprovision = deprovision
        self._job_status = job_status
        self._run_state = run_state
        self._on_release = on_release
        self._cancel_lineage = cancel_lineage
        self.settings = settings or ReleaseSettings()
        #: Jobs whose last deprovision was UNACHIEVED (the janitor keeps the
        #: set across passes): their next pass deprovisions again.
        self.retry = retry if retry is not None else set()
        self._now = now

    async def run(self) -> int:
        """Poll ``releasing`` rows, then release idle ``run`` rows; the
        number of rows released (gone) in this pass."""
        released = 0
        for row in self.store.releasing_rows():
            released += await self._poll(row)
        for row in self.store.run_rows():
            released += await self._consider(row)
        return released

    # ── leases ───────────────────────────────────────────────────────────

    def _state(self, execution_id: str, token: str) -> RunState:
        try:
            return RunState(self._run_state(execution_id, token))  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001 - an oracle failure is "unknown"
            logger.warning(
                "run release: run state of %s unreadable: %s", execution_id, exc
            )
            return RunState.UNKNOWN

    def _settle_lease(self, lease: Any) -> None:
        key = (lease.job_id, lease.execution_id, lease.dispatch_token)
        state = self._state(lease.execution_id, lease.dispatch_token)
        if state is RunState.TERMINAL:
            self.store.prune_lease(*key)
        elif state is RunState.ACTIVE and lease.unknown_since is not None:
            self.store.set_unknown_since(*key, None)
        elif state is RunState.UNKNOWN:
            self._settle_unknown(lease, key)

    def _settle_unknown(self, lease: Any, key: tuple[str, str, str]) -> None:
        since = _utc(lease.unknown_since)
        if since is None:
            self.store.set_unknown_since(*key, self._now())
            return
        grace = timedelta(seconds=self.settings.unknown_grace_sec)
        if self._now() - since > grace:
            logger.info(
                "run release: lease of unknown run %s pruned", lease.execution_id
            )
            self.store.prune_lease(*key)

    def _settle_leases(self, job_id: str) -> None:
        if self._run_state is None:
            return
        for lease in self.store.leases(job_id):
            self._settle_lease(lease)

    # ── busy guard ───────────────────────────────────────────────────────

    def _rows_of_job(self, endpoint: Any) -> list[Any]:
        return [endpoint, *self.registry.co_rows(endpoint.job_id)]

    def _busy(self, endpoint: Any) -> bool:
        rows = self._rows_of_job(endpoint)
        if any(self.registry.in_flight(row.job_id) > 0 for row in rows):
            return True
        linger = timedelta(seconds=self.settings.linger_sec)
        used = [_utc(row.last_used_at) for row in rows if row.last_used_at]
        return bool(used) and self._now() - max(used) < linger  # type: ignore[type-var]

    # ── release ──────────────────────────────────────────────────────────

    async def _consider(self, row: ReleaseRow) -> int:
        self._settle_leases(row.job_id)
        endpoint = self.registry.get_by_job_id(row.job_id)
        if endpoint is None or _has_ended(endpoint):
            # Ended by another path (gone, or FAILED / EXPIRED / TERMINATED):
            # nothing to stop. An ended row stays for the janitor's ended-row
            # retention (_cleanup_ended); it is never drained or removed here.
            self.store.forget(row.job_id)
            return 0
        if _is_service_row(endpoint) or self._busy(endpoint):
            return 0
        if not self.store.claim(row.job_id):
            return 0
        self.registry.mark_draining(row.job_id)
        logger.info(
            "run release: %s of run %s is no longer needed; stopping it",
            row.job_id,
            row.started_by_run,
        )
        return await self._stop(row)

    async def _stop(self, row: ReleaseRow) -> int:
        endpoint = self.registry.get_by_job_id(row.job_id)
        try:
            outcome = _outcome_value(await self._deprovision(row.job_id))
        except Exception as exc:  # noqa: BLE001 - retried next pass
            logger.warning("run release: deprovision of %s failed: %s", row.job_id, exc)
            outcome = UNACHIEVED
        return self._settle_outcome(row, endpoint, outcome)

    def _settle_outcome(self, row: ReleaseRow, endpoint: Any, outcome: str) -> int:
        if outcome in (RELEASED, "not_found"):
            return self._released(row)
        if outcome == UNACHIEVED:
            self.retry.add(row.job_id)
            self._cancel(endpoint)
            self._hook(row, UNACHIEVED)
            return 0
        self.retry.discard(row.job_id)  # STOPPING: polled from now on
        return 0

    def _released(self, row: ReleaseRow) -> int:
        self.retry.discard(row.job_id)
        self.store.forget(row.job_id)
        self._hook(row, RELEASED)
        return 1

    def _cancel(self, endpoint: Any) -> None:
        if endpoint is None or self._cancel_lineage is None:
            return
        try:
            self._cancel_lineage(endpoint)
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.warning("run release: lineage cancel failed: %s", exc)

    def _hook(self, row: ReleaseRow, outcome: str) -> None:
        if self._on_release is None:
            return
        try:
            self._on_release(row, outcome)
        except Exception as exc:  # noqa: BLE001 - audit never blocks a release
            logger.warning("run release: release hook failed: %s", exc)

    # ── releasing rows: poll ─────────────────────────────────────────────

    async def _poll(self, row: ReleaseRow) -> int:
        endpoint = self.registry.get_by_job_id(row.job_id)
        if endpoint is None:
            return self._released(row)
        requested = (endpoint.metadata or {}).get("deprovision_requested_at")
        if row.job_id in self.retry or not requested:
            return await self._stop(row)
        if await self._backend_ended(endpoint):
            self.registry.remove(row.job_id)
            return self._released(row)
        return 0

    async def _backend_ended(self, endpoint: Any) -> bool:
        if self._job_status is None:
            return False
        try:
            info = await self._job_status(endpoint.backend_job_id or endpoint.job_id)
        except Exception as exc:  # noqa: BLE001 - checked again next pass
            logger.debug(
                "run release: status of %s unreadable: %s", endpoint.job_id, exc
            )
            return False
        state = _outcome_value(getattr(info, "status", None)).lower()
        return state in _ENDED_JOB_STATES
