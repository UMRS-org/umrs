"""Construction and caching of durable lanes owned by optional extensions.

Successful ``(backend, checker)`` pairs are cached once per extension context
and database pool.  REST admission, scheduler dispatch and reconciliation all
use this module, so they share that pair.  Disabled, malformed and failed
constructions are never cached: a later call retries after configuration is
fixed.  Cache entries hold strong context/pool references, preventing an
``id()`` recycle from returning a previous pool's backend.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .lanes import (
    ExtensionJobUnavailableError,
    UnavailableJobTypeError,
    UnregisteredJobTypeError,
)
from .models import JobType

logger = logging.getLogger(__name__)

# value -> owning extension. companion_worker is reserved-only since U3 S4a
# (D6 retired the worker surface; one historical row carries the value).
EXTENSION_JOB_TYPES: dict[str, str] = {
    "frontend_session": "r4",
    "companion_worker": "r4",
}


@dataclass
class _LanePoolEntry:
    """Strong cache key references plus the successful lanes for that pair."""

    context: Any
    db_pool: Any
    lanes: dict[str, tuple[Any, Any]] = field(default_factory=dict)


_LANE_LOCK = threading.RLock()
_POOL_LANES: dict[tuple[int, int], _LanePoolEntry] = {}


def unclaimable_here(wired: Iterable[str]) -> frozenset[str]:
    """Compatibility read of unwired types (not a permanent queue policy).

    Runtime startup deliberately leaves these rows claimable: the scheduler
    gives them their persisted pending grace, then fails them once with
    ``extension_not_enabled`` instead of leaving them queued indefinitely.
    """
    return frozenset(EXTENSION_JOB_TYPES) - frozenset(wired)


def _extension_context(ctx: Any | None) -> Any:
    if ctx is not None:
        return ctx
    from umrs.extensions import get_extension_context

    return get_extension_context()


def registered_job_type(value: str, ctx: Any | None = None) -> Any | None:
    """The lane registration, or None when no enabled extension owns it."""
    return _extension_context(ctx).job_types.get(value)


def _pool_entry(ctx: Any, db_pool: Any) -> _LanePoolEntry:
    key = (id(ctx), id(db_pool))
    entry = _POOL_LANES.get(key)
    if entry is None:
        entry = _LanePoolEntry(context=ctx, db_pool=db_pool)
        _POOL_LANES[key] = entry
    return entry


def _complete_lane(lane: Any) -> bool:
    return (
        isinstance(lane, tuple)
        and len(lane) == 2
        and lane[0] is not None
        and lane[1] is not None
    )


def _construct_lane(value: str, reg: Any, entry: _LanePoolEntry) -> tuple[Any, Any]:
    """Build one lane under the cache lock; only success enters the cache."""
    cached = entry.lanes.get(value)
    if cached is not None:
        return cached
    try:
        lane = reg.build_lane(entry.db_pool)
    except Exception as exc:
        raise UnavailableJobTypeError(JobType(value), type(exc).__name__) from exc
    if not _complete_lane(lane):
        raise UnavailableJobTypeError(JobType(value), "disabled or invalid lane")
    entry.lanes[value] = lane
    return lane


def build_job_type_lane(
    value: str, db_pool: Any, ctx: Any | None = None
) -> tuple[Any, Any]:
    """Return the shared pair, or a registered/unregistered typed error."""
    context = _extension_context(ctx)
    reg = registered_job_type(value, context)
    if reg is None:
        raise UnregisteredJobTypeError(JobType(value))
    with _LANE_LOCK:
        return _construct_lane(value, reg, _pool_entry(context, db_pool))


def constructed_job_type_lane(
    value: str, db_pool: Any, ctx: Any | None = None
) -> tuple[Any, Any] | None:
    """The constructible pair, else None for boot/drain availability guards."""
    try:
        return build_job_type_lane(value, db_pool, ctx)
    except ExtensionJobUnavailableError:
        return None


def build_extension_lanes(ctx: Any, db_pool: Any) -> dict[str, tuple[Any, Any]]:
    """A snapshot of successfully constructed lanes for this context/pool."""
    context = _extension_context(ctx)
    lanes: dict[str, tuple[Any, Any]] = {}
    for value in context.job_types:
        try:
            lane = build_job_type_lane(value, db_pool, context)
        except ExtensionJobUnavailableError:
            logger.warning(
                "%s lane wiring skipped; construction will be retried", value
            )
            continue
        lanes[value] = lane
    skipped = sorted(unclaimable_here(lanes))
    if skipped:
        logger.info(
            "extension lanes unavailable on this server; persisted rows use "
            "the pending grace before extension_not_enabled: %s",
            skipped,
        )
    return lanes


def reset_extension_lane_cache() -> None:
    """Test seam: forget cached pairs without dropping the extension context."""
    with _LANE_LOCK:
        _POOL_LANES.clear()
