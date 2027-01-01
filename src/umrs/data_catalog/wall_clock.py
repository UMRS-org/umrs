"""Absolute wall-clock interval semantics for catalog regions (ADR-082).

Only an aware ISO 8601 ``time_origin`` and a complete, finite, ordered media
interval make a region eligible for wall-clock reads.  In particular, no local
timezone or meaning for ``raw_t`` is inferred.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import isfinite

from .schema import CatalogRegion

WallClockInterval = tuple[datetime, datetime]

__all__ = [
    "WallClockInterval",
    "normalize_wall_clock_bounds",
    "region_wall_clock_interval",
    "wall_clock_overlaps",
]


def _query_bound_as_utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    try:
        if value.utcoffset() is None:
            raise ValueError(f"{name} must be a timezone-aware datetime")
        return value.astimezone(timezone.utc)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid timezone-aware datetime") from exc


def normalize_wall_clock_bounds(
    start: datetime | None, end: datetime | None
) -> WallClockInterval | None:
    """Return paired aware query bounds in UTC, or ``None`` when both are absent.

    A missing partner, a naive or otherwise invalid datetime, and a reversed
    interval are query errors.  Equal bounds describe a valid instant.
    """

    if (start is None) != (end is None):
        raise ValueError("wall-clock start and end must be supplied together")
    if start is None or end is None:
        return None
    utc_start = _query_bound_as_utc(start, "wall-clock start")
    utc_end = _query_bound_as_utc(end, "wall-clock end")
    if utc_start > utc_end:
        raise ValueError("wall-clock start must be less than or equal to end")
    return utc_start, utc_end


def _origin_as_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or not value or value == "raw_t":
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        origin = datetime.fromisoformat(text)
        if origin.tzinfo is None or origin.utcoffset() is None:
            return None
        return origin.astimezone(timezone.utc)
    except (OverflowError, TypeError, ValueError):
        return None


def _media_offsets(region: CatalogRegion) -> tuple[timedelta, timedelta] | None:
    start = region.time_start_s
    end = region.time_end_s
    if start is None or end is None:
        return None
    try:
        if not isfinite(start) or not isfinite(end) or start > end:
            return None
        return timedelta(seconds=start), timedelta(seconds=end)
    except (OverflowError, TypeError, ValueError):
        return None


def region_wall_clock_interval(region: CatalogRegion) -> WallClockInterval | None:
    """Derive a region's absolute UTC interval, or ``None`` if it is ineligible."""

    if region.time_basis == "raw_t":
        return None
    origin = _origin_as_utc(region.time_origin)
    if origin is None:
        return None
    offsets = _media_offsets(region)
    if offsets is None:
        return None
    try:
        return origin + offsets[0], origin + offsets[1]
    except (OverflowError, TypeError, ValueError):
        return None


def wall_clock_overlaps(
    region: CatalogRegion, query_start: datetime | None, query_end: datetime | None
) -> bool:
    """Return whether an eligible region inclusively overlaps the query interval."""

    query = normalize_wall_clock_bounds(query_start, query_end)
    if query is None:
        return False
    interval = region_wall_clock_interval(region)
    if interval is None:
        return False
    return interval[0] <= query[1] and interval[1] >= query[0]
