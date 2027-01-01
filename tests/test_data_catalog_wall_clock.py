"""Characterization of ADR-082 catalog wall-clock interval semantics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from umrs.data_catalog.schema import CatalogRegion
from umrs.data_catalog.wall_clock import (
    normalize_wall_clock_bounds,
    region_wall_clock_interval,
    wall_clock_overlaps,
)

UTC = timezone.utc
ORIGIN = datetime(2026, 1, 1, tzinfo=UTC)


def _region(**overrides: object) -> CatalogRegion:
    region = CatalogRegion(
        region_id="region-1",
        node_id=None,
        content_sha256="a" * 64,
        region_kind="media",
        region_index=0,
        time_start_s=0.0,
        time_end_s=10.0,
        time_origin=ORIGIN.isoformat(),
        time_basis="media_seconds",
    )
    # Model malformed legacy/store-shaped records without repairing them first.
    for field_name, value in overrides.items():
        object.__setattr__(region, field_name, value)
    return region


def test_normalize_bounds_converts_non_utc_offset_and_allows_equal_bounds() -> None:
    offset = timezone(timedelta(hours=5, minutes=30))
    instant = datetime(2026, 1, 1, 5, 30, tzinfo=offset)

    normalized = normalize_wall_clock_bounds(instant, instant)
    assert normalized is not None
    assert normalized == (ORIGIN, ORIGIN)
    assert all(bound.tzinfo is UTC for bound in normalized)
    assert normalize_wall_clock_bounds(None, None) is None


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (ORIGIN, None),
        (None, ORIGIN),
        (datetime(2026, 1, 1), ORIGIN),
        (ORIGIN, datetime(2026, 1, 1)),
        (ORIGIN + timedelta(seconds=1), ORIGIN),
    ],
    ids=["missing-end", "missing-start", "naive-start", "naive-end", "reversed"],
)
def test_normalize_bounds_rejects_invalid_queries(
    start: datetime | None, end: datetime | None
) -> None:
    with pytest.raises(ValueError):
        normalize_wall_clock_bounds(start, end)


def test_region_interval_uses_aware_non_utc_origin_without_local_timezone_assumption() -> None:
    region = _region(
        time_origin="2026-01-01T01:00:00+01:00",
        time_start_s=10.0,
        time_end_s=20.0,
    )

    interval = region_wall_clock_interval(region)
    assert interval is not None
    assert interval == (
        datetime(2026, 1, 1, 0, 0, 10, tzinfo=UTC),
        datetime(2026, 1, 1, 0, 0, 20, tzinfo=UTC),
    )
    assert all(bound.tzinfo is UTC for bound in interval)


@pytest.mark.parametrize(
    ("query_start", "query_end", "expected"),
    [
        (ORIGIN + timedelta(seconds=10), ORIGIN + timedelta(seconds=20), True),
        (ORIGIN - timedelta(seconds=10), ORIGIN, True),
        (ORIGIN + timedelta(seconds=11), ORIGIN + timedelta(seconds=20), False),
        (ORIGIN - timedelta(seconds=10), ORIGIN - timedelta(seconds=1), False),
    ],
    ids=["end-touches-query-start", "start-touches-query-end", "after", "before"],
)
def test_wall_clock_overlap_is_inclusive(
    query_start: datetime, query_end: datetime, expected: bool
) -> None:
    assert wall_clock_overlaps(_region(), query_start, query_end) is expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"time_origin": None},
        {"time_origin": "raw_t"},
        {"time_basis": "raw_t"},
        {"time_origin": "2026-01-01T00:00:00"},
        {"time_origin": "not-a-timestamp"},
        {"time_origin": "media_start"},
        {"time_start_s": None},
        {"time_end_s": None},
        {"time_start_s": None, "time_end_s": None},
        {"time_start_s": float("nan")},
        {"time_start_s": float("-inf")},
        {"time_end_s": float("inf")},
        {"time_start_s": 11.0, "time_end_s": 10.0},
    ],
    ids=[
        "null-origin",
        "raw-origin",
        "raw-basis",
        "naive-origin",
        "malformed-origin",
        "unknown-origin",
        "missing-start",
        "missing-end",
        "missing-media-interval",
        "nan-start",
        "infinite-start",
        "infinite-end",
        "reversed-media-interval",
    ],
)
def test_unknown_or_malformed_region_anchor_is_ineligible_without_raising(
    overrides: dict[str, object],
) -> None:
    region = _region(**overrides)

    assert region_wall_clock_interval(region) is None
    assert wall_clock_overlaps(region, ORIGIN, ORIGIN + timedelta(seconds=10)) is False
