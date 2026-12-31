"""ADR-082 canonical media-fragment addresses for catalog regions."""

from __future__ import annotations

import re
from decimal import ROUND_DOWN, Inexact, localcontext
from pathlib import Path

import pytest
from umrs.data_catalog.schema import CatalogRegion

MIGRATION = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "umrs"
    / "migrations"
    / "0185_catalog_region_fragments.sql"
)


def _region(**overrides: object) -> CatalogRegion:
    payload = {
        "region_id": "region-1",
        "node_id": "node-1",
        "content_sha256": "a" * 64,
        "region_kind": "media",
        "region_index": 0,
    }
    payload.update(overrides)
    return CatalogRegion.from_dict(payload)


def test_complete_time_interval_has_canonical_fragment() -> None:
    region = _region(time_start_s=1.25, time_end_s=4.5)

    assert region.fragment == "#t=1.25,4.5"
    assert region.to_dict()["fragment"] == "#t=1.25,4.5"
    assert CatalogRegion.from_dict(region.to_dict()) == region


def test_four_coordinate_bbox_has_canonical_xywh_fragment() -> None:
    region = _region(bbox=[10.0, 20.0, 110.0, 220.0])

    assert region.fragment == "#xywh=10,20,100,200"


def test_time_and_bbox_share_one_combined_fragment() -> None:
    region = _region(
        time_start_s=0.0,
        time_end_s=12.5,
        bbox=[1.0, 2.0, 4.0, 8.0],
    )

    assert region.fragment == "#t=0,12.5&xywh=1,2,3,6"


def test_fragment_ignores_ambient_decimal_context() -> None:
    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_DOWN
        context.traps[Inexact] = True
        region = _region(time_start_s=1.25, time_end_s=4.5, bbox=[1e-101, 0.0, 1.0, 1.0])
        assert region.fragment == "#t=1.25,4.5&xywh=" + "0." + "0" * 100 + "1,0,1,1"
        assert CatalogRegion.from_dict(region.to_dict()) == region


@pytest.mark.parametrize(
    "anchor",
    [
        {"time_start_s": 1.25},
        {"time_end_s": 4.5},
        {"bbox": None},
    ],
)
def test_incomplete_anchor_does_not_fabricate_fragment(anchor: dict[str, object]) -> None:
    region = _region(**anchor)

    assert region.fragment is None
    assert CatalogRegion.from_dict(region.to_dict()) == region


@pytest.mark.parametrize(
    ("anchor", "field_name"),
    [
        ({"time_start_s": 5.0, "time_end_s": 1.0}, "time_start_s"),
        ({"time_start_s": float("nan"), "time_end_s": 1.0}, "time_start_s"),
        ({"bbox": [10.0, 20.0, 30.0]}, "bbox"),
        ({"bbox": [2.0, 3.0, 1.0, 4.0]}, "bbox"),
        ({"bbox": [0.0, 0.0, float("inf"), 1.0]}, "bbox"),
    ],
)
def test_invalid_anchor_never_produces_a_fragment(
    anchor: dict[str, object], field_name: str
) -> None:
    with pytest.raises(ValueError, match=field_name):
        _region(**anchor)


def test_legacy_null_fragment_is_derived_from_complete_coordinates() -> None:
    region = _region(time_start_s=2, time_end_s=3, fragment=None)

    assert region.fragment == "#t=2,3"


def test_explicit_fragment_must_match_canonical_coordinates() -> None:
    canonical = "#t=1.25,4.5&xywh=10,20,100,200"
    coordinates = {
        "time_start_s": 1.25,
        "time_end_s": 4.5,
        "bbox": [10, 20, 110, 220],
    }

    assert _region(**coordinates, fragment=canonical).fragment == canonical
    with pytest.raises(ValueError, match="fragment.*canonical"):
        _region(**coordinates, fragment="#t=1.25,9")
    with pytest.raises(ValueError, match="fragment.*canonical"):
        _region(time_start_s=1.25, fragment="#t=1.25,4.5")


def test_migration_adds_only_a_nullable_fragment_column() -> None:
    sql = MIGRATION.read_text()

    assert re.search(
        r"ALTER\s+TABLE\s+catalog_regions\s+"
        r"ADD\s+COLUMN\s+IF\s+NOT\s+EXISTS\s+fragment\s+TEXT\b",
        sql,
        re.IGNORECASE,
    )
    assert not re.search(r"fragment\s+TEXT\s+NOT\s+NULL", sql, re.IGNORECASE)
    assert not re.search(r"\bUPDATE\s+catalog_regions\b", sql, re.IGNORECASE)
