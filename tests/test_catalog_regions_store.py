"""Durable catalog-region reads and writes over a psycopg2-shaped fake."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest
from umrs.data_catalog.pg_store import CatalogMetaStore
from umrs.data_catalog.schema import CatalogRegion

_PROJECT = "project-a"
_OTHER_PROJECT = "project-b"
_OBJECT_KEY = "shared/media.mp4"
_COLUMNS = (
    "region_id",
    "project_id",
    "node_id",
    "content_sha256",
    "region_kind",
    "region_index",
    "time_start_s",
    "time_end_s",
    "time_origin",
    "time_basis",
    "bbox",
    "page",
    "polygon",
    "confidence",
    "extractor",
    "extractor_version",
    "derived_from_key",
    "attrs",
    "fragment",
)
_JSONB_COLUMNS = {"bbox", "polygon", "attrs"}


def _region(region_id: str = "region-1", **overrides: Any) -> CatalogRegion:
    payload = {
        "region_id": region_id,
        "node_id": "node-existing",
        "content_sha256": "a" * 64,
        "region_kind": "media",
        "region_index": 2,
        "time_start_s": 1.25,
        "time_end_s": 4.5,
        "time_origin": "media_start",
        "time_basis": "seconds",
        "bbox": [0.1, 0.2, 0.7, 0.8],
        "page": 3,
        "polygon": [[0.1, 0.2], [0.7, 0.2], [0.7, 0.8]],
        "confidence": 0.87,
        "extractor": "media-extractor",
        "extractor_version": "1.2.0",
        "derived_from_key": _OBJECT_KEY,
        "attrs": {"label": "speaker", "nested": {"source": "frame"}},
    }
    payload.update(overrides)
    return CatalogRegion.from_dict(payload)


def _jsonb_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return JSONB as text, as a cursor fake may do before adaptation."""
    result = dict(row)
    for column in _JSONB_COLUMNS:
        if result[column] is not None:
            result[column] = json.dumps(result[column])
    return result


def _time_overlaps(row: dict[str, Any], start: float, end: float) -> bool:
    region_start = row["time_start_s"]
    region_end = row["time_end_s"]
    return (
        region_start is not None
        and region_end is not None
        and region_start <= end
        and region_end >= start
    )


def _bbox_overlaps(region_bbox: list[float] | None, query_bbox: list[float]) -> bool:
    if region_bbox is None or len(region_bbox) != 4:
        return False
    x_min, y_min, x_max, y_max = region_bbox
    query_x_min, query_y_min, query_x_max, query_y_max = query_bbox
    return (
        x_min <= query_x_max
        and y_min <= query_y_max
        and x_max >= query_x_min
        and y_max >= query_y_min
    )


class _RegionCursor:
    def __init__(self, pool: _RegionPool) -> None:
        self._pool = pool
        self._rows: list[dict[str, Any]] = []
        self.rowcount = 0

    def __enter__(self) -> _RegionCursor:
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        statement = " ".join(sql.split())
        values = tuple(params)
        self._pool.statements.append((statement, values))
        if statement.startswith("INSERT INTO catalog_regions"):
            self._upsert(values)
            self._pool.rowcounts.append(self.rowcount)
        elif statement.startswith("SELECT ") and " FROM catalog_regions " in statement:
            self._list(statement, values)
        else:
            raise AssertionError(f"unexpected SQL: {statement}")

    def _upsert(self, params: tuple[Any, ...]) -> None:
        row = dict(zip(_COLUMNS, params, strict=True))
        for column in _JSONB_COLUMNS:
            if row[column] is not None:
                row[column] = json.loads(row[column])
        previous = self._pool.rows.get(row["region_id"])
        same_object = previous is not None and (
            previous["project_id"],
            previous["derived_from_key"],
        ) == (row["project_id"], row["derived_from_key"])
        if previous is None or same_object:
            self._pool.rows[row["region_id"]] = row
            self.rowcount = 1
        else:
            # The migration has a global region_id primary key.  The store's
            # conflict WHERE clause must not move another project's row.
            self.rowcount = 0
        self._rows = []

    def _project_rows(self, project_id: str, object_key: str) -> list[dict[str, Any]]:
        return [
            row
            for row in self._pool.rows.values()
            if row["project_id"] == project_id and row["derived_from_key"] == object_key
        ]

    def _list(self, statement: str, params: tuple[Any, ...]) -> None:
        project_id, object_key = params[:2]
        limit = params[-1]
        filter_params = list(params[2:-1])
        rows = self._project_rows(project_id, object_key)
        if "time_start_s <= %s" in statement:
            query_end, query_start = filter_params[:2]
            del filter_params[:2]
            rows = [row for row in rows if _time_overlaps(row, query_start, query_end)]
        if "jsonb_array_length(bbox) = 4" in statement:
            query_x_max, query_y_max, query_x_min, query_y_min = filter_params[:4]
            del filter_params[:4]
            query_bbox = [query_x_min, query_y_min, query_x_max, query_y_max]
            rows = [row for row in rows if _bbox_overlaps(row["bbox"], query_bbox)]
        assert not filter_params
        rows.sort(key=lambda row: (row["region_index"], row["region_id"]))
        self._rows = [_jsonb_row(row) for row in rows[:limit]]
        self.rowcount = len(self._rows)

    def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class _RegionConnection:
    def __init__(self, pool: _RegionPool) -> None:
        self._pool = pool

    def cursor(self, cursor_factory: Any = None) -> _RegionCursor:
        del cursor_factory
        return _RegionCursor(self._pool)

    def commit(self) -> None:
        self._pool.commits += 1

    def rollback(self) -> None:
        self._pool.rollbacks += 1


class _RegionPool:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.rowcounts: list[int] = []
        self.commits = 0
        self.rollbacks = 0

    def getconn(self) -> _RegionConnection:
        return _RegionConnection(self)

    def putconn(self, conn: _RegionConnection) -> None:
        del conn


def _assert_project_isolation(store: CatalogMetaStore, original: CatalogRegion) -> None:
    other = _region("region-other", attrs={"label": "other"})
    store.upsert_region(other, _OTHER_PROJECT)
    assert store.list_regions(_OTHER_PROJECT, _OBJECT_KEY) == [other]
    assert store.list_regions(_PROJECT, _OBJECT_KEY) == [original]

    # A conflicting region_id cannot overwrite or expose the other project's row.
    with pytest.raises(ValueError, match="region_id.*conflict"):
        store.upsert_region(_region(attrs={"label": "foreign"}), _OTHER_PROJECT)
    assert store.list_regions(_PROJECT, _OBJECT_KEY) == [original]
    assert store.list_regions(_OTHER_PROJECT, _OBJECT_KEY) == [other]


def _assert_bounded_ordering(store: CatalogMetaStore, updated: CatalogRegion) -> None:
    earlier = _region("region-0", region_index=0)
    store.upsert_region(earlier, _PROJECT)
    assert store.list_regions(_PROJECT, _OBJECT_KEY, limit=1) == [earlier]
    assert store.list_regions(_PROJECT, _OBJECT_KEY, limit=100_000) == [earlier, updated]


def _assert_region_sql(pool: _RegionPool) -> None:
    select_sql, select_params = pool.statements[-1]
    assert "WHERE project_id = %s AND derived_from_key = %s" in select_sql
    assert "ORDER BY region_index, region_id" in select_sql
    assert select_params == (_PROJECT, _OBJECT_KEY, 1000)
    insert_sql = pool.statements[0][0]
    assert "ON CONFLICT (region_id) DO UPDATE" in insert_sql
    assert "catalog_regions.project_id = EXCLUDED.project_id" in insert_sql
    assert "catalog_regions.derived_from_key = EXCLUDED.derived_from_key" in insert_sql
    # The rejected cross-project collision does not commit a transaction.
    assert pool.commits == 4


def _assert_region_ids(
    store: CatalogMetaStore,
    regions: list[CatalogRegion],
    expected_ids: list[str],
    **filters: Any,
) -> None:
    by_id = {region.region_id: region for region in regions}
    assert store.list_regions(_PROJECT, _OBJECT_KEY, **filters) == [
        by_id[region_id] for region_id in expected_ids
    ]


def _assert_combined_filter_sql(pool: _RegionPool) -> None:
    sql, params = pool.statements[-3]
    fragments = (
        "time_start_s IS NOT NULL AND time_end_s IS NOT NULL",
        "time_start_s <= %s AND time_end_s >= %s",
        "jsonb_typeof(bbox) = 'array'",
        "jsonb_array_length(bbox) = 4",
        "(bbox ->> 0)::double precision <= %s",
        "(bbox ->> 1)::double precision <= %s",
        "(bbox ->> 2)::double precision >= %s",
        "(bbox ->> 3)::double precision >= %s",
        "ORDER BY region_index, region_id",
    )
    assert all(fragment in sql for fragment in fragments)
    assert params == (
        _PROJECT,
        _OBJECT_KEY,
        22.0,
        12.0,
        0.25,
        0.25,
        0.15,
        0.15,
        1000,
    )


def test_region_round_trip_preserves_addressing_fields() -> None:
    pool = _RegionPool()
    store = CatalogMetaStore(pool)
    original = _region()

    store.upsert_region(original, _PROJECT)
    assert store.list_regions(_PROJECT, _OBJECT_KEY) == [original]

    _assert_project_isolation(store, original)

    updated = _region(
        region_index=4,
        time_start_s=2.0,
        time_end_s=8.0,
        time_basis="media_seconds",
        bbox=[0.0, 0.1, 0.5, 0.6],
        polygon=[[0.0, 0.1], [0.5, 0.1], [0.5, 0.6]],
        confidence=0.95,
        extractor="updated-extractor",
        extractor_version="2.0.0",
        attrs={"label": "updated", "nested": {"source": "frame-2"}},
    )
    store.upsert_region(updated, _PROJECT)
    assert store.list_regions(_PROJECT, _OBJECT_KEY) == [updated]
    assert len(pool.rows) == 2

    _assert_bounded_ordering(store, updated)
    _assert_region_sql(pool)


def test_legacy_null_fragment_is_read_from_complete_coordinates() -> None:
    pool = _RegionPool()
    store = CatalogMetaStore(pool)
    original = _region(fragment="#t=1.25,4.5&xywh=0.1,0.2,0.6,0.6")
    store.upsert_region(original, _PROJECT)
    row = pool.rows[original.region_id]
    assert row["fragment"] == original.fragment

    row["fragment"] = None

    assert store.list_regions(_PROJECT, _OBJECT_KEY) == [original]


def test_upsert_region_rejects_region_id_collision_without_overwriting() -> None:
    pool = _RegionPool()
    store = CatalogMetaStore(pool)
    original = _region()
    store.upsert_region(original, _PROJECT)
    original_row = deepcopy(pool.rows[original.region_id])

    conflicting = _region(
        derived_from_key="other/media.mp4",
        region_index=9,
        time_start_s=20.0,
        time_end_s=30.0,
        attrs={"label": "collision"},
    )
    with pytest.raises(ValueError, match="region_id.*conflict"):
        store.upsert_region(conflicting, _PROJECT)

    assert pool.rowcounts == [1, 0]
    assert pool.rollbacks == 1
    assert pool.commits == 1
    assert pool.rows == {original.region_id: original_row}
    assert store.list_regions(_PROJECT, _OBJECT_KEY) == [original]


def test_upsert_region_rechecks_fragment_after_mutation() -> None:
    pool = _RegionPool()
    store = CatalogMetaStore(pool)
    region = _region()
    region.time_end_s = 9.0

    with pytest.raises(ValueError, match="fragment.*canonical"):
        store.upsert_region(region, _PROJECT)
    assert pool.rows == {}

    region = _region()
    region.fragment = "#t=1.25,9"
    with pytest.raises(ValueError, match="fragment.*canonical"):
        store.upsert_region(region, _PROJECT)
    assert pool.rows == {}


def test_non_finite_time_anchor_is_rejected_before_write() -> None:
    pool = _RegionPool()
    store = CatalogMetaStore(pool)
    original = _region()
    original.time_start_s = float("nan")
    original.time_end_s = float("inf")

    with pytest.raises(ValueError, match="time_start_s"):
        store.upsert_region(original, _PROJECT)

    assert pool.rows == {}


@pytest.mark.parametrize(
    "bbox",
    [
        [0.0, 1.0, 2.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0.0, "1.0", 2.0, 3.0],
    ],
)
def test_upsert_region_rejects_malformed_bbox_before_insert(bbox: list[object]) -> None:
    pool = _RegionPool()
    store = CatalogMetaStore(pool)
    region = CatalogRegion(
        region_id="region-malformed",
        node_id="node-existing",
        content_sha256="a" * 64,
        region_kind="media",
        region_index=2,
        bbox=bbox,
        derived_from_key=_OBJECT_KEY,
    )

    with pytest.raises(ValueError, match="bbox"):
        store.upsert_region(region, _PROJECT)

    assert not any(
        statement.startswith("INSERT INTO catalog_regions")
        for statement, _params in pool.statements
    )
    assert pool.rows == {}


def test_list_regions_applies_time_and_bbox_overlap_filters() -> None:
    pool = _RegionPool()
    store = CatalogMetaStore(pool)
    regions = [
        _region(
            "both",
            region_index=1,
            time_start_s=10.0,
            time_end_s=20.0,
            bbox=[0.1, 0.1, 0.4, 0.4],
        ),
        _region(
            "time-only",
            region_index=2,
            time_start_s=15.0,
            time_end_s=25.0,
            bbox=[0.6, 0.6, 0.9, 0.9],
        ),
        _region(
            "bbox-only",
            region_index=3,
            time_start_s=30.0,
            time_end_s=40.0,
            bbox=[0.2, 0.2, 0.3, 0.3],
        ),
        _region(
            "neither",
            region_index=4,
            time_start_s=50.0,
            time_end_s=60.0,
            bbox=[0.7, 0.7, 0.8, 0.8],
        ),
        _region(
            "incomplete-time",
            region_index=5,
            time_start_s=12.0,
            time_end_s=None,
            bbox=[0.2, 0.2, 0.3, 0.3],
        ),
        _region(
            "second-time-only",
            region_index=6,
            time_start_s=12.0,
            time_end_s=18.0,
            bbox=[0.6, 0.6, 0.9, 0.9],
        ),
        _region(
            "null-anchors",
            region_index=7,
            time_start_s=None,
            time_end_s=None,
            bbox=None,
        ),
    ]
    for region in regions:
        store.upsert_region(region, _PROJECT)

    _assert_region_ids(store, regions, [region.region_id for region in regions])
    unfiltered_sql, unfiltered_params = pool.statements[-1]
    assert (
        "time_start_s <= %s" not in unfiltered_sql
        and "jsonb_array_length(bbox)" not in unfiltered_sql
        and unfiltered_params == (_PROJECT, _OBJECT_KEY, 100)
    )

    _assert_region_ids(
        store,
        regions,
        ["both", "time-only", "second-time-only"],
        time_start_s=12.0,
        time_end_s=22.0,
    )
    _assert_region_ids(
        store,
        regions,
        ["both", "bbox-only", "incomplete-time"],
        bbox=[0.15, 0.15, 0.25, 0.25],
    )
    _assert_region_ids(
        store,
        regions,
        ["both"],
        limit=100_000,
        time_start_s=12.0,
        time_end_s=22.0,
        bbox=[0.15, 0.15, 0.25, 0.25],
    )
    _assert_region_ids(store, regions, [], time_start_s=100.0, time_end_s=110.0)
    _assert_region_ids(store, regions, [], bbox=[0.0, 0.0, 0.05, 0.05])

    _assert_combined_filter_sql(pool)
