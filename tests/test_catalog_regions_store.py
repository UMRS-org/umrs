"""Durable catalog-region reads and writes over a psycopg2-shaped fake."""

from __future__ import annotations

import json
from typing import Any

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
        elif statement.startswith("SELECT ") and " FROM catalog_regions " in statement:
            self._list(values)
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

    def _list(self, params: tuple[Any, ...]) -> None:
        project_id, object_key, limit = params
        rows = [
            row
            for row in self._pool.rows.values()
            if row["project_id"] == project_id and row["derived_from_key"] == object_key
        ]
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


class _RegionPool:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.commits = 0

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
    assert pool.commits == 5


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
