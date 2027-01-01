"""In-memory catalog store for unit tests."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from math import isfinite
from typing import Any

from umrs.data_catalog.pg_store import derive_project_id
from umrs.data_catalog.query import CatalogHit
from umrs.data_catalog.schema import CatalogObjectMeta, CatalogRegion, CatalogState
from umrs.data_catalog.scoring import allowed, score_meta, tokenize
from umrs.data_catalog.wall_clock import normalize_wall_clock_bounds, wall_clock_overlaps


def _validate_time_filters(time_start_s: float | None, time_end_s: float | None) -> None:
    if (time_start_s is None) != (time_end_s is None):
        raise ValueError("time_start_s and time_end_s must be supplied together")
    if time_start_s is None or time_end_s is None:
        return
    if not isfinite(time_start_s) or not isfinite(time_end_s):
        raise ValueError("time bounds must be finite")
    if time_start_s > time_end_s:
        raise ValueError("time_start_s must be less than or equal to time_end_s")


def _validate_bbox_filter(bbox: list[float] | None) -> None:
    if bbox is None:
        return
    if len(bbox) != 4:
        raise ValueError("bbox must contain exactly four numbers: x1, y1, x2, y2")
    if not all(isfinite(coordinate) for coordinate in bbox):
        raise ValueError("bbox coordinates must be finite")
    x1, y1, x2, y2 = bbox
    if x1 > x2 or y1 > y2:
        raise ValueError("bbox corners must satisfy x1 <= x2 and y1 <= y2")


def _time_overlaps(region: CatalogRegion, start: float, end: float) -> bool:
    return (
        region.time_start_s is not None
        and region.time_end_s is not None
        and region.time_start_s <= end
        and region.time_end_s >= start
    )


def _bbox_overlaps(region: CatalogRegion, query_bbox: list[float]) -> bool:
    if region.bbox is None or len(region.bbox) != 4:
        return False
    x1, y1, x2, y2 = region.bbox
    query_x1, query_y1, query_x2, query_y2 = query_bbox
    return x1 <= query_x2 and y1 <= query_y2 and x2 >= query_x1 and y2 >= query_y1


def _wall_filter_regions(
    regions: list[CatalogRegion], wall_range: tuple[datetime, datetime] | None
) -> list[CatalogRegion]:
    if wall_range is None:
        return regions
    return [
        region for region in regions if wall_clock_overlaps(region, wall_range[0], wall_range[1])
    ]


def _record_region_kind(call: dict[str, Any], region_kind: str | None) -> None:
    if region_kind is not None:
        call["region_kind"] = region_kind


def _kind_filter_regions(
    regions: list[CatalogRegion], region_kind: str | None
) -> list[CatalogRegion]:
    if region_kind is None:
        return regions
    return [region for region in regions if region.region_kind == region_kind]


class FakeCatalogMetaStore:
    """Dict-backed ``CatalogMetaStore`` stand-in for unit tests."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], CatalogObjectMeta] = {}
        self.regions: dict[tuple[str, str], list[CatalogRegion]] = {}
        self.region_calls: list[dict[str, Any]] = []

    def upsert(self, meta: CatalogObjectMeta, project_id: str) -> None:
        canonical = (project_id or derive_project_id(meta)).strip()
        self.rows[(canonical, meta.s3_key)] = deepcopy(meta)

    def get(self, project_id: str, s3_key: str) -> CatalogObjectMeta | None:
        meta = self.rows.get((project_id, s3_key))
        if meta is None:
            return None
        if not allowed(meta, project_id):
            return None
        return deepcopy(meta)

    def get_by_s3_key(self, s3_key: str) -> CatalogObjectMeta | None:
        for (_, key), meta in self.rows.items():
            if key == s3_key:
                return deepcopy(meta)
        return None

    def upsert_region(self, region: CatalogRegion, project_id: str) -> None:
        key = (project_id.strip(), region.derived_from_key or "")
        self.regions.setdefault(key, []).append(deepcopy(region))

    def list_regions(
        self,
        project_id: str,
        s3_key: str,
        limit: int = 100,
        *,
        time_start_s: float | None = None,
        time_end_s: float | None = None,
        bbox: list[float] | None = None,
        region_kind: str | None = None,
        wall_start: datetime | None = None,
        wall_end: datetime | None = None,
    ) -> list[CatalogRegion]:
        wall_range = normalize_wall_clock_bounds(wall_start, wall_end)
        call = {
            "project_id": project_id,
            "s3_key": s3_key,
            "limit": limit,
            "time_start_s": time_start_s,
            "time_end_s": time_end_s,
            "bbox": bbox,
        }
        _record_region_kind(call, region_kind)
        if wall_range is not None:
            call["wall_start"], call["wall_end"] = wall_range
        self.region_calls.append(call)
        _validate_time_filters(time_start_s, time_end_s)
        _validate_bbox_filter(bbox)
        bounded_limit = max(0, min(int(limit), 100))
        regions = self.regions.get((project_id, s3_key), [])
        if time_start_s is not None and time_end_s is not None:
            regions = [
                region for region in regions if _time_overlaps(region, time_start_s, time_end_s)
            ]
        regions = _kind_filter_regions(regions, region_kind)
        regions = _wall_filter_regions(regions, wall_range)
        if bbox is not None:
            regions = [region for region in regions if _bbox_overlaps(region, bbox)]
        return deepcopy(regions[:bounded_limit])

    def list_by_project(
        self,
        project_id: str,
        *,
        prefix: str | None = None,
        include_pending: bool = True,
        include_error: bool = False,
    ) -> list[CatalogObjectMeta]:
        normalized_prefix = prefix or f"{project_id}/"
        if not normalized_prefix.endswith("/"):
            normalized_prefix = f"{normalized_prefix}/"

        metas: list[CatalogObjectMeta] = []
        for (_, key), meta in self.rows.items():
            if not allowed(meta, project_id):
                continue
            if not key.startswith(normalized_prefix):
                continue
            if not include_pending and meta.state == CatalogState.PENDING:
                continue
            if not include_error and meta.state == CatalogState.ERROR:
                continue
            metas.append(deepcopy(meta))
        return metas

    def search(
        self,
        project_id: str,
        query: str,
        *,
        limit: int = 20,
        modality: str | None = None,
        state: str | None = None,
        tag: str | None = None,
        prefix: str | None = None,
        include_ambient: bool = False,
    ) -> list[CatalogHit]:
        tokens = tokenize(query) if query.strip() else []
        hits: list[CatalogHit] = []
        browse_prefix = prefix
        if browse_prefix and not browse_prefix.endswith("/"):
            browse_prefix = f"{browse_prefix}/"
        for meta in self.list_by_project(
            project_id,
            prefix=browse_prefix,
            include_pending=True,
            include_error=False,
        ):
            if modality and meta.detected_modality != modality:
                continue
            if state and meta.state.value != state:
                continue
            if tag and tag not in meta.tags:
                continue
            if tokens:
                score = score_meta(meta, tokens, query=query)
                if score <= 0:
                    continue
            else:
                score = 1.0
            hits.append(CatalogHit(meta=meta, score=score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    def delete(self, project_id: str, s3_key: str) -> bool:
        return self.rows.pop((project_id, s3_key), None) is not None

    def project_stats(self, project_id: str) -> dict:
        by_state: dict[str, int] = {}
        by_modality: dict[str, int] = {}
        total = 0
        for meta in self.list_by_project(
            project_id,
            prefix=f"{project_id}/",
            include_pending=True,
            include_error=True,
        ):
            total += 1
            by_state[meta.state.value] = by_state.get(meta.state.value, 0) + 1
            by_modality[meta.detected_modality] = by_modality.get(meta.detected_modality, 0) + 1
        return {
            "project_id": project_id,
            "object_count": total,
            "states": by_state,
            "modalities": by_modality,
        }

    def list_s3_keys_for_project(self, project_id: str) -> list[str]:
        return [meta.s3_key for meta in self.list_by_project(project_id, prefix=f"{project_id}/")]
