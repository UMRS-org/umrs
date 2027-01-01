"""Catalog search and read (Postgres metadata + S3 bytes)."""

from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Any, Literal

from .pg_store import CatalogMetaStore
from .schema import CatalogRegion
from .scoring import CatalogHit, allowed, score_meta, tokenize
from .store import get_object_range
from .wall_clock import normalize_wall_clock_bounds

ReadSource = Literal["auto", "raw", "extracted"]

# Backward-compatible aliases for tests
_allowed = allowed
_score_meta = score_meta
_tokenize = tokenize


def _validate_region_time_filters(
    time_start_s: float | None, time_end_s: float | None
) -> None:
    if (time_start_s is None) != (time_end_s is None):
        raise ValueError("time_start_s and time_end_s must be supplied together")
    if time_start_s is None or time_end_s is None:
        return
    if not isfinite(time_start_s) or not isfinite(time_end_s):
        raise ValueError("time bounds must be finite")
    if time_start_s > time_end_s:
        raise ValueError("time_start_s must be less than or equal to time_end_s")


def _validate_region_bbox_filter(bbox: list[float] | None) -> None:
    if bbox is None:
        return
    if len(bbox) != 4:
        raise ValueError("bbox must contain exactly four coordinates")
    if not all(isfinite(value) for value in bbox):
        raise ValueError("bbox coordinates must be finite")
    if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        raise ValueError("bbox minimum coordinates must not exceed maximum coordinates")


def _validate_region_filters(
    time_start_s: float | None,
    time_end_s: float | None,
    bbox: list[float] | None,
) -> None:
    _validate_region_time_filters(time_start_s, time_end_s)
    _validate_region_bbox_filter(bbox)


def search_catalog(
    meta_store: CatalogMetaStore,
    *,
    query: str,
    project_id: str,
    limit: int = 20,
    modality: str | None = None,
    state: str | None = None,
    tag: str | None = None,
    prefix: str | None = None,
    include_ambient: bool = False,
) -> list[CatalogHit]:
    """Lexical search over catalog metadata with project ACL filtering."""
    return meta_store.search(
        project_id,
        query,
        limit=limit,
        modality=modality,
        state=state,
        tag=tag,
        prefix=prefix,
        include_ambient=include_ambient,
    )


def resolve_read_source(meta, source: ReadSource) -> Literal["raw", "extracted"]:
    """Pick whether to read raw object bytes or the extracted-text sidecar."""
    if source == "raw":
        return "raw"
    if source == "extracted":
        return "extracted"
    if meta.detected_modality == "document" and meta.extracted_text_ref:
        return "extracted"
    return "raw"


def list_catalog_regions(
    meta_store: CatalogMetaStore,
    *,
    project_id: str,
    s3_key: str,
    limit: int = 100,
    time_start_s: float | None = None,
    time_end_s: float | None = None,
    bbox: list[float] | None = None,
    region_kind: str | None = None,
    wall_start: datetime | None = None,
    wall_end: datetime | None = None,
) -> list[CatalogRegion]:
    """List one object's region anchors after the catalog object ACL check."""
    if not s3_key.startswith(f"{project_id}/"):
        raise PermissionError("access denied: object key is outside the project")
    _validate_region_filters(time_start_s, time_end_s, bbox)
    wall_range = normalize_wall_clock_bounds(wall_start, wall_end)
    meta = meta_store.get(project_id, s3_key)
    if meta is None or not allowed(meta, project_id):
        raise PermissionError("access denied for object")
    return meta_store.list_regions(
        project_id,
        s3_key,
        limit=limit,
        time_start_s=time_start_s,
        time_end_s=time_end_s,
        bbox=bbox,
        region_kind=region_kind,
        wall_start=wall_range[0] if wall_range is not None else None,
        wall_end=wall_range[1] if wall_range is not None else None,
    )


def read_catalog_object(
    s3_client: Any,
    bucket: str,
    meta_store: CatalogMetaStore,
    *,
    s3_key: str,
    project_id: str,
    offset: int = 0,
    length: int = 1_048_576,
    source: ReadSource = "auto",
) -> dict[str, Any]:
    """
    Read catalog object content (bounded) after ACL check.

    ``source=auto`` reads extracted text for documents when ``extracted_text_ref``
    exists; otherwise reads raw object bytes.
    """
    meta = meta_store.get(project_id, s3_key)
    if meta is None or not allowed(meta, project_id):
        raise PermissionError("access denied for object")

    if not s3_key.startswith(f"{project_id}/"):
        raise PermissionError("access denied for object")

    resolved = resolve_read_source(meta, source)
    if resolved == "extracted":
        if not meta.extracted_text_ref:
            raise ValueError("no extracted text available for object")
        read_key = meta.extracted_text_ref
    else:
        read_key = s3_key

    chunk, total = get_object_range(
        s3_client,
        bucket,
        read_key,
        offset=offset,
        length=length,
    )
    truncated = offset + len(chunk) < total

    text: str | None = None
    if resolved == "extracted":
        text = chunk.decode("utf-8")
    else:
        try:
            text = chunk.decode("utf-8")
        except UnicodeDecodeError:
            text = None

    payload: dict[str, Any] = {
        "s3_key": s3_key,
        "offset": offset,
        "length": len(chunk),
        "total_size": total,
        "truncated": truncated,
        "text": text,
        "read_source": resolved,
        "meta": meta.to_dict(),
    }
    if resolved == "extracted":
        payload["extracted_text_ref"] = meta.extracted_text_ref
    return payload
