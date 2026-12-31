"""Data catalog schema v1 (MVP)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal, localcontext
from enum import Enum
from math import isfinite
from typing import Any


class CatalogState(str, Enum):
    """Per-object catalog lifecycle state."""

    PENDING = "pending"
    READY = "ready"
    ERROR = "error"


@dataclass
class CatalogObjectMeta:
    """Per-object metadata stored in Postgres ``catalog_objects``."""

    s3_key: str
    object_etag: str
    state: CatalogState
    owner: str
    acl_scope: str
    updated_at: str
    summary: str = ""
    deterministic_summary: str = ""
    perception_summary: str | None = None
    perception_model: str | None = None
    tags: list[str] = field(default_factory=list)
    filename_signals: list[str] = field(default_factory=list)
    detected_modality: str = "unknown"
    extracted_text_ref: str | None = None
    extracted_knowledge_ref: str | None = None
    error_note: str | None = None
    content_sha256: str | None = None
    checksum_basis: str = "raw_bytes"
    size_bytes: int | None = None
    mime_type: str | None = None
    storage_ref: str | None = None
    asset_class: str = "unknown"
    facets: dict[str, Any] = field(default_factory=dict)
    facets_extractor: str | None = None
    node_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["state"] = self.state.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CatalogObjectMeta:
        state_raw = data.get("state", CatalogState.PENDING.value)
        state = CatalogState(state_raw) if isinstance(state_raw, str) else state_raw
        return cls(
            s3_key=str(data["s3_key"]),
            object_etag=str(data.get("object_etag", "")),
            state=state,
            owner=str(data.get("owner", "")),
            acl_scope=str(data.get("acl_scope", "")),
            updated_at=str(data.get("updated_at", "")),
            summary=str(data.get("summary", "")),
            deterministic_summary=str(
                data.get("deterministic_summary") or data.get("summary", "")
            ),
            perception_summary=data.get("perception_summary"),
            perception_model=data.get("perception_model"),
            tags=list(data.get("tags") or []),
            filename_signals=list(data.get("filename_signals") or []),
            detected_modality=str(data.get("detected_modality", "unknown")),
            extracted_text_ref=data.get("extracted_text_ref"),
            extracted_knowledge_ref=data.get("extracted_knowledge_ref"),
            error_note=data.get("error_note"),
            content_sha256=data.get("content_sha256"),
            checksum_basis=str(data.get("checksum_basis") or "raw_bytes"),
            size_bytes=data.get("size_bytes"),
            mime_type=data.get("mime_type"),
            storage_ref=data.get("storage_ref"),
            asset_class=str(data.get("asset_class") or "unknown"),
            facets=dict(data.get("facets") or {}),
            facets_extractor=data.get("facets_extractor"),
            node_id=data.get("node_id"),
        )

    @classmethod
    def pending(
        cls,
        *,
        s3_key: str,
        object_etag: str,
        owner: str,
        acl_scope: str,
        filename: str | None = None,
    ) -> CatalogObjectMeta:
        signals: list[str] = []
        if filename:
            signals.append(filename)
        return cls(
            s3_key=s3_key,
            object_etag=object_etag,
            state=CatalogState.PENDING,
            owner=owner,
            acl_scope=acl_scope,
            updated_at=_utc_now(),
            filename_signals=signals,
            detected_modality="unknown",
        )


_REGION_KINDS = frozenset(
    {
        "interval",
        "frame",
        "bbox",
        "interval_bbox",
        "polygon",
        "mask",
        "slice_range",
        "tile",
        "voxel_box",
        "rows",
        "text_span",
        # Persisted by the original catalog-region schema.
        "media",
    }
)
_REGION_ROLES = frozenset({"observation", "annotation", "prediction", "ground_truth"})
_TIME_BASES = frozenset({"seconds", "media_seconds"})


@dataclass
class CatalogRegion:
    """A data-only media, page, polygon or time anchor in a catalog object.

    Regions are catalogue sub-objects, not knowledge-graph nodes.  The
    optional ``node_id`` is only an anchor to an existing node; this record
    does not create graph data or run a media probe.
    """

    region_id: str
    node_id: str | None
    content_sha256: str
    region_kind: str
    region_index: int
    time_start_s: float | None = None
    time_end_s: float | None = None
    time_origin: str | None = None
    time_basis: str | None = None
    bbox: list[float] | None = None
    page: int | None = None
    polygon: list[list[float]] | None = None
    confidence: float | None = None
    extractor: str | None = None
    extractor_version: str | None = None
    derived_from_key: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    fragment: str | None = None

    def __post_init__(self) -> None:
        _validate_addressing_vocabularies(
            {
                "region_kind": self.region_kind,
                "time_basis": self.time_basis,
                "attrs": self.attrs,
            }
        )
        try:
            canonical = self._canonical_fragment()
        except (ArithmeticError, TypeError, ValueError):
            # Legacy DOUBLE PRECISION rows may contain non-finite coordinates.
            if self.fragment is not None:
                raise ValueError("fragment must match the canonical region coordinates") from None
            return
        if self.fragment is not None and self.fragment != canonical:
            raise ValueError("fragment must match the canonical region coordinates")
        self.fragment = canonical

    def _canonical_fragment(self) -> str | None:
        """Build the W3C address without inventing incomplete anchors."""
        parts: list[str] = []
        # Use a fresh context: arithmetic and normalize() must not inherit ambient
        # precision, rounding, exponent limits, or traps from the caller.
        context = Context(prec=100, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX)
        with localcontext(context):
            if self.time_start_s is not None and self.time_end_s is not None:
                start = _fragment_decimal(self.time_start_s)
                end = _fragment_decimal(self.time_end_s)
                parts.append(f"t={_fragment_number(start)},{_fragment_number(end)}")
            if self.bbox is not None and len(self.bbox) == 4:
                x1, y1, x2, y2 = (_fragment_decimal(value) for value in self.bbox)
                # Catalog bbox coordinates are opposite corners; W3C uses width/height.
                coordinates = (x1, y1, x2 - x1, y2 - y1)
                parts.append("xywh=" + ",".join(_fragment_number(v) for v in coordinates))
        return "#" + "&".join(parts) if parts else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CatalogRegion:
        _validate_addressing_vocabularies(data)
        _validate_anchor_shapes(data)
        _validate_finite_anchors(data)
        _validate_anchor_order(data)
        return cls(
            region_id=data["region_id"],
            node_id=data.get("node_id"),
            content_sha256=data["content_sha256"],
            region_kind=data["region_kind"],
            region_index=data["region_index"],
            time_start_s=data.get("time_start_s"),
            time_end_s=data.get("time_end_s"),
            time_origin=data.get("time_origin"),
            time_basis=data.get("time_basis"),
            bbox=data.get("bbox"),
            page=data.get("page"),
            polygon=data.get("polygon"),
            confidence=data.get("confidence"),
            extractor=data.get("extractor"),
            extractor_version=data.get("extractor_version"),
            derived_from_key=data.get("derived_from_key"),
            attrs=dict(data.get("attrs") or {}),
            fragment=data.get("fragment"),
        )


def _validate_addressing_vocabularies(data: dict[str, Any]) -> None:
    """Reject addresses outside the ADR-082 vocabulary before persistence."""
    if data.get("region_kind") is None:
        raise ValueError("unknown region_kind: None")
    values = (
        ("region_kind", data.get("region_kind"), _REGION_KINDS),
        ("role", (data.get("attrs") or {}).get("role"), _REGION_ROLES),
        ("time_basis", data.get("time_basis"), _TIME_BASES),
    )
    for field_name, value, allowed in values:
        if value is not None and (not isinstance(value, str) or value not in allowed):
            raise ValueError(f"unknown {field_name}: {value!r}")


def _validate_anchor_shapes(data: dict[str, Any]) -> None:
    bbox = data.get("bbox")
    if bbox is not None and len(bbox) != 4:
        raise ValueError("bbox must contain exactly four coordinates")

    polygon = data.get("polygon")
    if polygon is None:
        return
    if len(polygon) < 3:
        raise ValueError("polygon must contain at least three points")
    for point in polygon:
        if len(point) != 2:
            raise ValueError("polygon points must contain exactly two coordinates")


def _validate_finite_anchors(data: dict[str, Any]) -> None:
    for field_name in ("time_start_s", "time_end_s", "confidence"):
        value = data.get(field_name)
        if value is not None:
            _require_finite(value, field_name)

    bbox = data.get("bbox")
    if bbox is not None:
        for coordinate in bbox:
            _require_finite(coordinate, "bbox")

    polygon = data.get("polygon")
    if polygon is not None:
        for point in polygon:
            for coordinate in point:
                _require_finite(coordinate, "polygon")


def _require_finite(value: Any, field_name: str) -> None:
    try:
        finite = isfinite(value)
    except TypeError:
        raise ValueError(f"{field_name} must be numeric") from None
    if not finite:
        raise ValueError(f"{field_name} must be finite")


def _validate_anchor_order(data: dict[str, Any]) -> None:
    start = data.get("time_start_s")
    end = data.get("time_end_s")
    if start is not None and end is not None and start > end:
        raise ValueError("time_start_s must be less than or equal to time_end_s")

    bbox = data.get("bbox")
    if bbox is not None and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        if x1 > x2 or y1 > y2:
            raise ValueError("bbox corners must satisfy x1 <= x2 and y1 <= y2")


def _fragment_decimal(value: float) -> Decimal:
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("region fragment coordinates must be finite")
    return number


def _fragment_number(value: Decimal) -> str:
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
