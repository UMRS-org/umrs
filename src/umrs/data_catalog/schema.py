"""Data catalog schema v1 (MVP)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CatalogRegion:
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
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
