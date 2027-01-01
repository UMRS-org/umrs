"""Pure projection of vision detections into deterministic catalog regions.

The node projection remains the source of segmentation anchors.  This module
only creates :class:`CatalogRegion` values; it never writes nodes, regions, or
other catalog state.  When the original perception is supplied, its bounding
boxes are checked before the vision schema can coerce them to floats.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from math import isfinite
from typing import Any

from umrs.schemas.vision import DetectedObject, ModelInfo, VisionPerception

from .schema import CatalogRegion
from .vision_ingest import VisionResultProjection, project_vision_result


def _canonical_hash(value: Any) -> str:
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(serialized).hexdigest()


def _source_identity(projection: VisionResultProjection) -> dict[str, str]:
    asset = projection.asset
    identity = {
        "project_id": asset.project_id,
        "object_key": asset.content.get("object_key"),
        "content_sha256": asset.content.get("content_sha256"),
    }
    if any(not isinstance(value, str) or not value for value in identity.values()):
        raise ValueError("vision projection is missing its source identity")
    return identity  # type: ignore[return-value]


def _perception_payload(value: Any) -> VisionPerception | Mapping[str, Any] | None:
    if isinstance(value, VisionPerception):
        return value
    if not isinstance(value, Mapping):
        return None
    payload = value.get("perception", value)
    if isinstance(payload, (VisionPerception, Mapping)):
        return payload
    return None


def _model_info(payload: VisionPerception | Mapping[str, Any]) -> ModelInfo:
    if isinstance(payload, VisionPerception):
        return payload.model
    model = payload.get("model", {})
    if isinstance(model, ModelInfo):
        return model
    if isinstance(model, Mapping):
        return ModelInfo.from_dict(dict(model))
    return ModelInfo()


def _raw_item(payload: VisionPerception | Mapping[str, Any], index: int) -> Any:
    objects = (
        payload.objects
        if isinstance(payload, VisionPerception)
        else payload.get("objects", [])
    )
    if not isinstance(objects, (list, tuple)) or index >= len(objects):
        return None
    return objects[index]


def _detected_object(item: Any) -> DetectedObject | None:
    if isinstance(item, DetectedObject):
        return item
    if not isinstance(item, Mapping):
        return None
    try:
        return DetectedObject.from_dict(dict(item))
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def _raw_bbox(item: Any) -> Any:
    if isinstance(item, DetectedObject):
        return item.bbox
    return item.get("bbox") if isinstance(item, Mapping) else None


def _pixel_coordinate(value: Any) -> float | None:
    # bool is an int subclass, but is not a pixel coordinate.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        coordinate = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not isfinite(coordinate) or coordinate < 0:
        return None
    return coordinate


def _pixel_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    coordinates = [_pixel_coordinate(coordinate) for coordinate in value]
    if any(coordinate is None for coordinate in coordinates):
        return None
    bbox = [float(coordinate) for coordinate in coordinates if coordinate is not None]
    return _ordered_bbox(bbox)


def _ordered_bbox(bbox: list[float]) -> list[float] | None:
    x1, y1, x2, y2 = bbox
    if x1 > x2 or y1 > y2:
        return None
    return bbox


def _prediction_score(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return score if isfinite(score) and 0.0 <= score <= 1.0 else None


def _region_id(identity: dict[str, str], index: int) -> str:
    digest = _canonical_hash({**identity, "object_index": index})
    return f"catalog-region-{digest[:32]}"


def _bbox_region(
    node: Any,
    item: Any,
    *,
    index: int,
    identity: dict[str, str],
    model: ModelInfo,
) -> CatalogRegion | None:
    bbox = _pixel_bbox(_raw_bbox(item))
    detected = _detected_object(item)
    if bbox is None or detected is None:
        return None
    score = _prediction_score(detected.score)
    if (
        score is None
        or not isinstance(detected.label, str)
        or not detected.label.strip()
    ):
        return None
    return CatalogRegion(
        region_id=_region_id(identity, index),
        node_id=node.node_id,
        content_sha256=identity["content_sha256"],
        region_kind="bbox",
        region_index=index,
        bbox=bbox,
        confidence=score,
        extractor=model.name,
        extractor_version=model.version,
        derived_from_key=identity["object_key"],
        attrs={"role": "prediction", "label": detected.label, "score": score},
    )


def _projection_regions(
    projection: VisionResultProjection,
    payload: VisionPerception | Mapping[str, Any] | None,
) -> tuple[CatalogRegion, ...]:
    # Node content contains schema-coerced floats.  Without the source payload
    # there is no way to distinguish a valid 1.0 from a coerced boolean True.
    if payload is None:
        return ()
    identity = _source_identity(projection)
    model = _model_info(payload)
    regions: list[CatalogRegion] = []
    for node in projection.segmentations:
        index = node.content.get("object_index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            continue
        item = _raw_item(payload, index)
        node_model = model or _model_info(node.content)
        region = _bbox_region(
            node,
            item,
            index=index,
            identity=identity,
            model=node_model,
        )
        if region is not None:
            regions.append(region)
    return tuple(regions)


def _resolve_projection(
    source: Any,
    perception: Any,
    *,
    project_id: str | None,
    object_key: str | None,
    content_sha256: str | None,
) -> tuple[VisionResultProjection | None, Any]:
    if isinstance(source, VisionResultProjection):
        return source, perception
    if isinstance(perception, VisionResultProjection):
        return perception, source
    if perception is not None:
        raise TypeError("perception is only needed with a node projection")
    if project_id is None or object_key is None or content_sha256 is None:
        raise TypeError("project_id, object_key and content_sha256 are required")
    projection = project_vision_result(
        source,
        project_id=project_id,
        object_key=object_key,
        content_sha256=content_sha256,
    )
    return projection, source


def project_vision_regions(
    source: Any,
    perception: Any = None,
    *,
    project_id: str | None = None,
    object_key: str | None = None,
    content_sha256: str | None = None,
) -> tuple[CatalogRegion, ...]:
    """Return valid bbox regions without performing any persistence.

    The preferred form is ``project_vision_regions(projection, perception)``,
    where ``projection`` comes from :func:`project_vision_result` and
    ``perception`` is the original envelope or ``VisionPerception``.  For
    convenience, the same narrow envelope accepted by the node projection can
    be passed alone with ``project_id``, ``object_key`` and ``content_sha256``;
    the node projection is then performed in memory.  The original perception
    is required with a node projection because node content has already been
    coerced by the vision schema and cannot validate source coordinate types.
    Without it, no regions are returned.
    """

    projection, raw_perception = _resolve_projection(
        source,
        perception,
        project_id=project_id,
        object_key=object_key,
        content_sha256=content_sha256,
    )
    if projection is None:
        return ()
    payload = _perception_payload(raw_perception)
    return _projection_regions(projection, payload)


def project_vision_result_regions(
    result: Any,
    *,
    project_id: str,
    object_key: str,
    content_sha256: str,
) -> tuple[CatalogRegion, ...]:
    """Project one narrow vision envelope directly to pure region values."""

    return project_vision_regions(
        result,
        project_id=project_id,
        object_key=object_key,
        content_sha256=content_sha256,
    )


__all__ = ["project_vision_regions", "project_vision_result_regions"]
