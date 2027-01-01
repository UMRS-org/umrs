"""Pure projection of vision perceptions into catalog knowledge nodes."""

from __future__ import annotations

import hashlib
import json
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

from umrs.knowledge.graph_registry import default_graph_id
from umrs.knowledge.store import KnowledgeNode
from umrs.schemas.vision import DetectedObject, VisionPerception

_IDENTITY_FIELDS = ("project_id", "object_key", "content_sha256")


@dataclass(frozen=True)
class VisionResultProjection:
    """Node values for one catalog object and its valid vision detections."""

    asset: KnowledgeNode
    segmentations: tuple[KnowledgeNode, ...]


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _canonical_hash(value: Any) -> str:
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(serialized).hexdigest()


def _check_envelope_identity(
    payload: Mapping[str, Any], identity: dict[str, str]
) -> None:
    for name in _IDENTITY_FIELDS:
        if name in payload and payload[name] != identity[name]:
            raise ValueError(
                f"vision envelope {name} does not match the catalog identity"
            )


def _safe_object_payload(item: Any) -> dict[str, Any]:
    """Keep malformed entries as invalid placeholders, preserving their index."""

    if not isinstance(item, Mapping):
        return {"label": "", "score": 0.0}
    candidate = dict(item)
    try:
        DetectedObject.from_dict(candidate)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return {"label": "", "score": 0.0}
    return candidate


def _perception_from_mapping(payload: Mapping[str, Any]) -> VisionPerception:
    """Normalize the narrow wire envelope through the vision schema."""

    objects = payload.get("objects")
    if not isinstance(objects, (list, tuple)):
        return VisionPerception.from_dict(dict(payload))
    safe_objects = [_safe_object_payload(item) for item in objects]
    return VisionPerception.from_dict({**dict(payload), "objects": safe_objects})


def _perception(result: Any, identity: dict[str, str]) -> VisionPerception | None:
    if isinstance(result, VisionPerception):
        return result
    if not isinstance(result, Mapping):
        raise TypeError(
            "vision result must be VisionPerception or a perception envelope"
        )
    if "perception" not in result:
        return None
    _check_envelope_identity(result, identity)
    envelope = result["perception"]
    if isinstance(envelope, VisionPerception):
        return envelope
    if not isinstance(envelope, Mapping):
        raise TypeError("the perception member must be VisionPerception or a mapping")
    _check_envelope_identity(envelope, identity)
    return _perception_from_mapping(envelope)


def _prediction_score(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return score if isfinite(score) and 0.0 <= score <= 1.0 else None


def _asset_node(identity: dict[str, str]) -> KnowledgeNode:
    project_id = identity["project_id"]
    object_key = identity["object_key"]
    source = {"project_id": project_id, "object_key": object_key}
    digest = _canonical_hash(source)
    content = {"kind": "catalog_asset", **identity}
    return KnowledgeNode(
        node_id=f"catalog-asset-{digest[:32]}",
        project_id=project_id,
        label=posixpath.basename(object_key) or object_key,
        node_type="file",
        node_class="r4:Asset",
        natural_key=f"catalog-object:{project_id}:{object_key}",
        content=content,
        content_hash=_canonical_hash(content),
        attrs={"r4:checksum": identity["content_sha256"]},
        graph_id=default_graph_id(project_id),
    )


def _segmentation_node(
    item: DetectedObject,
    index: int,
    asset: KnowledgeNode,
    perception: VisionPerception,
    content_sha256: str,
) -> KnowledgeNode | None:
    if not isinstance(item, DetectedObject):
        return None
    score = _prediction_score(item.score)
    if not isinstance(item.label, str) or not item.label.strip() or score is None:
        return None
    source_identity = {
        "asset_node_id": asset.node_id,
        "content_sha256": content_sha256,
        "object_index": index,
    }
    digest = _canonical_hash(source_identity)
    content = {
        "kind": "vision_segmentation",
        **source_identity,
        "label": item.label,
        "score": score,
        "bbox": list(item.bbox) if item.bbox is not None else None,
        "prompt": perception.meta.get("prompt"),
        "model": {
            "name": perception.model.name,
            "version": perception.model.version,
        },
    }
    return KnowledgeNode(
        node_id=f"catalog-segmentation-{digest[:32]}",
        project_id=asset.project_id,
        label=item.label,
        node_type="entity",
        node_class="r4:Segmentation",
        natural_key=f"catalog-vision:{asset.node_id}:{content_sha256}:{index}",
        content=content,
        content_hash=_canonical_hash(content),
        graph_id=default_graph_id(asset.project_id),
    )


def project_vision_result(
    result: Any,
    *,
    project_id: str,
    object_key: str,
    content_sha256: str,
) -> VisionResultProjection | None:
    """Project one narrow perception envelope without performing any I/O.

    The only accepted mapping is one with a top-level ``perception`` member.
    Optional identity members on that envelope must exactly match the explicit
    catalog identity. Invalid detections are omitted without renumbering the
    original object indices used to derive segmentation identities.
    """

    identity = {
        "project_id": _required_text(project_id, "project_id"),
        "object_key": _required_text(object_key, "object_key"),
        "content_sha256": _required_text(content_sha256, "content_sha256"),
    }
    perception = _perception(result, identity)
    if perception is None:
        return None
    asset = _asset_node(identity)
    segmentations = tuple(
        node
        for index, item in enumerate(perception.objects)
        if (
            node := _segmentation_node(
                item, index, asset, perception, identity["content_sha256"]
            )
        )
        is not None
    )
    return VisionResultProjection(asset=asset, segmentations=segmentations)


__all__ = ["VisionResultProjection", "project_vision_result"]
