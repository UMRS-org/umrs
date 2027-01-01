"""Deterministic knowledge-node projection for vision perception envelopes."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

import pytest
from umrs.data_catalog.vision_ingest import project_vision_result
from umrs.knowledge.graph_registry import default_graph_id
from umrs.schemas.vision import DetectedObject, VisionPerception

_PROJECT = "project-a"
_KEY = "project-a/images/cells.png"
_SHA256 = "a" * 64


def _perception_payload() -> dict[str, Any]:
    return {
        "objects": [
            {
                "label": "cell",
                "score": 0.9,
                "bbox": [10, 20, 110, 220],
                "attributes": {"embedding": ["heavy", "values"]},
            },
            {"label": "  ", "score": 0.8},
            {"label": "nan", "score": float("nan")},
            {"label": "infinite", "score": float("inf")},
            {"label": "low", "score": -0.01},
            {"label": "high", "score": 1.01},
            {"label": "nucleus", "score": 0.75, "bbox": [100.5, 120.25, 200.75, 240.5]},
        ],
        "image": {"width": 640, "height": 480},
        "model": {"name": "sam3", "version": "1.2"},
        "meta": {"prompt": "find every cell", "masks_uri": "s3://results/masks.json"},
        "embeddings_ref": "s3://results/heavy-embeddings.npy",
    }


def _envelope() -> dict[str, Any]:
    return {
        "perception": _perception_payload(),
        "project_id": _PROJECT,
        "object_key": _KEY,
        "content_sha256": _SHA256,
        "status": "success",
        "extra": {"perception": {"objects": [{"label": "unrelated"}]}},
    }


def _project(result: Any, **identity: str) -> Any:
    arguments = {"project_id": _PROJECT, "object_key": _KEY, "content_sha256": _SHA256}
    arguments.update(identity)
    return project_vision_result(result, **arguments)


def _content_hash(content: dict[str, Any]) -> str:
    serialized = json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _assert_asset(asset: Any) -> None:
    assert asset.project_id == _PROJECT
    assert asset.node_type == "file"
    assert asset.node_class == "r4:Asset"
    assert asset.graph_id == default_graph_id(_PROJECT)
    assert asset.content["object_key"] == _KEY
    assert asset.content["content_sha256"] == _SHA256
    assert asset.attrs == {"r4:checksum": _SHA256}
    assert asset.content_hash == _content_hash(asset.content)


def _assert_segmentation_node(node: Any) -> None:
    assert node.project_id == _PROJECT
    assert node.node_type == "entity"
    assert node.node_class == "r4:Segmentation"
    assert node.graph_id == default_graph_id(_PROJECT)
    assert node.content_hash == _content_hash(node.content)


def _assert_segmentations(segmentations: tuple[Any, ...]) -> None:
    assert len(segmentations) == 2
    assert [node.content["object_index"] for node in segmentations] == [0, 6]
    assert [node.label for node in segmentations] == ["cell", "nucleus"]
    for node in segmentations:
        _assert_segmentation_node(node)


def _assert_segmentation_content(node: Any) -> None:
    assert node.content["prompt"] == "find every cell"
    assert node.content["model"] == {"name": "sam3", "version": "1.2"}
    assert "embeddings_ref" not in node.content
    assert "attributes" not in node.content
    assert "heavy-embeddings" not in json.dumps(node.content)


def _assert_changed_identities(original: Any, changed: Any) -> None:
    assert changed.asset.node_id != original.asset.node_id
    assert changed.asset.natural_key != original.asset.natural_key
    for before, after in zip(original.segmentations, changed.segmentations, strict=True):
        assert after.node_id != before.node_id
        assert after.natural_key != before.natural_key


def _assert_identity_derivation(projection: Any) -> None:
    envelope = {"perception": _perception_payload()}
    other_project = _project(envelope, project_id="project-b")
    other_object = _project(envelope, object_key="project-a/images/other.png")
    _assert_changed_identities(projection, other_project)
    _assert_changed_identities(projection, other_object)

    revised = _project(envelope, content_sha256="b" * 64)
    assert revised.asset.node_id == projection.asset.node_id
    assert revised.asset.natural_key == projection.asset.natural_key
    for before, after in zip(projection.segmentations, revised.segmentations, strict=True):
        assert after.node_id != before.node_id
        assert after.natural_key != before.natural_key
        assert after.content_hash != before.content_hash


def _assert_original_indices_survive_repair() -> None:
    original = _project(_envelope())
    repaired_envelope = _envelope()
    repaired_envelope["perception"]["objects"][1]["label"] = "repaired"
    repaired = _project(repaired_envelope)
    original_by_index = {node.content["object_index"]: node for node in original.segmentations}
    repaired_by_index = {node.content["object_index"]: node for node in repaired.segmentations}
    assert repaired_by_index[0].node_id == original_by_index[0].node_id
    assert repaired_by_index[6].node_id == original_by_index[6].node_id
    assert repaired_by_index[1].node_id not in {node.node_id for node in original.segmentations}


def _assert_input_refusals() -> None:
    assert _project({}) is None
    assert _project(_perception_payload()) is None
    assert _project({"extra": {"perception": _perception_payload()}}) is None
    for unsupported in ("result", 42, ["perception"]):
        with pytest.raises(TypeError):
            _project(unsupported)
    with pytest.raises(TypeError):
        _project({"perception": "not a perception"})


def _assert_overflowing_scores_are_skipped() -> None:
    objects = [
        {"label": "overflow", "score": 10**400},
        {"label": "kept", "score": 0.5},
    ]
    from_mapping = _project({"perception": {"objects": objects}})
    direct = _project(
        VisionPerception(
            objects=[
                DetectedObject(label=str(item["label"]), score=item["score"]) for item in objects
            ]
        )
    )
    assert from_mapping is not None
    assert direct is not None
    assert [node.content["object_index"] for node in from_mapping.segmentations] == [1]
    assert from_mapping.segmentations[0].node_id == direct.segmentations[0].node_id


def _assert_malformed_siblings_keep_indices() -> None:
    payload = _perception_payload()
    payload["objects"] = [
        {"label": "first", "score": 0.5},
        {"score": 0.5},
        {"label": "last", "score": 0.5},
    ]
    projection = _project({"perception": payload})
    assert projection is not None
    assert [node.content["object_index"] for node in projection.segmentations] == [0, 2]


def _assert_identity_refusals() -> None:
    mismatches = {
        "project_id": "project-b",
        "object_key": "project-a/images/other.png",
        "content_sha256": "b" * 64,
    }
    for name, wrong_value in mismatches.items():
        envelope = _envelope()
        envelope[name] = wrong_value
        with pytest.raises(ValueError, match=name):
            _project(envelope)
        nested = _envelope()
        nested["perception"][name] = wrong_value
        with pytest.raises(ValueError, match=name):
            _project(nested)


def _assert_required_identity() -> None:
    for name in ("project_id", "object_key", "content_sha256"):
        for blank in ("", "   "):
            with pytest.raises(ValueError, match=name):
                _project(_envelope(), **{name: blank})


def test_vision_perception_projects_deterministic_asset_and_segmentation_nodes() -> None:
    envelope = _envelope()
    projection = _project(envelope)

    assert projection == _project(deepcopy(envelope))
    assert projection == _project(VisionPerception.from_dict(_perception_payload()))
    _assert_asset(projection.asset)
    _assert_segmentations(projection.segmentations)
    for node in projection.segmentations:
        _assert_segmentation_content(node)
    _assert_identity_derivation(projection)
    _assert_original_indices_survive_repair()
    _assert_input_refusals()
    _assert_overflowing_scores_are_skipped()
    _assert_malformed_siblings_keep_indices()
    _assert_identity_refusals()
    _assert_required_identity()
