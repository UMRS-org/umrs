"""Serialized workflow vision outputs project only after durable persistence."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from umrs.data_catalog.vision_ingest import project_vision_result
from umrs.data_catalog.vision_regions import project_vision_regions
from umrs.jobs.workflow_vision import extract_workflow_vision_projections

_PROJECT = "project-a"
_IMAGE_KEY = f"{_PROJECT}/images/cells.png"
_IMAGE_SHA256 = "a" * 64
_OUTPUT_KEY = "run-1/vision/perception.json"


def _perception() -> dict[str, Any]:
    return {
        "objects": [
            {"label": "cell", "score": 0.9, "bbox": [10, 20, 110, 220]}
        ],
        "image": {"sha256": _IMAGE_SHA256, "source": _IMAGE_KEY},
        "model": {"name": "sam3", "version": "1.2"},
        "meta": {"prompt": "find cells"},
    }


def _step(perception: Any = None) -> dict[str, Any]:
    return {
        "output_keys": [_OUTPUT_KEY],
        "extra": {"perception": _perception() if perception is None else perception},
    }


def _record(step: Any) -> Any:
    # This is the exact serialized shape written by workflow_runner.
    return SimpleNamespace(results={"steps": {"vision": step}})


def _artifact(name: str = _OUTPUT_KEY, *, ingest: bool | None = None) -> dict[str, Any]:
    # This is the descriptor shape returned by workflow_run._persist_one_blob.
    artifact = {
        "artifact_id": "wfart-0123456789abcdef",
        "registry_id": "registry-1",
        "content_hash": "b" * 64,
        "kind": "s3_uri",
        "source_ref": f"s3://umrs-data/jobs/job-1/attempt_1/{name}",
        "name": name,
        "size_bytes": 123,
    }
    if ingest is not None:
        artifact["ingest"] = ingest
    return artifact


def _extract(step: Any, artifacts: list[dict[str, Any]]) -> list[Any]:
    return extract_workflow_vision_projections(
        record=_record(step), project_id=_PROJECT, artifacts=artifacts
    )


def test_serialized_vision_step_projects_only_persisted_owned_output() -> None:
    perception = _perception()
    expected = project_vision_result(
        {"perception": perception},
        project_id=_PROJECT,
        object_key=_IMAGE_KEY,
        content_sha256=_IMAGE_SHA256,
    )
    assert expected is not None
    expected_regions = project_vision_regions(expected, perception)

    projections = _extract(_step(perception), [_artifact()])

    assert projections == [(expected, expected_regions)]
    projection, regions = projections[0]
    assert projection.asset.content["object_key"] == _IMAGE_KEY
    assert projection.asset.content["content_sha256"] == _IMAGE_SHA256
    assert projection.segmentations[0].content["bbox"] == [10.0, 20.0, 110.0, 220.0]
    assert regions[0].bbox == [10.0, 20.0, 110.0, 220.0]
    assert regions[0].derived_from_key == _IMAGE_KEY
    _assert_output_binding_and_persistence_negatives(perception)
    _assert_malformed_perception_negatives(perception)
    _assert_identity_negatives(perception)


def _assert_output_binding_and_persistence_negatives(
    perception: dict[str, Any],
) -> None:
    # An S3 URI is equivalent to the plain project-namespaced key emitted by
    # VisionStep, but the output-key binding remains exact.
    uri_perception = deepcopy(perception)
    uri_perception["image"]["source"] = f"s3://umrs-data/{_IMAGE_KEY}"
    assert len(_extract(_step(uri_perception), [_artifact()])) == 1

    missing_output_keys = _step(perception)
    del missing_output_keys["output_keys"]
    assert _extract(missing_output_keys, [_artifact()]) == []
    assert _extract(_step(perception), []) == []
    assert _extract(_step(perception), [_artifact("run-1/other.json")]) == []
    assert _extract(_step(perception), [_artifact(ingest=False)]) == []

    # A source_ref suffix or arbitrary result prose is not an output binding.
    misleading = _artifact("run-1/other.json")
    misleading["source_ref"] = f"s3://umrs-data/jobs/job-1/attempt_1/{_OUTPUT_KEY}"
    assert _extract(_step(perception), [misleading]) == []
    prose_step = {"output_keys": [_OUTPUT_KEY], "extra": {"text": "perception"}}
    assert _extract(prose_step, [_artifact()]) == []


def _assert_malformed_perception_negatives(perception: dict[str, Any]) -> None:
    malformed = deepcopy(perception)
    malformed["objects"] = {"not": "a list"}
    assert _extract(_step(malformed), [_artifact()]) == []


def _assert_identity_negatives(perception: dict[str, Any]) -> None:
    for source in (
        "/local/cells.png",
        "https://example.invalid/cells.png",
        "project-b/images/cells.png",
        "images/cells.png",
        "s3://umrs-data/project-b/images/cells.png",
    ):
        invalid_identity = deepcopy(perception)
        invalid_identity["image"]["source"] = source
        assert _extract(_step(invalid_identity), [_artifact()]) == []

    missing_digest = deepcopy(perception)
    del missing_digest["image"]["sha256"]
    assert _extract(_step(missing_digest), [_artifact()]) == []
    malformed_digest = deepcopy(perception)
    malformed_digest["image"]["sha256"] = "not-a-sha256"
    assert _extract(_step(malformed_digest), [_artifact()]) == []

    foreign_claim = deepcopy(perception)
    foreign_claim["project_id"] = "project-b"
    assert _extract(_step(foreign_claim), [_artifact()]) == []
