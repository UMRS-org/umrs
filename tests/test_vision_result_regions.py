"""Pure pixel-bbox region projection for vision detections."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from umrs.data_catalog.vision_ingest import project_vision_result
from umrs.data_catalog.vision_regions import project_vision_regions

_PROJECT = "project-a"
_KEY = "project-a/images/cells.png"
_SHA256 = "a" * 64


def _envelope(objects: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "perception": {
            "objects": objects
            if objects is not None
            else [
                {"label": "cell", "score": 0.9, "bbox": [10, 20, 110, 220]},
                {"label": "bad", "score": 0.8, "bbox": [1, 2, 3]},
                {"label": "nucleus", "score": 0.75, "bbox": [100.5, 120.25, 200.75, 240.5]},
            ],
            "model": {"name": "sam3", "version": "1.2"},
            "meta": {"prompt": "find cells"},
        }
    }


def _regions(
    envelope: dict[str, Any],
    *,
    project_id: str = _PROJECT,
    object_key: str = _KEY,
    content_sha256: str = _SHA256,
) -> tuple[Any, tuple[Any, ...]]:
    projection = project_vision_result(
        envelope,
        project_id=project_id,
        object_key=object_key,
        content_sha256=content_sha256,
    )
    assert projection is not None
    regions = project_vision_regions(projection, envelope)
    return projection, regions


def _assert_region_values(regions: tuple[Any, ...]) -> None:
    assert len(regions) == 2
    assert [region.region_index for region in regions] == [0, 2]
    assert [region.bbox for region in regions] == [
        [10.0, 20.0, 110.0, 220.0],
        [100.5, 120.25, 200.75, 240.5],
    ]
    assert (regions[0].region_kind, regions[1].region_kind) == ("bbox", "bbox")
    assert (regions[0].derived_from_key, regions[1].derived_from_key) == (_KEY, _KEY)
    assert (regions[0].content_sha256, regions[1].content_sha256) == (_SHA256, _SHA256)


def _assert_region_anchors(projection: Any, regions: tuple[Any, ...]) -> None:
    by_index = {node.content["object_index"]: node for node in projection.segmentations}
    assert [region.node_id for region in regions] == [
        by_index[0].node_id,
        by_index[2].node_id,
    ]
    assert all(region.node_id != projection.asset.node_id for region in regions)


def _assert_region_metadata(regions: tuple[Any, ...]) -> None:
    assert [region.confidence for region in regions] == [0.9, 0.75]
    assert all(region.extractor == "sam3" for region in regions)
    assert all(region.extractor_version == "1.2" for region in regions)
    assert [region.attrs for region in regions] == [
        {"role": "prediction", "label": "cell", "score": 0.9},
        {"role": "prediction", "label": "nucleus", "score": 0.75},
    ]


def _region_ids(regions: tuple[Any, ...]) -> list[str]:
    return [region.region_id for region in regions]


def _assert_retry_and_identity(envelope: dict[str, Any], regions: tuple[Any, ...]) -> None:
    retry = _regions(deepcopy(envelope))[1]
    assert retry == regions
    assert _region_ids(retry) == _region_ids(regions)

    other_project = _regions(envelope, project_id="project-b")[1]
    other_revision = _regions(envelope, content_sha256="b" * 64)[1]
    assert set(_region_ids(regions)).isdisjoint(_region_ids(other_project))
    assert set(_region_ids(regions)).isdisjoint(_region_ids(other_revision))


def test_vision_perception_projects_pixel_bbox_regions() -> None:
    envelope = _envelope()
    projection, regions = _regions(envelope)

    _assert_region_values(regions)
    _assert_region_anchors(projection, regions)
    _assert_region_metadata(regions)
    _assert_retry_and_identity(envelope, regions)


def test_invalid_boxes_do_not_suppress_valid_siblings() -> None:
    objects = [
        {"label": "valid-before", "bbox": [0, 1, 2, 3]},
        {"label": "wrong-length", "bbox": [0, 1, 2]},
        {"label": "negative", "bbox": [-1, 1, 2, 3]},
        {"label": "reversed", "bbox": [3, 1, 2, 3]},
        {"label": "boolean", "bbox": [True, 1, 2, 3]},
        {"label": "nan", "bbox": [0, float("nan"), 2, 3]},
        {"label": "infinite", "bbox": [0, 1, float("inf"), 3]},
        {"label": "valid-after", "bbox": [4.5, 5.5, 6.5, 7.5]},
    ]
    projection, regions = _regions(_envelope(objects))

    assert [region.region_index for region in regions] == [0, 7]
    assert [region.bbox for region in regions] == [[0.0, 1.0, 2.0, 3.0], [4.5, 5.5, 6.5, 7.5]]
    assert [node.content["object_index"] for node in projection.segmentations] == list(range(8))


def test_non_vision_results_have_no_regions() -> None:
    assert (
        project_vision_regions(
            {"objects": []},
            project_id=_PROJECT,
            object_key=_KEY,
            content_sha256=_SHA256,
        )
        == ()
    )


def test_projection_only_does_not_trust_schema_coerced_boolean_boxes() -> None:
    projection = project_vision_result(
        _envelope(
            [
                {"label": "valid", "bbox": [0, 1, 2, 3]},
                {"label": "boolean", "bbox": [True, 1, 2, 3]},
            ]
        ),
        project_id=_PROJECT,
        object_key=_KEY,
        content_sha256=_SHA256,
    )

    assert projection is not None
    assert project_vision_regions(projection) == ()
