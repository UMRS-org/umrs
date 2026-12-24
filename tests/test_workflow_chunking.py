"""Pure planning tests for ADR-115 S8 chunked workflow selections."""

from __future__ import annotations

import pytest
from umrs.server.workflow_chunks import ChunkPlanningError, plan_chunks
from umrs.server.workflow_selection import MANIFEST_VERSION, manifest_digest


def _item(index: int, size: int = 1) -> dict[str, object]:
    return {
        "bucket": "media",
        "key": f"camera/{index:03d}.mp4",
        "etag": f"etag-{index}",
        "sha256": f"{index:064x}",
        "bytes": size,
    }


def _manifest(items: list[dict[str, object]]) -> dict[str, object]:
    return {
        "version": MANIFEST_VERSION,
        "param": "videos",
        "form": "refs",
        "digest": manifest_digest(items),
        "items": items,
    }


def _keys(children: list[dict[str, object]]) -> list[list[object]]:
    return [[item["key"] for item in child["items"]] for child in children]


def _item_keys(items: list[dict[str, object]]) -> list[object]:
    return [item["key"] for item in items]


def _assert_complete_partition(children, source) -> None:
    flattened = [item for child in children for item in child["items"]]
    assert flattened == source["items"]
    assert len({item["key"] for item in flattened}) == 450
    assert _keys(children) == [
        _item_keys(source["items"][:200]),
        _item_keys(source["items"][200:400]),
        _item_keys(source["items"][400:]),
    ]


def _assert_child_manifest(child, source) -> None:
    assert child["version"] == MANIFEST_VERSION
    assert child["param"] == source["param"]
    assert child["form"] == source["form"]
    assert child["digest"] == manifest_digest(child["items"])
    assert child["digest"] != source["digest"]
    assert set(child) == set(source)


def test_450_items_split_in_order_without_loss_or_duplication():
    source = _manifest([_item(index) for index in range(450)])

    children = plan_chunks(source, max_items=200, max_bytes=1_000_000)

    assert [len(child["items"]) for child in children] == [200, 200, 50]
    _assert_complete_partition(children, source)


def test_byte_limit_starts_a_new_chunk_before_an_item_would_exceed_it():
    source = _manifest([_item(0, 4), _item(1, 7), _item(2, 3), _item(3, 10)])

    children = plan_chunks(source, max_items=100, max_bytes=10)

    assert [[item["bytes"] for item in child["items"]] for child in children] == [
        [4],
        [7, 3],
        [10],
    ]
    assert all(sum(item["bytes"] for item in child["items"]) <= 10 for child in children)


def test_exact_item_and_byte_boundaries_do_not_create_empty_chunks():
    source = _manifest([_item(0, 5), _item(1, 5), _item(2, 0), _item(3, 5)])

    children = plan_chunks(source, max_items=2, max_bytes=10)

    assert [[item["bytes"] for item in child["items"]] for child in children] == [
        [5, 5],
        [0, 5],
    ]
    assert all(child["items"] for child in children)


def test_empty_input_has_no_children():
    assert plan_chunks(_manifest([]), max_items=200, max_bytes=100) == []


def test_repeated_planning_is_deterministic_and_does_not_mutate_source():
    source = _manifest([_item(index, index + 1) for index in range(8)])
    original = dict(source)
    original_items = list(source["items"])

    first = plan_chunks(source, max_items=3, max_bytes=8)
    second = plan_chunks(source, max_items=3, max_bytes=8)

    assert first == second
    assert first is not second
    assert source["items"] == original_items
    assert source["digest"] == original["digest"]


def test_children_use_the_selection_digest_and_retain_manifest_metadata():
    source = _manifest([_item(index, 2) for index in range(5)])

    children = plan_chunks(source, max_items=2, max_bytes=4)

    assert len(children) == 3
    for child in children:
        _assert_child_manifest(child, source)


@pytest.mark.parametrize("limit_name", ["max_items", "max_bytes"])
@pytest.mark.parametrize("value", [0, -1])
def test_non_positive_limits_are_rejected(limit_name, value):
    with pytest.raises(ChunkPlanningError, match=limit_name):
        plan_chunks(_manifest([]), **{limit_name: value})


def test_an_item_larger_than_the_byte_cap_is_rejected():
    source = _manifest([_item(0, 4), _item(1, 11), _item(2, 1)])

    with pytest.raises(ChunkPlanningError, match="item 1 exceeds max_bytes"):
        plan_chunks(source, max_items=200, max_bytes=10)


@pytest.mark.parametrize(
    "item",
    [
        None,
        [],
        {},
        {"bytes": -1},
        {"bytes": True},
        {"bytes": 1.5},
        {"bytes": "1"},
    ],
)
def test_malformed_manifest_items_are_rejected(item):
    with pytest.raises(ChunkPlanningError, match="item 0"):
        plan_chunks(_manifest([item]), max_items=2, max_bytes=10)


def test_malformed_manifest_container_is_rejected():
    with pytest.raises(ChunkPlanningError, match="version"):
        plan_chunks({"version": 2, "items": []}, max_items=1)
    with pytest.raises(ChunkPlanningError, match="items"):
        plan_chunks({"version": MANIFEST_VERSION, "items": None}, max_items=1)
