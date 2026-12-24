"""Deterministic planning for chunked workflow selections (ADR-115 S8).

The input is a manifest already frozen by :mod:`workflow_selection`.  This
module only partitions its item list: it does not read objects, resolve
selections, or create runs.  Child manifests retain the source metadata and
use the selection module's canonical digest for their own item list.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from umrs.server.workflow_selection import MANIFEST_VERSION, manifest_digest


class ChunkPlanningError(ValueError):
    """The manifest or a planning limit cannot produce valid chunks."""


def _positive_limit(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ChunkPlanningError(f"{name} must be a positive integer")
    return value


def _manifest_item(item: Any, index: int) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise ChunkPlanningError(f"manifest item {index} must be an object")
    size = item.get("bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ChunkPlanningError(
            f"manifest item {index} bytes must be a non-negative integer"
        )
    return dict(item)


def _manifest_items(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(manifest, Mapping):
        raise ChunkPlanningError("manifest must be an object")
    if (
        type(manifest.get("version")) is not int
        or manifest["version"] != MANIFEST_VERSION
    ):
        raise ChunkPlanningError(f"manifest version must be {MANIFEST_VERSION}")
    raw_items = manifest.get("items")
    if not isinstance(raw_items, list):
        raise ChunkPlanningError("manifest items must be a list")

    items = []
    for index, item in enumerate(raw_items):
        items.append(_manifest_item(item, index))
    return items


def _child_manifest(
    source: Mapping[str, Any], items: list[dict[str, Any]]
) -> dict[str, Any]:
    child = dict(source)
    child["items"] = items
    child["digest"] = manifest_digest(items)
    return child


def _chunk_is_full(
    current: list[dict[str, Any]],
    current_bytes: int,
    item: dict[str, Any],
    max_items: int | None,
    max_bytes: int | None,
) -> bool:
    if not current:
        return False
    item_count_full = max_items is not None and len(current) >= max_items
    byte_count_full = (
        max_bytes is not None and current_bytes + item["bytes"] > max_bytes
    )
    return item_count_full or byte_count_full


def plan_chunks(
    manifest: Mapping[str, Any],
    *,
    max_items: int | None = None,
    max_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Return ordered child manifests bounded by the supplied limits.

    A new chunk starts before an item would exceed either limit.  An empty
    manifest produces no children.  ``None`` leaves that dimension unbounded;
    at least one limit should normally be supplied by the run integration.
    Every item, including a zero-byte item, is retained exactly once.
    """
    max_items = _positive_limit(max_items, "max_items")
    max_bytes = _positive_limit(max_bytes, "max_bytes")
    items = _manifest_items(manifest)

    for index, item in enumerate(items):
        if max_bytes is not None and item["bytes"] > max_bytes:
            raise ChunkPlanningError(
                f"manifest item {index} exceeds max_bytes: "
                f"{item['bytes']} > {max_bytes}"
            )

    chunks = []
    current: list[dict[str, Any]] = []
    current_bytes = 0
    for item in items:
        if _chunk_is_full(current, current_bytes, item, max_items, max_bytes):
            chunks.append(_child_manifest(manifest, current))
            current = []
            current_bytes = 0
        current.append(item)
        current_bytes += item["bytes"]

    if current:
        chunks.append(_child_manifest(manifest, current))
    return chunks


__all__ = ["ChunkPlanningError", "plan_chunks"]
