"""Pure vision projections from persisted, serialized workflow steps.

ADR-082 D-8 binds a perception to a declared step output and to a catalog
object identity.  This module only reads the runner's serialized record and
the descriptors returned after successful blob persistence; it never opens or
writes a knowledge or catalog store.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

from umrs.data_catalog.schema import CatalogRegion
from umrs.data_catalog.vision_ingest import (
    VisionResultProjection,
    project_vision_result,
)
from umrs.data_catalog.vision_regions import project_vision_regions

logger = logging.getLogger(__name__)

_IDENTITY_FIELDS = ("project_id", "object_key", "content_sha256")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def _serialized_steps(record: Any) -> tuple[Mapping[str, Any], ...]:
    results = getattr(record, "results", None)
    if not isinstance(results, Mapping):
        return ()
    steps = results.get("steps")
    if not isinstance(steps, Mapping):
        return ()
    return tuple(step for step in steps.values() if isinstance(step, Mapping))


def _step_perception(
    step: Mapping[str, Any],
) -> tuple[Any, tuple[str, ...]]:
    output_keys = step.get("output_keys")
    extra = step.get("extra")
    if not isinstance(output_keys, list) or not isinstance(extra, Mapping):
        return None, ()
    if not all(isinstance(key, str) and key for key in output_keys):
        return None, ()
    return extra.get("perception"), tuple(output_keys)


def _persisted_output_keys(artifacts: Any) -> set[str]:
    if not isinstance(artifacts, (list, tuple)):
        return set()
    return {
        artifact["name"]
        for artifact in artifacts
        if isinstance(artifact, Mapping)
        and artifact.get("ingest") is not False
        and isinstance(artifact.get("name"), str)
    }


def _owned_s3_object_key(source: Any, project_id: Any) -> str | None:
    """Accept an S3 URI or VisionStep's plain key in the project's namespace."""

    if not isinstance(source, str) or not isinstance(project_id, str):
        return None
    source = source.strip()
    if not project_id.strip():
        return None
    key = _s3_key(source)
    if key is None or not key.startswith(f"{project_id}/"):
        return None
    return key if _safe_object_key(key) else None


def _s3_key(source: str) -> str | None:
    """Return the key part of an S3 URI, or an already namespaced key."""

    if source.startswith("s3://"):
        bucket, separator, key = source[5:].partition("/")
        return key if bucket and separator else None
    if "://" in source or source.startswith(("/", "\\")):
        return None
    return source


def _safe_object_key(key: str) -> bool:
    parts = key.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def _image_identity(perception: Any, project_id: str) -> tuple[str, str] | None:
    if not isinstance(perception, Mapping):
        return None
    image = perception.get("image")
    if not isinstance(image, Mapping):
        return None
    object_key = _owned_s3_object_key(image.get("source"), project_id)
    digest = image.get("sha256")
    if object_key is None or not isinstance(digest, str):
        return None
    if _SHA256.fullmatch(digest) is None:
        return None
    return object_key, digest


def _perception_envelope(perception: Mapping[str, Any]) -> dict[str, Any]:
    """Let the existing helper reject conflicting optional identity claims."""

    envelope = {"perception": perception}
    for name in _IDENTITY_FIELDS:
        if name in perception:
            envelope[name] = perception[name]
    return envelope


def extract_workflow_vision_projections(
    *,
    record: Any,
    project_id: str,
    artifacts: list[dict[str, Any]],
) -> list[tuple[VisionResultProjection, tuple[CatalogRegion, ...]]]:
    """Return asset/segmentation nodes and regions for eligible step outputs.

    A step must declare an output key with a successfully persisted descriptor
    whose ingest selection is enabled.  Its serialized perception must name a
    project-owned S3 object and a SHA-256 digest.  Invalid steps are skipped.
    """

    persisted_keys = _persisted_output_keys(artifacts)
    projections: list[
        tuple[VisionResultProjection, tuple[CatalogRegion, ...]]
    ] = []
    for step in _serialized_steps(record):
        perception, output_keys = _step_perception(step)
        if perception is None or not any(key in persisted_keys for key in output_keys):
            continue
        identity = _image_identity(perception, project_id)
        if identity is None:
            continue
        object_key, content_sha256 = identity
        try:
            projection = project_vision_result(
                _perception_envelope(perception),
                project_id=project_id,
                object_key=object_key,
                content_sha256=content_sha256,
            )
            if projection is None:
                continue
            regions = project_vision_regions(projection, perception)
        except Exception:
            logger.warning("Malformed workflow vision perception; skipped", exc_info=True)
            continue
        projections.append((projection, regions))
    return projections


__all__ = ["extract_workflow_vision_projections"]
