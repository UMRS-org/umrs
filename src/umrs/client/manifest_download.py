"""Download object-store outputs named by a native result manifest.

The manifest contains references, not file contents.  Only its explicit
object-store entries are downloadable; run records and declared-only outputs
are not objects to fetch.  Every destination is checked before the first
relay request so a bad entry cannot leave a partially downloaded set.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from umrs.client.errors import UMRSError
from umrs.client.files_http import download_object, local_target
from umrs.client.transport import GatewayTransport


def download_manifest_outputs(
    transport: GatewayTransport, manifest: Mapping[str, Any], dest: str | Path
) -> list[Path]:
    """Download each object-store output in *manifest* below *dest*.

    The returned paths are in manifest order.  No destination is written until
    all entries and their local paths have passed validation.
    """
    if not os.fspath(dest).strip():
        raise UMRSError(
            "The path of the output folder is empty", code="output_unwritable"
        )
    if not isinstance(manifest, Mapping):
        raise UMRSError("The result manifest is not an object", code="unexpected_reply")
    root = Path(dest).expanduser()
    planned: list[tuple[str, str, Path, str | None]] = []
    reserved: dict[str, tuple[str, Path]] = {}
    for entry in _object_entries(manifest):
        bucket, key = _object_location(entry)
        target = local_target(root, key, "")
        _reserve_destination(root, target, key, reserved)
        planned.append((bucket, key, target, _declared_sha256(entry)))
    if not planned:
        raise UMRSError(
            "The result manifest has no downloadable object-store outputs; "
            "nothing was downloaded",
            code="no_downloadable_outputs",
        )
    _make_root(root)
    for bucket, key, target, expected_sha256 in planned:
        download_object(
            transport, bucket, key, target, expected_sha256=expected_sha256
        )
    return [target for _bucket, _key, target, _sha256 in planned]


def _object_entries(manifest: Mapping[str, Any]):
    """Yield only entries explicitly backed by the object store."""
    if not isinstance(manifest, Mapping):
        raise UMRSError("The result manifest is not an object", code="unexpected_reply")
    outputs = manifest.get("outputs") or []
    if not isinstance(outputs, list):
        raise UMRSError(
            "The result manifest outputs are not a list", code="unexpected_reply"
        )
    for entry in outputs:
        if not isinstance(entry, Mapping):
            raise UMRSError(
                "A result manifest output is not an object", code="unexpected_reply"
            )
        if entry.get("storage") == "object_store":
            yield entry


def _object_location(entry: Mapping[str, Any]) -> tuple[str, str]:
    """Require the real bucket and key of an object-store entry."""
    bucket, key = entry.get("bucket"), entry.get("key")
    if (
        not isinstance(bucket, str)
        or not bucket.strip()
        or not isinstance(key, str)
        or not key
    ):
        raise UMRSError(
            "An object-store manifest output has no bucket/key location; "
            "nothing was downloaded",
            code="manifest_output_location_missing",
        )
    return bucket, key


def _declared_sha256(entry: Mapping[str, Any]) -> str | None:
    """The declared digest, when this output carries a SHA-256 checksum."""
    checksum = entry.get("checksum")
    if not isinstance(checksum, Mapping):
        return None
    algorithm = checksum.get("algorithm")
    value = checksum.get("value")
    if algorithm != "sha256" or not isinstance(value, str) or not value:
        return None
    return value.lower()


def _reserve_destination(
    root: Path, target: Path, key: str, reserved: dict[str, tuple[str, Path]]
) -> None:
    """Refuse existing, unsafe, or duplicate destinations before downloading."""
    if _exists(root) and not root.is_dir():
        raise UMRSError(
            f"Download destination {root} is not a directory", code="unsafe_path"
        )
    if _exists(target):
        raise UMRSError(
            f"Download destination {target} already exists; nothing was overwritten",
            code="unsafe_path",
        )
    _check_parent_directories(root, target)
    resolved = target.resolve()
    identity = os.path.normcase(str(resolved))
    for earlier_key, earlier_target in reserved.values():
        if _paths_collide(resolved, earlier_target):
            raise UMRSError(
                f"Manifest outputs {earlier_key!r} and {key!r} collide at {target}; "
                "nothing was downloaded",
                code="unsafe_path",
            )
    reserved[identity] = (key, resolved)


def _paths_collide(first: Path, second: Path) -> bool:
    first = Path(os.path.normcase(str(first)))
    second = Path(os.path.normcase(str(second)))
    return first == second or first in second.parents or second in first.parents


def _check_parent_directories(root: Path, target: Path) -> None:
    """Do not let an existing file stand in for a destination directory."""
    parent = target.parent
    while True:
        if _exists(parent):
            if not parent.is_dir():
                raise UMRSError(
                    f"Download destination parent {parent} is not a directory",
                    code="unsafe_path",
                )
            return
        if parent == root or parent == parent.parent:
            return
        parent = parent.parent


def _make_root(root: Path) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise UMRSError(
            f"Could not create download destination {root}: {exc}", code="unsafe_path"
        ) from exc


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()
