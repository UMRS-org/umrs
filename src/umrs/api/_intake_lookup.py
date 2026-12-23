"""Upload lookup (wave I-4 of the alpha plan, 2026-12-20; ADR-115 D-6).

``POST /umrs/uploads/lookup`` answers, for a local inventory, which files the
caller's bucket already holds. It takes the body the clients send (r4
``FilesClient.lookup_uploads``, r4-web ``lookupUploads``)::

    {"bucket": ..., "root_label": "root", "batch_id": null,
     "items": [{"rel_path": "cam-a/clip.mp4", "size": ..., "sha256": ...}]}

Each item names the object ``intake/local/<root_label>/<rel_path>``, the key
both clients create the upload record at. The answer keeps the request order
under ``items``; every item echoes ``rel_path``, ``size`` and ``sha256`` and
carries ``key`` and one ``state``:

* ``present_verified``: the newest provenance row is ``verified`` with the
  same SHA-256 and size (the bytes a create would answer ``already_present``
  for);
* ``in_progress``: the caller's open upload record (``uploading`` or
  ``verifying``) of the same bytes at that key, with ``manifest_id``,
  ``received_parts`` and ``missing_parts`` so the client resumes it;
* ``present_changed``: provenance holds another version at that key (another
  size, or another server-computed SHA-256);
* ``absent``: none of these.

The order of the checks is that list's: verified bytes need no resume, and a
resume of the same bytes wins over an older, different version.

A record of other bytes at the key is not ``in_progress``: those parts cannot
be resumed with this file. A ``mismatch`` row is no object (the verify
deleted it). With no provenance database nothing reads as present (the safe
answer: the create then decides, as it does without a database).

Access: a verified user, and a bucket the caller owns or is shared, the rule
the create uses (``files.bucket_denied``, 403 for the whole request: one
request names one bucket, so no item of another bucket can be asked). Only the
caller's own records are read. ``batch_id`` narrows the records to that batch
(as the create's resume does); provenance is per object, so it applies to
every batch. At most 1000 items (more is 422). One provenance query and two
record listings per request, never one per item.
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, Field, field_validator

from umrs.data_catalog.intake_uploads import (
    STATUS_UPLOADING,
    STATUS_VERIFYING,
    IntakeUploadManifest,
)
from umrs.data_catalog.provenance import ObjectProvenance, lookup_many_best_effort
from umrs.knowledge.access_scope import CallerScope

from . import _intake_record as record
from . import files as files_api

MAX_ITEMS = 1000
LOCAL_PREFIX = "intake/local/"
OPEN_STATUSES = (STATUS_UPLOADING, STATUS_VERIFYING)
#: Records read per open status. More open records under the listed prefix
#: only lose an ``in_progress`` badge: the create still resumes the record.
OPEN_LIMIT = 5000

ABSENT = "absent"
IN_PROGRESS = "in_progress"
PRESENT_VERIFIED = "present_verified"
PRESENT_CHANGED = "present_changed"


def _relative(value: str, what: str) -> str:
    parts = value.replace("\\", "/").split("/")
    if value.startswith(("/", "\\")) or ".." in parts or "\x00" in value:
        raise ValueError(f"{what} must be relative, without '..'")
    return value


class LookupItem(BaseModel):
    """One local file: its path under the root, size and SHA-256."""

    rel_path: str = Field(..., min_length=1, max_length=1024)
    size: int = Field(..., ge=0)
    sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")

    @field_validator("rel_path")
    @classmethod
    def _relative_path(cls, value: str) -> str:
        return _relative(value, "rel_path")


class LookupRequest(BaseModel):
    """The lookup body the clients send (ADR-115 D-6)."""

    bucket: str = Field(..., min_length=3, max_length=63)
    root_label: str = Field(default="root", min_length=1, max_length=64)
    batch_id: str | None = Field(default=None, max_length=128)
    items: list[LookupItem] = Field(..., max_length=MAX_ITEMS)

    @field_validator("root_label")
    @classmethod
    def _one_segment(cls, value: str) -> str:
        if "/" in _relative(value, "root_label") or value == ".":
            raise ValueError("root_label must be one path segment")
        return value


def object_key(root_label: str, rel_path: str) -> str:
    """The key both clients create the upload record at."""
    return f"{LOCAL_PREFIX}{root_label}/{rel_path.lstrip('/')}"


# -- provenance -------------------------------------------------------------------


def row_state(row: ObjectProvenance, item: LookupItem) -> str | None:
    """``present_verified``, ``present_changed`` or None (no object known)."""
    if row.sha256_state == "mismatch" or (row.legacy and row.sha256 is None):
        return None
    if row.sha256_state == "verified" and (row.sha256, row.size) == (
        item.sha256,
        item.size,
    ):
        return PRESENT_VERIFIED
    if row.size != item.size or row.sha256 not in (None, item.sha256):
        return PRESENT_CHANGED
    return None


# -- the caller's open records -------------------------------------------------------


def open_records(
    store: Any, owner: str, bucket: str, keys: list[str], batch_id: str | None
) -> dict[str, list[IntakeUploadManifest]]:
    """The caller's open records at *keys*, newest first per status; one
    listing per open status under the keys' common prefix."""
    found: dict[str, list[IntakeUploadManifest]] = {}
    if not keys:
        return found
    wanted = set(keys)
    prefix = os.path.commonprefix(keys)
    for status in OPEN_STATUSES:
        listed = store.list(
            owner=owner,
            bucket=bucket,
            status=status,
            key_prefix=prefix,
            batch_id=batch_id,
            limit=OPEN_LIMIT,
        )
        for manifest in listed:
            if manifest.is_record and manifest.target_key in wanted:
                found.setdefault(manifest.target_key, []).append(manifest)
    return found


def resumable(
    records: list[IntakeUploadManifest], item: LookupItem
) -> IntakeUploadManifest | None:
    """The first record of the same bytes (size and declared SHA-256)."""
    for manifest in records:
        if (manifest.size_declared, manifest.sha256_declared) == (
            item.size,
            item.sha256,
        ):
            return manifest
    return None


def _in_progress(manifest: IntakeUploadManifest) -> dict[str, Any]:
    return {
        "state": IN_PROGRESS,
        "manifest_id": manifest.manifest_id,
        "status": manifest.status,
        "batch_id": manifest.batch_id,
        "part_size": manifest.part_size,
        "expected_parts": manifest.expected_parts,
        "received_parts": sorted(manifest.received_parts),
        "missing_parts": manifest.missing_parts(),
    }


def _changed(row: ObjectProvenance) -> dict[str, Any]:
    return {
        "state": PRESENT_CHANGED,
        "current_size": row.size,
        "current_sha256": row.sha256,
        "current_sha256_state": row.sha256_state,
        "etag": row.etag,
    }


def classify(
    item: LookupItem, row: ObjectProvenance | None, records: list[IntakeUploadManifest]
) -> dict[str, Any]:
    """The state fields of one item (see the module doc for the order)."""
    present = None if row is None else row_state(row, item)
    if present == PRESENT_VERIFIED:
        return {"state": PRESENT_VERIFIED, "etag": row.etag if row else None}
    manifest = resumable(records, item)
    if manifest is not None:
        return _in_progress(manifest)
    if present == PRESENT_CHANGED and row is not None:
        return _changed(row)
    return {"state": ABSENT}


# -- the route body -------------------------------------------------------------------


def lookup(
    body: LookupRequest, caller: CallerScope, *, store: Any, pool: Any
) -> dict[str, Any]:
    """Answer every item of *body* for *caller* (see the module doc)."""
    owner = record.require_user(caller)
    files_api._require_owned_bucket(body.bucket, owner)
    batch_id = body.batch_id or None
    keys = [object_key(body.root_label, item.rel_path) for item in body.items]
    rows = lookup_many_best_effort(pool, [(body.bucket, key, "") for key in keys])
    records = open_records(store, owner, body.bucket, keys, batch_id)
    items = [
        {
            "rel_path": item.rel_path,
            "key": key,
            "size": item.size,
            "sha256": item.sha256,
            **classify(item, rows.get((body.bucket, key)), records.get(key, [])),
        }
        for item, key in zip(body.items, keys, strict=True)
    ]
    return {
        "status": "ok",
        "bucket": body.bucket,
        "root_label": body.root_label,
        "batch_id": batch_id,
        "items": items,
    }


__all__ = [
    "MAX_ITEMS",
    "LookupItem",
    "LookupRequest",
    "classify",
    "lookup",
    "object_key",
    "open_records",
    "row_state",
]
