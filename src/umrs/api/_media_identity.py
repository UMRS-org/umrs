"""Media identity for the review player (ADR-115 D-8/D-10, alpha M-3).

An identity is ``(bucket, key, etag, size, sha256, manifest digest)``. Each
part has one source and none of them is the caller:

* ``etag`` and ``size`` are read from the store when the request is served;
* ``sha256`` is the provenance row's, and only of the row written for that
  very ETag;
* the manifest digest is the server's hash of the manifest object the same
  run step stored beside the copy.

``server_attested`` is true only when the row is ``verified`` **and** still
describes the stored object (same ETag, same size). A ``pending`` multipart
copy, an object replaced after its verification and an object without a row
all read ``server_attested: false`` with ``sha256: null``, so a hash is
never shown beside bytes the server did not verify.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from umrs.data_catalog.provenance import (
    ObjectProvenance,
    content_type_for,
    lookup_many_best_effort,
)

from ._ranged_download import object_meta

logger = logging.getLogger(__name__)

VERIFIED = "verified"


@dataclass(frozen=True)
class LiveObject:
    """What the store holds at a key right now (ETag without quotes)."""

    etag: str
    size: int


def live_object(s3_client: Any, bucket: str, key: str) -> LiveObject | None:
    """``head_object`` as the download route reads it; None when the object
    is missing, the store unreachable or the answer has no strong ETag."""
    try:
        head = s3_client.head_object(Bucket=bucket, Key=key)
    except Exception:  # unreadable means "not attested", never a 500
        logger.info("media: head %s/%s failed", bucket, key, exc_info=True)
        return None
    if not isinstance(head, dict):
        return None
    meta = object_meta(head, key)
    etag = meta.etag.strip('"')
    if not etag or meta.etag.startswith("W/") or meta.size is None:
        return None
    return LiveObject(etag=etag, size=meta.size)


def attested(row: ObjectProvenance, live: LiveObject | None) -> bool:
    """Whether the server verified exactly the bytes the store holds now."""
    return (
        live is not None
        and row.sha256_state == VERIFIED
        and bool(row.sha256)
        and row.etag == live.etag
        and row.size == live.size
    )


def identity(
    row: ObjectProvenance, live: LiveObject, manifest_sha256: str | None = None
) -> dict[str, Any]:
    """The wire identity of one object; *row* is its row at ``live.etag``."""
    ok = attested(row, live)
    return {
        "bucket": row.bucket,
        "key": row.key,
        "content_type": row.content_type or content_type_for(row.key),
        "etag": live.etag,
        "size": live.size,
        "sha256": row.sha256 if ok else None,
        "verification": {
            "server_attested": ok,
            "manifest_sha256": manifest_sha256 if ok else None,
        },
    }


def _same_step_wrote(manifest: ObjectProvenance, copy: ObjectProvenance) -> bool:
    return (
        manifest.source_kind == "step_output"
        and manifest.sha256_state == VERIFIED
        and bool(manifest.sha256)
        and manifest.execution_id == copy.execution_id
        and manifest.step == copy.step
    )


def manifest_digest(pool: Any, copy: ObjectProvenance) -> str | None:
    """The server's sha256 of the manifest that made *copy* a derivative.

    Step collection names the manifest on the copy's row
    (``source_ref.derivative_manifest``) and hashes both objects itself. The
    digest is given only while the manifest key's newest row is the verified
    output of the same run step; after a later write to that key it is None.
    """
    key = copy.source_ref.get("derivative_manifest")
    if not isinstance(key, str) or not key or not copy.execution_id:
        return None
    found = lookup_many_best_effort(pool, [(copy.bucket, key, "")])
    manifest = found.get((copy.bucket, key))
    if manifest is None or not _same_step_wrote(manifest, copy):
        return None
    return manifest.sha256


__all__ = ["LiveObject", "attested", "identity", "live_object", "manifest_digest"]
