"""Browser-playable derivative discovery (alpha M-3, ADR-115 D-8).

The route answers from server-recorded provenance only.  A derivative is
eligible when its lineage names the verified source's SHA-256, its own bytes
are verified, and the caller may read its bucket.  No object bytes or store
credentials are exposed here.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from umrs.api import files as files_api
from umrs.api._scope_identity import request_caller_scope
from umrs.api.typed_errors import PlatformError, raise_typed
from umrs.data_catalog.provenance import (
    ObjectProvenance,
    content_type_for,
    lookup_derivatives_best_effort,
    lookup_many_best_effort,
)

router = APIRouter(prefix="/umrs/media", tags=["media"])


def _not_playable(reason_code: str, reason: str) -> dict[str, Any]:
    return {
        "playable": False,
        "status": "not_playable",
        "reason": reason,
        "reason_code": reason_code,
    }


def _readable(bucket: str, user_id: str | None) -> bool:
    """The file API's owned/shared bucket read rule, without its 403."""
    from umrs.server.step_staging import bucket_owned_by

    return bool(user_id) and bucket_owned_by(bucket, user_id)


def _require_source_access(bucket: str, user_id: str | None) -> None:
    """Hide a source in an unreadable bucket, including its object key."""
    if not _readable(bucket, user_id):
        raise_typed(PlatformError.files("not_found", "File not found"))


def _source(pool: Any, bucket: str, key: str) -> ObjectProvenance | None:
    return lookup_many_best_effort(pool, [(bucket, key, "")]).get((bucket, key))


def _select_derivative(
    rows: list[ObjectProvenance], source_sha256: str, user_id: str | None
) -> tuple[ObjectProvenance | None, str | None]:
    """Return the first eligible copy, or the negative reason to report."""
    saw_unverified = False
    saw_unreadable = False
    seen_objects: set[tuple[str, str]] = set()
    for row in rows:
        object_id = (row.bucket, row.key)
        if object_id in seen_objects:
            continue  # only the newest row describes the object at this key
        seen_objects.add(object_id)
        if row.derivative_of != source_sha256:
            continue
        if not _readable(row.bucket, user_id):
            saw_unreadable = True
            continue
        if row.sha256_state != "verified" or not row.sha256:
            saw_unverified = True
            continue
        return row, None
    if saw_unverified:
        return None, "copy_unverified"
    if saw_unreadable:
        return None, "copy_bucket_denied"
    return None, "no_playable_copy"


def _playable(row: ObjectProvenance) -> dict[str, Any]:
    return {
        "playable": True,
        "status": "playable",
        "derivative": {
            "bucket": row.bucket,
            "key": row.key,
            "content_type": row.content_type or content_type_for(row.key),
            "sha256": row.sha256,
        },
    }


@router.get("/playable", response_model=dict[str, Any])
def playable(
    request: Request,
    bucket: str = Query(..., min_length=1),
    key: str = Query(..., min_length=1),
) -> dict[str, Any]:
    """Whether a verified playable copy of ``bucket/key`` is readable."""
    caller = request_caller_scope(request)
    user_id = caller.user_id
    _require_source_access(bucket, user_id)
    source_key = files_api._raw_key(key)
    pool = getattr(request.app.state, "umrs_db_pool", None)
    source = _source(pool, bucket, source_key)
    if source is None or source.sha256_state != "verified" or not source.sha256:
        return _not_playable(
            "source_unverified", "The source object has no verified SHA-256."
        )
    rows = lookup_derivatives_best_effort(pool, source.sha256)
    derivative, reason_code = _select_derivative(rows, source.sha256, user_id)
    if derivative is not None:
        return _playable(derivative)
    reasons = {
        "copy_unverified": "The playable copy has not completed SHA-256 verification.",
        "copy_bucket_denied": "The playable copy is in a bucket you cannot read.",
        "no_playable_copy": "No verified playable copy is available.",
    }
    return _not_playable(
        reason_code or "no_playable_copy", reasons[reason_code or "no_playable_copy"]
    )


__all__ = ["playable", "router"]
