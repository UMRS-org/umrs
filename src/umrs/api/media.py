"""Browser-playable derivative discovery (alpha M-3, ADR-115 D-8).

The route answers from server-recorded provenance and the store's own
object metadata only.  A derivative is eligible when its lineage names the
verified source's SHA-256, its own bytes are verified, the store still holds
those bytes, and the caller may read its bucket.  No object bytes or store
credentials are exposed here.

Every answer about a readable source that exists also carries ``original``:
the identity the review player and the review record need
(``_media_identity``).  ``playable`` keeps its meaning: a verified playable
copy exists.  A player may still play ``original`` from a ``not_playable``
answer when the browser supports its type.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Query, Request

from umrs.api import files as files_api
from umrs.api._media_identity import (
    LiveObject,
    attested,
    identity,
    live_object,
    manifest_digest,
)
from umrs.api._scope_identity import request_caller_scope
from umrs.api.typed_errors import PlatformError, raise_typed
from umrs.data_catalog.provenance import (
    ObjectProvenance,
    legacy_record,
    lookup_derivatives_best_effort,
    lookup_many_best_effort,
)

router = APIRouter(prefix="/umrs/media", tags=["media"])


_REASONS = {
    "source_unavailable": "The source object cannot be read from the store.",
    "source_unverified": "The source object has no verified SHA-256.",
    "copy_unverified": "The playable copy is not SHA-256 verified as stored.",
    "copy_bucket_denied": "The playable copy is in a bucket you cannot read.",
    "no_playable_copy": "No verified playable copy is available.",
}


def _not_playable(
    reason_code: str, original: dict[str, Any] | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "playable": False,
        "status": "not_playable",
        "reason": _REASONS[reason_code],
        "reason_code": reason_code,
    }
    if original is not None:
        body["original"] = original
    return body


def _readable(bucket: str, user_id: str | None) -> bool:
    """The file API's owned/shared bucket read rule, without its 403."""
    from umrs.server.step_staging import bucket_owned_by

    return bool(user_id) and bucket_owned_by(bucket, user_id)


def _require_source_access(bucket: str, user_id: str | None) -> None:
    """Hide a source in an unreadable bucket, including its object key."""
    if not _readable(bucket, user_id):
        raise_typed(PlatformError.files("not_found", "File not found"))


@dataclass(frozen=True)
class _Caller:
    """Who asks, and how their buckets' stores are reached."""

    user_id: str | None
    project_id: str | None

    def live(self, bucket: str, key: str) -> LiveObject | None:
        store = files_api.bucket_store(bucket, self.project_id, files_api.get_s3_config())
        return live_object(store.get_client(), bucket, key)


def _source_row(pool: Any, bucket: str, key: str, etag: str) -> ObjectProvenance:
    """The row written for the stored version; a row of another ETag never
    describes it (the object then reads as legacy, unverified)."""
    found = lookup_many_best_effort(pool, [(bucket, key, etag)])
    return found.get((bucket, key)) or legacy_record(bucket, key, etag)


def _judge_copy(
    row: ObjectProvenance, caller: _Caller
) -> tuple[str | None, LiveObject | None]:
    """``(None, live)`` for an eligible copy, else the reason to report."""
    if not _readable(row.bucket, caller.user_id):
        return "copy_bucket_denied", None
    if row.sha256_state != "verified" or not row.sha256:
        return "copy_unverified", None
    live = caller.live(row.bucket, row.key)
    if live is None or not attested(row, live):
        return "copy_unverified", None  # replaced or gone since verification
    return None, live


def _select_derivative(
    rows: list[ObjectProvenance], source_sha256: str, caller: _Caller
) -> tuple[ObjectProvenance | None, LiveObject | None, str]:
    """Return the first eligible copy, or the negative reason to report."""
    refusals: set[str] = set()
    seen_objects: set[tuple[str, str]] = set()
    for row in rows:
        object_id = (row.bucket, row.key)
        if object_id in seen_objects:
            continue  # only the newest row describes the object at this key
        seen_objects.add(object_id)
        if row.derivative_of != source_sha256:
            continue
        refusal, live = _judge_copy(row, caller)
        if refusal is None:
            return row, live, ""
        refusals.add(refusal)
    for reason_code in ("copy_unverified", "copy_bucket_denied"):
        if reason_code in refusals:
            return None, None, reason_code
    return None, None, "no_playable_copy"


@router.get("/playable", response_model=dict[str, Any])
def playable(
    request: Request,
    bucket: str = Query(..., min_length=1),
    key: str = Query(..., min_length=1),
) -> dict[str, Any]:
    """Whether a verified playable copy of ``bucket/key`` is readable, with
    the server-attested identity of the original and of the copy."""
    scope = request_caller_scope(request)
    caller = _Caller(scope.user_id, scope.project_id)
    _require_source_access(bucket, caller.user_id)
    source_key = files_api._raw_key(key)
    pool = getattr(request.app.state, "umrs_db_pool", None)
    live = caller.live(bucket, source_key)
    if live is None:
        return _not_playable("source_unavailable")
    source = _source_row(pool, bucket, source_key, live.etag)
    original = identity(source, live)
    if not attested(source, live) or not source.sha256:
        return _not_playable("source_unverified", original)
    rows = lookup_derivatives_best_effort(pool, source.sha256)
    copy, copy_live, reason_code = _select_derivative(rows, source.sha256, caller)
    if copy is None or copy_live is None:
        return _not_playable(reason_code, original)
    return {
        "playable": True,
        "status": "playable",
        "original": original,
        "derivative": identity(copy, copy_live, manifest_digest(pool, copy)),
    }


__all__ = ["playable", "router"]
