"""I3: Resumable/batch intake upload routes.

Chunked upload flow:

1. ``POST /umrs/uploads/manifests`` — create the upload record (wave I-1)
2. ``PUT /umrs/uploads/manifests/{id}/parts/{n}`` — one part, header
   ``X-Part-SHA256``, streamed through UMRS into a native S3 multipart upload
   in the record's bucket (wave I-2, ``_intake_parts``)
3. ``POST /umrs/uploads/manifests/{id}/complete`` — S3 multipart completion
   with the recorded part ETags, a pending provenance row and an
   ``OBJECT_VERIFY`` job; answers ``verifying`` (wave I-3,
   ``_intake_complete``). The verdict settles or releases the reservation and
   ingests (``_intake_verify``); the janitor expires idle uploads
   (``_intake_janitor``).

Wave I-1 (2026-12-20): ``POST /manifests`` also takes the upload-record body
the clients send (``_intake_record``): owned bucket, raw key, declared size
and SHA-256, part size, batch, transfer mode, origin; the declared size is
reserved in the disk ledger. ``GET /manifests`` lists the caller's records
and ``DELETE /manifests/{id}`` aborts one and releases its reservation.

Wave I-2 (2026-12-20): the presign-part route and the client-confirmed
``POST …/parts/{n}`` route are removed (ADR-115 D-5; ADR-128 D-2 keeps the
relay as the default mode, and direct-mode part capabilities are A5d work).
No intake answer carries an object-store URL. Parts arrive only through the
relay ``PUT``; ``DELETE`` also aborts the record's S3 multipart upload. The
legacy ``target_key``/``expected_parts`` form takes no relay parts.

Wave I-3 (2026-12-20): temp-file assembly is gone. The legacy form's
complete leg (HEAD each presigned part, stream them into one temp file, PUT
the whole object, charge at complete) is removed with it: its parts could
only arrive through the presign route removed in wave I-2, so a legacy
manifest's complete is now 409.

A5d (2026-12-25, ADR-128 D-2): ``POST …/parts/{n}/capability`` answers one
presigned ``UploadPart`` URL for a record created with ``mode: direct``
(``_intake_direct``); it is the only intake answer that carries a store URL.
Create, complete and abort of the S3 multipart upload stay the server's.

Wave I-4 (2026-12-20): ``POST /umrs/uploads/lookup`` answers, for up to
1000 local files, ``present_verified``, ``in_progress``, ``present_changed``
or ``absent`` in a bucket the caller may use (``_intake_lookup``).

Resume semantics: manifests persist; ``GET /manifests/{id}`` lists received
and missing parts, so a client sends only the missing ones; ``complete`` is
idempotent (it answers the record's state once it is completed). Per-part
provenance (S3 ETag, size, SHA-256) lives in the manifest's ``parts_detail``.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi import Path as FPath
from pydantic import Field, model_validator
from starlette.concurrency import run_in_threadpool

from umrs.data_catalog.intake_uploads import (
    STATUS_UPLOADING,
    STATUS_VERIFYING,
    IntakeUploadManifest,
    build_default_store,
    new_manifest,
)

from ..knowledge.access_scope import writable_project_for
from ..shared.storage.project_storage import ProjectStorageUnavailable
from ..shared.storage.s3_config import S3Config, get_s3_config
from . import _intake_complete as complete
from . import _intake_direct as direct
from . import _intake_lookup as lookup
from . import _intake_parts as parts
from . import _intake_record as record
from . import _intake_verify as verify
from ._scope_identity import request_caller_scope
from .files import bucket_store, get_project_id, validate_key
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/uploads", tags=["intake-uploads"])

_MAX_PARTS = 10000

_store: Any = None


def _get_store() -> Any:
    """Lazily resolve the manifest store (test-patchable)."""
    global _store
    if _store is None:
        _store = build_default_store()
    return _store


class CreateManifestRequest(record.RecordFields):
    """Manifest creation body: the upload record (``record.RecordFields``),
    or the legacy ``target_key`` + ``expected_parts`` form."""

    target_key: str | None = Field(
        default=None, min_length=1, description="Legacy: project-scoped target key"
    )
    expected_parts: int | None = Field(
        default=None, ge=1, le=_MAX_PARTS, description="Legacy: total part count"
    )
    filename: str | None = Field(default=None, description="Original filename hint")
    project_id: str | None = Field(
        default=None, description="Project override (MVP mode)"
    )

    @model_validator(mode="after")
    def _one_form(self) -> CreateManifestRequest:
        record.check_form(self)
        return self


def _require_manifest(
    manifest_id: str, request: Request, *, write: bool = True
) -> IntakeUploadManifest:
    """The manifest, when the caller may use it (``record.may_access``).

    The manifest-id routes took no identity: anyone holding an id could read
    it, presign PUTs into its project's storage (that route is gone since
    wave I-2), record parts and complete it (H-1, 2026-10-17). Another
    project's manifest, or another user's upload record, reads as not found.
    """
    manifest = _get_store().get(manifest_id)
    caller = request_caller_scope(request)
    if manifest is None or not record.may_access(manifest, caller, write=write):
        raise_typed(
            PlatformError.intake("not_found", f"Manifest '{manifest_id}' not found"),
        )
    return manifest


@router.post("/manifests", response_model=dict[str, Any])
def create_manifest(
    body: CreateManifestRequest,
    request: Request,
    project_id: str = Depends(get_project_id),
) -> dict[str, Any]:
    """Create a chunked-upload manifest (I3) in a project the caller may write.

    ``body.project_id`` won over the caller's project, even in strict mode
    (H-1, 2026-10-17).
    """
    caller = request_caller_scope(request)
    scoped_project = writable_project_for(body.project_id or "", caller)
    if scoped_project is None:
        raise_typed(
            PlatformError.intake(
                "forbidden", f"no write access to project {body.project_id!r}"
            ),
        )
    scoped_project = scoped_project or project_id
    config = get_s3_config()
    if body.target_key is None:
        return record.create_record(
            body,
            request,
            caller=caller,
            project_id=scoped_project,
            store=_get_store(),
            default_store=config,
        )
    try:
        config = bucket_store(None, scoped_project, config)
    except ProjectStorageUnavailable as exc:
        raise_typed(
            PlatformError.projects("unavailable", "Project storage unavailable"),
            cause=exc,
        )
    return _create_legacy(body, scoped_project, config)


def _create_legacy(
    body: CreateManifestRequest, scoped_project: str, config: S3Config
) -> dict[str, Any]:
    """The pre-I-1 form: a project-namespaced key in the project's store."""
    target_key = validate_key(str(body.target_key), scoped_project)
    manifest = new_manifest(
        project_id=scoped_project,
        target_key=target_key,
        expected_parts=int(body.expected_parts or 1),
        owner=scoped_project,
    )
    manifest.target_bucket = config.bucket
    _get_store().create(manifest)
    logger.info(
        "Upload manifest created: id=%s project=%s parts=%d target=%s",
        manifest.manifest_id,
        scoped_project,
        body.expected_parts,
        target_key,
    )
    return {"status": "ok", "manifest": manifest.to_dict()}


@router.get("/manifests", response_model=dict[str, Any])
def list_manifests(
    request: Request,
    bucket: str | None = Query(None, max_length=63),
    prefix: str | None = Query(None, max_length=1024),
    status: str | None = Query(None, max_length=32),
    batch_id: str | None = Query(None, max_length=128),
    owner: str | None = Query(None, max_length=128, description="Admins only"),
    limit: int = Query(100, ge=1, le=500),
) -> dict[str, Any]:
    """The caller's upload records, newest first (resume aid, wave I-1)."""
    manifests = _get_store().list(
        owner=record.list_owner(request_caller_scope(request), owner),
        bucket=bucket,
        key_prefix=prefix,
        status=status,
        batch_id=batch_id,
        limit=limit,
    )
    return {"status": "ok", "manifests": [m.to_dict() for m in manifests]}


@router.get("/manifests/{manifest_id}", response_model=dict[str, Any])
def get_manifest(request: Request, manifest_id: str = FPath(...)) -> dict[str, Any]:
    """Manifest status: state, part size, received and missing parts. A
    ``verifying`` record takes up its verdict first (wave I-3), so a client
    polling after complete sees ``verified`` or ``mismatch`` without waiting
    for the janitor."""
    manifest = _require_manifest(manifest_id, request, write=False)
    if manifest.status == STATUS_VERIFYING:
        pool = getattr(request.app.state, "umrs_db_pool", None)
        manifest = verify.reconcile_quietly(
            _get_store(), pool, manifest, get_s3_config()
        )
    return {"status": "ok", "manifest": manifest.to_dict()}


@router.delete("/manifests/{manifest_id}", response_model=dict[str, Any])
def abort_manifest(request: Request, manifest_id: str = FPath(...)) -> dict[str, Any]:
    """Abort an open upload: its S3 multipart upload is aborted (wave I-2)
    and its disk-ledger reservation released."""
    manifest = _require_manifest(manifest_id, request)
    pool = getattr(request.app.state, "umrs_db_pool", None)
    config = get_s3_config()
    s3_upload_id = manifest.s3_upload_id
    parts.abort_multipart(manifest, config)
    result = record.abort(_get_store(), pool, manifest)
    parts.abort_late_multipart(_get_store(), manifest_id, s3_upload_id, config)
    return result


@router.put("/manifests/{manifest_id}/parts/{part_no}", response_model=dict[str, Any])
async def put_part(
    request: Request,
    manifest_id: str = FPath(...),
    part_no: int = FPath(...),
    x_part_sha256: str | None = Header(None),
) -> dict[str, Any]:
    """One relay part of an upload record (wave I-2; ``_intake_parts``)."""
    manifest = await run_in_threadpool(_require_manifest, manifest_id, request)
    store = await run_in_threadpool(_get_store)
    return await parts.receive_part(
        request, manifest, part_no, x_part_sha256, store=store, default=get_s3_config()
    )


@router.post(
    "/manifests/{manifest_id}/parts/{part_no}/capability",
    response_model=dict[str, Any],
)
def part_capability(
    request: Request,
    response: Response,
    manifest_id: str = FPath(...),
    part_no: int = FPath(...),
    body: direct.PartCapabilityRequest | None = None,
) -> dict[str, Any]:
    """One presigned ``UploadPart`` URL for a part of the caller's own
    ``mode: direct`` record (A5d; ``_intake_direct``). The URL is a bearer
    capability: never logged, never stored, not to be cached."""
    manifest = _require_manifest(manifest_id, request)
    response.headers["Cache-Control"] = "private, no-store"
    return direct.issue_part_capability(
        manifest,
        part_no,
        body.ttl_sec if body else None,
        store=_get_store(),
        default=get_s3_config(),
    )


@router.post("/manifests/{manifest_id}/complete", response_model=dict[str, Any])
def complete_manifest(
    request: Request, manifest_id: str = FPath(...)
) -> dict[str, Any]:
    """Complete an upload record: S3 multipart completion, a pending
    provenance row, ``OBJECT_VERIFY`` queued; answers ``verifying`` at once
    (wave I-3, ``_intake_complete``). Idempotent; missing parts are 409."""
    manifest = _require_manifest(manifest_id, request)
    if manifest.status == STATUS_UPLOADING:
        parts.require_client_lane(manifest)
    return complete.complete_record(
        manifest,
        store=_get_store(),
        pool=getattr(request.app.state, "umrs_db_pool", None),
        default=get_s3_config(),
    )


@router.post("/lookup", response_model=dict[str, Any])
def lookup_uploads(body: lookup.LookupRequest, request: Request) -> dict[str, Any]:
    """Which local files the caller's bucket already holds (wave I-4,
    ``_intake_lookup``): one state per item, in the request order; a bucket
    the caller may not use is 403, more than 1000 items 422."""
    return lookup.lookup(
        body,
        request_caller_scope(request),
        store=_get_store(),
        pool=getattr(request.app.state, "umrs_db_pool", None),
    )
