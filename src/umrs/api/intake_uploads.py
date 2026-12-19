"""I3: Resumable/batch intake upload routes.

Chunked upload flow (intake-side counterpart of the presigned single-upload):

1. ``POST /umrs/uploads/manifests`` — create a manifest (target key + part count)
2. ``POST /umrs/uploads/manifests/{id}/parts/{n}/presign`` — presigned PUT for part N
3. ``POST /umrs/uploads/manifests/{id}/parts/{n}`` — record a confirmed part
4. ``POST /umrs/uploads/manifests/{id}/complete`` — verify all parts via HEAD,
   assemble server-side into the final object, write catalog ingestion, and
   mark the manifest assembled.

Wave I-1 (2026-12-20): ``POST /manifests`` also takes the upload-record body
the clients send (``_intake_record``): owned bucket, raw key, declared size
and SHA-256, part size, batch, transfer mode, origin; the declared size is
reserved in the disk ledger. ``GET /manifests`` lists the caller's records
and ``DELETE /manifests/{id}`` aborts one and releases its reservation.
The ``target_key``/``expected_parts`` form stays until waves I-2/I-3 replace
the presign and complete legs that still use it.

Resume semantics: manifests persist; re-PREAGING an uploaded part re-PUTs
only that part; ``complete`` is idempotent (returns the stored result when
the manifest is already assembled). Per-part provenance lives in the
manifest's ``parts_detail``.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError
from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi import Path as FPath
from pydantic import BaseModel, Field, model_validator

from umrs.data_catalog.intake_uploads import (
    IntakeUploadManifest,
    build_default_store,
    new_manifest,
)
from umrs.shared.storage.s3_presign import generate_presigned_put

from ..knowledge.access_scope import writable_project_for
from ..shared.storage.s3_config import S3Config, get_s3_config
from . import _intake_record as record
from ._scope_identity import request_caller_scope
from .files import get_project_id, validate_key
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/uploads", tags=["intake-uploads"])

_MAX_PARTS = 10000
_PART_KEY_TEMPLATE = "{target_key}.__parts/{manifest_id}/part-{part:05d}"

_store: Any = None


def _get_store() -> Any:
    """Lazily resolve the manifest store (test-patchable)."""
    global _store
    if _store is None:
        _store = build_default_store()
    return _store


def _part_key(target_key: str, manifest_id: str, part_no: int) -> str:
    return _PART_KEY_TEMPLATE.format(
        target_key=target_key, manifest_id=manifest_id, part=part_no
    )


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


class RecordPartRequest(BaseModel):
    """Part confirmation body."""

    etag: str = Field(default="", max_length=128)
    size_bytes: int = Field(default=0, ge=0)


def _require_manifest(
    manifest_id: str, request: Request, *, write: bool = True
) -> IntakeUploadManifest:
    """The manifest, when the caller may use it (``record.may_access``).

    The manifest-id routes took no identity: anyone holding an id could read
    it, presign PUTs into its project's storage, record parts and complete it
    (H-1, 2026-10-17). Another project's manifest, or another user's upload
    record, reads as not found.
    """
    manifest = _get_store().get(manifest_id)
    caller = request_caller_scope(request)
    if manifest is None or not record.may_access(manifest, caller, write=write):
        raise_typed(
            PlatformError.intake("not_found", f"Manifest '{manifest_id}' not found"),
        )
    return manifest


def _require_uploading(manifest: IntakeUploadManifest) -> None:
    if manifest.status == "assembled":
        raise_typed(
            PlatformError.intake(
                "conflict",
                "Manifest already assembled — complete is idempotent; use GET",
            ),
        )
    if manifest.status == "failed":
        raise_typed(
            PlatformError.intake(
                "conflict", f"Manifest failed: {manifest.error_note or 'unknown error'}"
            ),
        )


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
    return _create_legacy(body, scoped_project, config)


def _create_legacy(
    body: CreateManifestRequest, scoped_project: str, config: S3Config
) -> dict[str, Any]:
    """The pre-I-1 form: a project-namespaced key in the default bucket."""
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
    """Manifest status: state, part size, received and missing parts."""
    manifest = _require_manifest(manifest_id, request, write=False)
    return {"status": "ok", "manifest": manifest.to_dict()}


@router.delete("/manifests/{manifest_id}", response_model=dict[str, Any])
def abort_manifest(request: Request, manifest_id: str = FPath(...)) -> dict[str, Any]:
    """Abort an open upload; its disk-ledger reservation is released."""
    manifest = _require_manifest(manifest_id, request)
    pool = getattr(request.app.state, "umrs_db_pool", None)
    return record.abort(_get_store(), pool, manifest)


@router.post(
    "/manifests/{manifest_id}/parts/{part_no}/presign", response_model=dict[str, Any]
)
def presign_part(
    request: Request,
    manifest_id: str = FPath(...),
    part_no: int = FPath(..., ge=1),
) -> dict[str, Any]:
    """Presigned PUT URL for one part (client uploads the chunk here)."""
    manifest = _require_manifest(manifest_id, request)
    _require_uploading(manifest)
    if part_no > manifest.expected_parts:
        raise_typed(
            PlatformError.intake(
                "bad_request",
                f"part {part_no} exceeds expected_parts={manifest.expected_parts}",
            ),
        )
    config = get_s3_config()
    part_key = _part_key(manifest.target_key, manifest.manifest_id, part_no)
    url = generate_presigned_put(
        config.get_client(),
        config.bucket,
        part_key,
        ttl=int(os.getenv("UMRS_PRESIGNED_URL_TTL_SEC", "3600")),
        use_external_endpoint=False,
    )
    return {
        "status": "ok",
        "manifest_id": manifest.manifest_id,
        "part": part_no,
        "part_key": part_key,
        "url": url,
        "expires_in": int(os.getenv("UMRS_PRESIGNED_URL_TTL_SEC", "3600")),
    }


@router.post("/manifests/{manifest_id}/parts/{part_no}", response_model=dict[str, Any])
def record_part(
    body: RecordPartRequest,
    request: Request,
    manifest_id: str = FPath(...),
    part_no: int = FPath(..., ge=1),
) -> dict[str, Any]:
    """Record a confirmed part upload (post-PUT handshake + provenance)."""
    manifest = _require_manifest(manifest_id, request)
    _require_uploading(manifest)
    if part_no > manifest.expected_parts:
        raise_typed(
            PlatformError.intake(
                "bad_request",
                f"part {part_no} exceeds expected_parts={manifest.expected_parts}",
            ),
        )
    if part_no not in manifest.received_parts:
        manifest.received_parts.append(part_no)
        manifest.received_parts.sort()
    manifest.parts_detail[str(part_no)] = {
        "etag": body.etag,
        "size_bytes": body.size_bytes,
    }
    _get_store().save(manifest)
    return {
        "status": "ok",
        "manifest_id": manifest.manifest_id,
        "received_parts": manifest.received_parts,
        "missing_parts": manifest.missing_parts(),
    }


def _head_part(client: Any, bucket: str, part_key: str) -> dict[str, Any] | None:
    """HEAD a part; None when absent."""
    try:
        return client.head_object(Bucket=bucket, Key=part_key)
    except ClientError:
        return None


def _assemble_parts(
    client: Any,
    bucket: str,
    manifest: IntakeUploadManifest,
    part_keys: list[str],
    tmp_path: str,
) -> None:
    """Stream each part into one temp file on disk."""
    with tempfile.TemporaryFile(dir=tmp_path) as tmp:
        for part_key in part_keys:
            response = client.get_object(Bucket=bucket, Key=part_key)
            body = response["Body"]
            while True:
                chunk = body.read(8 * 1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
        tmp.flush()
        tmp.seek(0)
        client.put_object(
            Bucket=bucket,
            Key=manifest.target_key,
            Body=tmp,
            Metadata={"upload_manifest_id": manifest.manifest_id},
        )


def _part_keys(manifest: IntakeUploadManifest) -> list[str]:
    """Ordered part keys for a manifest."""
    return [
        _part_key(manifest.target_key, manifest.manifest_id, n)
        for n in range(1, manifest.expected_parts + 1)
    ]


def _probe_parts(
    client: Any, bucket: str, manifest: IntakeUploadManifest
) -> tuple[dict[int, dict[str, Any]], int]:
    """HEAD every part. Returns (present-map, total-bytes)."""
    present: dict[int, dict[str, Any]] = {}
    size_total = 0
    for index, part_key in enumerate(_part_keys(manifest), start=1):
        head = _head_part(client, bucket, part_key)
        if head is not None:
            present[index] = head
            size_total += int(head.get("ContentLength") or 0)
    return present, size_total


def _raise_if_missing(manifest: IntakeUploadManifest, present: dict[int, Any]) -> None:
    """409 with the missing part list when the set is incomplete."""
    missing = [n for n in range(1, manifest.expected_parts + 1) if n not in present]
    if missing:
        raise_typed(
            PlatformError.intake(
                "conflict",
                {
                    "error": "incomplete upload",
                    "missing_parts": missing,
                    "manifest_id": manifest.manifest_id,
                },
            ),
        )


def _merge_part_provenance(
    manifest: IntakeUploadManifest, present: dict[int, dict[str, Any]]
) -> None:
    """Refresh per-part provenance + received list from verified HEADs."""
    for index, head in present.items():
        manifest.parts_detail[str(index)] = {
            "etag": str(head.get("ETag") or "").strip('"'),
            "size_bytes": int(head.get("ContentLength") or 0),
        }
        if index not in manifest.received_parts:
            manifest.received_parts.append(index)
    manifest.received_parts.sort()


def _complete_manifest(
    manifest: IntakeUploadManifest,
    config: S3Config,
    *,
    uploader_user_id: str | None = None,
    pool: Any | None = None,
) -> dict[str, Any]:
    """Verify + assemble + ingest. Returns the completion payload."""
    client = config.get_client()
    bucket = config.bucket

    present, size_total = _probe_parts(client, bucket, manifest)
    _raise_if_missing(manifest, present)

    _assemble_parts(
        client, bucket, manifest, _part_keys(manifest), tempfile.gettempdir()
    )
    final_head = client.head_object(Bucket=bucket, Key=manifest.target_key) or {}
    final_etag = str(final_head.get("ETag") or "").strip('"')

    _merge_part_provenance(manifest, present)

    # Disk budget (ADR-051 D-3, remaining-lanes leg 2026-09-16): the multipart
    # presign lane's catalog write edge. Single assembled-PUT yields a
    # deterministic ETag, so content-dedup holds lane-internally. Charge sits
    # BEFORE the status flip + ingest trigger: a refusal deletes the assembled
    # object but keeps the parts and the manifest re-completable, so freeing
    # quota and re-completing never requires re-uploading a byte (cleanup
    # failure never masks the typed 503).
    if uploader_user_id and pool is not None:
        from umrs.api.disk_ledger import DiskLedger

        conn = pool.getconn()
        try:
            DiskLedger(conn).charge(
                uploader_user_id, content_hash=final_etag, byte_size=size_total
            )
        except Exception:
            try:
                client.delete_object(Bucket=bucket, Key=manifest.target_key)
            except Exception:  # noqa: BLE001 — sweep must never mask the typed refusal
                logger.warning(
                    "quota refusal cleanup failed for %s", manifest.target_key
                )
            raise
        finally:
            pool.putconn(conn)

    manifest.status = "assembled"
    manifest.final_etag = final_etag
    manifest.size_bytes = size_total
    manifest.assembled_at = time.time()
    _get_store().save(manifest)

    from umrs.data_catalog.triggers import trigger_post_upload_ingestion

    job_id = trigger_post_upload_ingestion(
        client,
        bucket,
        s3_key=manifest.target_key,
        object_etag=final_etag,
        project_id=manifest.project_id,
        owner=manifest.owner or manifest.project_id,
        filename=Path(manifest.target_key).name,
    )
    return {
        "status": "assembled",
        "manifest": manifest.to_dict(),
        "final_s3_key": manifest.target_key,
        "final_etag": final_etag,
        "size_bytes": size_total,
        "job_id": job_id,
    }


@router.post("/manifests/{manifest_id}/complete", response_model=dict[str, Any])
def complete_manifest(
    request: Request,
    manifest_id: str = FPath(...),
    x_user_id: str | None = Header(None),
) -> dict[str, Any]:
    """Verify, assemble, ingest, and close the manifest (idempotent)."""
    manifest = _require_manifest(manifest_id, request)
    if manifest.status == "assembled":
        return {
            "status": "assembled",
            "manifest": manifest.to_dict(),
            "idempotent": True,
        }
    _require_uploading(manifest)
    pool = getattr(request.app.state, "umrs_db_pool", None)
    return _complete_manifest(
        manifest, get_s3_config(), uploader_user_id=x_user_id, pool=pool
    )
