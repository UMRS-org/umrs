"""
File handling API endpoints (U-402, U-403, U-404).

Provides presigned URL generation for secure file access.

Endpoints:
- POST /umrs/files/presign - Generate presigned upload/download URLs (legacy;
  downloads: POST /umrs/files/download-capability)
- GET /umrs/files/{file_id}/metadata - Get file metadata
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, NoReturn

from botocore.exceptions import ClientError
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, ConfigDict, Field

from umrs.data_catalog.provenance import (
    CREATE_ONLY,
    CREATE_ONLY_PREFIXES,
    INTAKE_PREFIX,
    SERVER_ONLY,
    SERVER_ONLY_PREFIXES,
    HashedObject,
    ObjectProvenance,
    ObjectRef,
    Sha256Reader,
    hashed,
    intake_key,
    legacy_record,
    lookup_many_best_effort,
    output_prefix_rule,
    provenance_row,
    record_best_effort,
    release_create_only,
    reserve_create_only,
)
from umrs.orchestrator.site_config import get_site_config
from umrs.shared.storage.s3_config import S3Config, get_s3_config
from umrs.shared.storage.s3_presign import (
    generate_presigned_get,
    generate_presigned_put,
)
from umrs.shared.warnings import (
    UMRSWarningError,
    blocking_download_warning,
    check_download_ready,
)

from ._direct_download import MAX_TTL_SEC as DOWNLOAD_MAX_TTL_SEC
from ._direct_download import (
    DownloadCapabilityRequest,
    DownloadCapabilityResponse,
    issue_download_capability,
    require_direct,
    unlogged_signing,
)
from ._ranged_download import DownloadAsk, stream_object
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/files", tags=["files"])


# =============================================================================
# Configuration
# =============================================================================


# =============================================================================
# Request/Response Models
# =============================================================================


class PresignedOperation(str, Enum):
    """Presigned URL operation type."""

    UPLOAD = "upload"  # PUT object
    DOWNLOAD = "download"  # GET object


class PresignRequest(BaseModel):
    """Request to generate presigned URL (U-402)."""

    operation: PresignedOperation = Field(
        ..., description="Operation type: upload or download"
    )
    key: str = Field(..., description="S3 object key (path within bucket)")
    bucket: str | None = Field(
        None, description="Bucket name (uses default if not specified)"
    )
    ttl_sec: int | None = Field(
        None,
        ge=60,
        le=86400,
        description="TTL in seconds (60-86400). A download URL is signed for at "
        f"most {DOWNLOAD_MAX_TTL_SEC}; the answer's ttl_sec is the one in force",
    )
    content_type: str | None = Field(
        None, description="Content-Type for upload operations"
    )
    metadata: dict[str, str] | None = Field(
        None, description="Custom metadata for upload operations"
    )
    # Optional job association for download validation
    job_id: str | None = Field(
        None, description="Job ID to validate download readiness"
    )
    blocking: bool = Field(
        False, description="Block until download is ready (requires job_id)"
    )
    block_timeout: int = Field(
        300, ge=0, le=3600, description="Max seconds to block (0=infinite)"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "operation": "upload",
                "key": "project-123/documents/report.pdf",
                "ttl_sec": 3600,
                "content_type": "application/pdf",
            }
        }
    )


class PresignResponse(BaseModel):
    """Response with presigned URL."""

    url: str = Field(..., description="Presigned URL")
    method: str = Field(..., description="HTTP method to use (PUT/GET)")
    expires_at: str = Field(..., description="URL expiration time (ISO 8601)")
    ttl_sec: int = Field(..., description="TTL in seconds")
    key: str = Field(..., description="S3 object key")
    bucket: str = Field(..., description="S3 bucket name")
    headers: dict[str, str] | None = Field(
        None, description="Required headers for the request"
    )


class FileMetadata(BaseModel):
    """File metadata response."""

    key: str
    bucket: str
    size: int
    content_type: str | None = None
    last_modified: str | None = None
    etag: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    #: The ``object_provenance`` row at this ETag, else the legacy record
    #: (ADR-115 D-4, slice MB-S2b); the raw-key read only.
    provenance: dict[str, Any] | None = None


class UploadResponse(BaseModel):
    """Response for Gateway-mediated file uploads."""

    key: str
    bucket: str
    uri: str
    size: int
    content_type: str | None = None
    filename: str | None = None
    #: Server-computed SHA-256 of the stored bytes (ADR-115 D-2, MB-S2a).
    sha256: str | None = None


class PresignBatchRequest(BaseModel):
    """Batch presigned URL request."""

    requests: list[PresignRequest] = Field(
        ..., min_length=1, max_length=100, description="Batch of presign requests"
    )


class PresignBatchResponse(BaseModel):
    """Batch presigned URL response."""

    results: list[PresignResponse]
    errors: list[dict[str, Any]] = Field(default_factory=list)


# =============================================================================
# Dependencies
# =============================================================================


def _header_str(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _header_bool(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() in ("true", "1")


def _fire_post_upload_ingest(
    s3_client: Any,
    bucket: str,
    object_key: str,
    object_etag: str,
    project_id: str,
    x_user_id: str | None,
    filename: str,
) -> None:
    """Fire the post-upload ingest trigger under a safe owner identity.

    Rejects literal '-'/empty owner placeholders leaked by internal
    forwarders so ingest never runs under bogus owners (user_files/-, s3cfg_-).
    """
    from umrs.data_catalog.triggers import trigger_post_upload_ingestion

    owner = _header_str(x_user_id)
    if owner is None or owner == "-":
        owner = project_id

    trigger_post_upload_ingestion(
        s3_client,
        bucket,
        s3_key=object_key,
        object_etag=object_etag,
        project_id=project_id,
        owner=owner,
        filename=filename,
    )


def _project_id_from_jwt(
    authorization: str | None,
    x_project_id: str | None,
    *,
    strict: bool,
) -> str | None:
    """Resolve a JWT-authorized project, or let MVP use its legacy fallback."""
    # Keep endpoint helpers lazy so file routes do not import the endpoint
    # registry while their own module is being assembled.
    from .endpoints import (
        _claim_project_memberships,
        _jwt_claims,
        _project_id_authorized_by_claims,
    )

    try:
        claims = _jwt_claims(authorization, required=False)
    except HTTPException:
        if strict:
            raise
        # MVP deliberately treats an unusable JWT as absent so its explicit
        # development-only header and default-project fallbacks still apply.
        return None

    if claims is None:
        return None
    if not strict and not _claim_project_memberships(claims):
        # A token without project or membership claims has no usable project
        # authorization; retain MVP's explicit header/default-project behavior.
        return None
    return _project_id_authorized_by_claims(claims, _header_str(x_project_id))


def get_project_id(
    authorization: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_project_id: str | None = Header(None),
    x_user_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
) -> str:
    """
    Extract project_id from request headers.

    Production: Extract from JWT claims in Authorization header.
    MVP/Testing: Accept X-Project-ID header.

    Strict mode: honor X-Verified-Project-ID ONLY with a valid gateway
    signature over the full identity tuple (live-spoof class closed.
    """
    strict = os.environ.get("UMRS_AUTH_MODE", "strict").strip().lower() == "strict"
    verified_project_id = _header_str(x_verified_project_id)
    # Default strict (audit B12): mvp is an explicit dev opt-in.
    if strict and verified_project_id:
        from ._verified_headers import handshake_secret, verified_headers_trusted

        if verified_headers_trusted(
            strict=True,
            secret=handshake_secret(),
            presented_hmac=_header_str(x_verified_hmac),
            user_id=_header_str(x_user_id),
            project_id=verified_project_id,
            is_admin=_header_bool(x_verified_is_admin),
        ):
            return verified_project_id
        raise_typed(
            PlatformError.auth(
                "verified_project_mismatch",
                "Verified project identity rejected (signature mismatch)",
            )
        )

    jwt_project_id = _project_id_from_jwt(authorization, x_project_id, strict=strict)
    if jwt_project_id is not None:
        return jwt_project_id

    # Default strict (audit B12): mvp is an explicit dev opt-in.
    if strict:
        raise_typed(
            PlatformError.auth(
                "verified_project_required",
                (
                    "UMRS_AUTH_MODE=strict requires a verified project claim; "
                    "X-Project-ID and default-project fallbacks are disabled."
                ),
            )
        )

    project_id = _header_str(x_project_id)
    if project_id:
        return project_id

    if authorization and authorization.startswith("Bearer "):
        logger.warning("JWT project_id extraction not implemented, using default")
        return "default-project"

    raise_typed(
        PlatformError.auth(
            "project_required",
            "Missing project_id. Provide X-Project-ID header or valid JWT.",
        )
    )


def get_project_s3_config(
    project_id: str = Depends(get_project_id),
    default: S3Config = Depends(get_s3_config),
) -> S3Config:
    """The caller project's object store (ADR-077): bound, else *default*.

    A project whose binding cannot be read is refused (503) rather than
    served from the default store — its data must not land in the wrong one.
    """
    return bucket_store(None, project_id, default)


def bucket_store(
    bucket: str | None, project_id: str | None, default: S3Config
) -> S3Config:
    """The store that holds *bucket* for the caller's project (ADR-115 D-3).

    ``resolve_bucket_store`` is the one rule the runner uses too: a bound
    project reads and writes its bound store, any other project *default*.
    An unreadable binding answers 503 and never falls back.
    """
    from umrs.shared.storage.project_storage import (
        ProjectStorageUnavailable,
        resolve_bucket_store,
    )

    try:
        store = resolve_bucket_store(bucket, project_id, default=default)
    except ProjectStorageUnavailable as exc:
        raise_typed(PlatformError.projects("unavailable", str(exc)), cause=exc)
    return store if store is not None else default


def validate_key(key: str, project_id: str, *, warn_on_rename: bool = False) -> str:
    """
    Validate and normalize S3 key.

    Ensures key is within project namespace and safe from path traversal.
    Keys outside the caller's namespace are silently re-namespaced into it
    (fail-closed: the read/write then targets the caller's own namespace and
    404s instead of leaking another project's object). ``warn_on_rename``
    surfaces that re-namespacing on client-supplied read paths, where a
    foreign-looking key almost always means client misconfiguration —
    the error handling on those paths would otherwise chase a phantom 404.
    """
    # Normalize key
    key = key.strip("/")

    # Reject path traversal attempts
    if ".." in key.split("/"):
        raise_typed(
            PlatformError.files("traversal", "Invalid key: path traversal not allowed")
        )

    # Check if key is already namespaced
    if key.startswith(f"{project_id}/"):
        return key

    if warn_on_rename and "/" in key:
        logger.warning(
            "validate_key re-namespacing foreign-looking key into project "
            "%r (fail-closed namespacing; likely client misconfiguration): %r",
            project_id,
            key[:120],
        )

    # Namespace the key
    return f"{project_id}/{key}"


def _safe_filename(filename: str) -> str:
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return name or "upload.bin"


def _upload_key(filename: str, purpose: str | None) -> str:
    safe_purpose = re.sub(r"[^A-Za-z0-9._/-]+", "_", (purpose or "uploads")).strip("/")
    if not safe_purpose:
        safe_purpose = "uploads"
    return f"{safe_purpose}/{uuid.uuid4().hex}_{_safe_filename(filename)}"


# =============================================================================
# Endpoints
# =============================================================================


def _charge_upload_quota(
    request: Request,
    s3_client: Any,
    bucket: str,
    object_key: str,
    content: bytes | tuple[str, int],
    x_user_id: str | None,
) -> None:
    """Disk budget (ADR-051 D-3, remaining-lanes leg 2026-09-16): catalog-bound
    bytes charged once per unique content hash; the hash needs no crypto —
    dedup is the only consumer, so a plain md5 of the staged body matches the
    ETag convention one hop up. Refusal deletes the just-staged bytes (cleanup
    never masks the typed 503 — same shape as the knowledge lane; pool conns
    always returned — the 2026-09-09 exhaustion class)."""
    if not x_user_id:
        return
    from umrs.api.disk_ledger import DiskLedger

    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        return
    if isinstance(content, tuple):
        content_hash, byte_size = content  # streamed upload: hashed on the way
    else:
        content_hash, byte_size = hashlib.md5(content).hexdigest(), len(content)
    conn = pool.getconn()
    try:
        DiskLedger(conn).charge(
            x_user_id,
            content_hash=content_hash,
            byte_size=byte_size,
        )
    except Exception:
        try:
            s3_client.delete_object(Bucket=bucket, Key=object_key)
        except Exception:  # noqa: BLE001 — sweep must never mask the typed refusal
            logger.warning("upload quota refusal cleanup failed for %s", object_key)
        raise
    finally:
        pool.putconn(conn)


@router.get("/transfer-policy", summary="Read the site's file transfer policy")
async def get_transfer_policy(
    project_id: str = Depends(get_project_id),
) -> dict[str, Any]:
    """Return the transfer modes this site allows and its default mode."""
    transfer = get_site_config().data_transfer
    return {
        "modes_allowed": transfer.modes_allowed,
        "default_mode": transfer.default_mode,
    }


@router.post(
    "/upload",
    response_model=UploadResponse,
    summary="Upload a file through UMRS",
    description=(
        "Upload a file into project-scoped object storage without returning "
        "presigned URLs. In an ``-output`` bucket, ``runs/`` is written by the "
        "server only (403) and ``reviews/`` is create-only: the save that "
        "creates the key gets 201, any later or concurrent one 409. "
        "``create_only=true`` asks the same of any key (ADR-115 D-11). A key "
        "under ``intake/`` is 409: the upload record writes it (ADR-115 O-8)."
    ),
)
async def upload_file(
    request: Request,
    response: Response,
    file: UploadFile = File(None),
    key: str | None = Form(None),
    purpose: str | None = Form("uploads"),
    bucket: str | None = Form(None),
    create_only: bool = Form(False),
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    x_user_id: str | None = Header(None),
) -> UploadResponse:
    """Store an uploaded file under the caller's project namespace, or — with
    ``bucket`` — at ``key`` in a bucket the caller owns (ADR-079) or whose
    ADR-080 access list admits them (object writes; lifecycle stays
    owner-only)."""
    if not file.filename:
        raise_typed(PlatformError.files("filename_required", "Filename required"))
    if bucket:
        target = _owned_bucket_target(file, bucket, key, x_user_id, project_id)
    else:
        target = _project_target(file, key, purpose, config, project_id)
    _refuse_intake_key(target.key)
    target.create_only = _client_write_rule(target.bucket, target.key, create_only)
    body = await _write_upload(request, file, target, x_user_id, project_id)
    if target.create_only:
        response.status_code = status.HTTP_201_CREATED
    return body


# -- server-only and create-only prefixes (ADR-115 D-11, slice MB-S2c) --------


def _refuse_intake_key(key: str) -> None:
    """409 ``files.intake_prefix_reserved`` for a key under ``intake/``
    (ADR-115 O-8, wave I-4): the intake area is written only through an upload
    record, whose bytes the server verifies, never by this route."""
    if intake_key(key):
        raise_typed(
            PlatformError.files(
                "intake_prefix_reserved",
                f"{key!r} is under {INTAKE_PREFIX!r}: upload it through "
                "POST /umrs/uploads/manifests (`r4 intake push`), not this route",
            )
        )


def _client_write_rule(bucket: str, key: str, create_only: bool = False) -> bool:
    """403 ``files.prefix_write_denied`` for a client write under a
    server-only prefix (``runs/`` in an ``-output`` bucket: step collection
    writes there); else whether the write must create the key (``reviews/``
    in an ``-output`` bucket, or the caller asked)."""
    rule = output_prefix_rule(bucket, key)
    if rule == SERVER_ONLY:
        raise_typed(
            PlatformError.files(
                "prefix_write_denied",
                f"{key!r} in {bucket!r} is under a server-only prefix "
                f"({', '.join(SERVER_ONLY_PREFIXES)}): step collection writes it, "
                "a client never does",
            )
        )
    return create_only or rule == CREATE_ONLY


def _guard_presigned_write(request: PresignRequest, bucket: str, key: str) -> None:
    """A presigned PUT goes to the store directly, so the server can neither
    hash it nor arbitrate create-only: refused under both prefixes."""
    if request.operation != PresignedOperation.UPLOAD:
        return
    if _client_write_rule(bucket, key):
        raise_typed(
            PlatformError.files(
                "prefix_write_denied",
                f"{key!r} in {bucket!r} is create-only "
                f"({', '.join(CREATE_ONLY_PREFIXES)}): save it through "
                "POST /umrs/files/upload, never a presigned PUT",
            )
        )


def _refuse_prefixed_delete(bucket: str, key: str) -> None:
    """Deleting a step output or a write-once record is a write as well."""
    if _client_write_rule(bucket, key):
        raise_typed(
            PlatformError.files(
                "prefix_write_denied",
                f"{key!r} in {bucket!r} is a write-once record "
                f"({', '.join(CREATE_ONLY_PREFIXES)}): it is never deleted by a client",
            )
        )


def _create_only_exists(bucket: str, key: str) -> NoReturn:
    raise_typed(
        PlatformError.files(
            "create_only_exists",
            f"{key!r} in {bucket!r} already exists or is being saved; "
            "a create-only key is written once (save under a new key)",
        )
    )


def _reserve_on(pool: Any, bucket: str, key: str, origin: dict[str, Any]) -> bool:
    """:func:`reserve_create_only` on a pooled connection, committed; a
    database failure is 503 (fail closed: no claim, no write)."""
    try:
        conn = pool.getconn()
    except Exception as exc:  # noqa: BLE001 — no claim possible: refuse the write
        _create_only_unavailable(exc)
    try:
        won = reserve_create_only(conn, bucket, key, **origin)
        conn.commit()
        return won
    except Exception as exc:  # noqa: BLE001 — same: never write without the claim
        with contextlib.suppress(Exception):
            conn.rollback()
        _create_only_unavailable(exc)
    finally:
        pool.putconn(conn)


def _create_only_unavailable(cause: Exception | None = None) -> NoReturn:
    raise_typed(
        PlatformError.files(
            "create_only_unavailable",
            "A create-only save needs the provenance database, which is not "
            "reachable; nothing was written",
        ),
        cause=cause,
    )


def _claim_create_only(
    request: Request, s3_client: Any, target: _UploadTarget, uploader: str | None
) -> Any:
    """Claim ``target`` for this save before its PUT: 409 when the key exists
    (also one written before create-only existed) or another save claimed
    it; 503 with no database. Returns the pool the claim lives in."""
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        _create_only_unavailable()
    _require_absent(s3_client, target.bucket, target.key)
    origin = {
        "source_kind": target.source_kind,
        "uploader": uploader,
        "project_id": target.project_id,
    }
    if not _reserve_on(pool, target.bucket, target.key, origin):
        _create_only_exists(target.bucket, target.key)
    return pool


_NOT_FOUND_CODES = ("404", "NoSuchKey", "NotFound")


def _require_absent(s3_client: Any, bucket: str, key: str) -> None:
    """409 when the store holds *key* (also one written before create-only
    existed); 503 when the store cannot say. Only a "no such key" answer
    reads as absent: a HEAD that failed for another reason (store busy,
    denied) used to read as absent, and the save overwrote the record
    (review of MB-S2c, 2026-11-27)."""
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in _NOT_FOUND_CODES:
            return
        _create_only_unavailable(exc)
    except Exception as exc:  # noqa: BLE001 — fail closed: never write unsure
        _create_only_unavailable(exc)
    _create_only_exists(bucket, key)


def _release_claim(pool: Any, bucket: str, key: str) -> None:
    """Best effort: a save whose PUT failed gives its key back."""
    try:
        conn = pool.getconn()
    except Exception:  # noqa: BLE001 — the key stays claimed; a new key still saves
        logger.warning("create-only release: no connection for %s/%s", bucket, key)
        return
    try:
        release_create_only(conn, bucket, key)
        conn.commit()
    except Exception:  # noqa: BLE001 — same
        with contextlib.suppress(Exception):
            conn.rollback()
        logger.warning("create-only release failed for %s/%s", bucket, key)
    finally:
        pool.putconn(conn)


# -- the one write path of /upload ---------------------------------------------


class _UploadTarget:
    """Where one ``/upload`` writes, and how."""

    def __init__(
        self,
        bucket: str,
        key: str,
        s3_client: Any,
        metadata: dict[str, str],
        project_id: str | None,
    ) -> None:
        self.bucket = bucket
        self.key = key
        self.s3_client = s3_client
        self.metadata = metadata
        self.project_id = project_id
        self.create_only = False

    @property
    def source_kind(self) -> str:
        if output_prefix_rule(self.bucket, self.key) == CREATE_ONLY:
            return "review_record"
        return "local_upload"


def _project_target(
    file: UploadFile,
    key: str | None,
    purpose: str | None,
    config: S3Config,
    project_id: str,
) -> _UploadTarget:
    """The caller project's namespaced key in its store bucket."""
    filename = file.filename or ""  # upload_file refused an empty one
    object_key = validate_key(key or _upload_key(filename, purpose), project_id)
    metadata = {"project_id": project_id, "filename": _safe_filename(filename)}
    return _UploadTarget(
        config.bucket, object_key, config.get_client(), metadata, project_id
    )


def _owned_bucket_target(
    file: UploadFile,
    bucket: str,
    key: str | None,
    x_user_id: str | None,
    project_id: str | None,
) -> _UploadTarget:
    """A raw key in a bucket the caller owns or is shared (ADR-079/080)."""
    _require_owned_bucket(bucket, x_user_id)
    filename = _safe_filename(file.filename or "")
    object_key = _raw_key(key or filename)
    client = bucket_store(bucket, project_id, get_s3_config()).get_client()
    return _UploadTarget(bucket, object_key, client, {"filename": filename}, project_id)


async def _put_streamed(
    file: UploadFile, target: _UploadTarget, content_type: str
) -> Sha256Reader:
    """Stream the body to the store, hashing it (never held in memory:
    2026-10-21, a 1 GiB upload was +1 GiB peak RSS)."""
    reader = Sha256Reader(file.file)
    try:
        await asyncio.to_thread(
            target.s3_client.upload_fileobj,
            reader,
            target.bucket,
            target.key,
            ExtraArgs={"ContentType": content_type, "Metadata": target.metadata},
        )
    except ClientError as e:
        logger.error("S3 error uploading to %s: %s", target.bucket, e)
        raise_typed(
            PlatformError.files("upload_failed", "Failed to upload file"), cause=e
        )
    return reader


async def _store_charged(
    request: Request,
    file: UploadFile,
    target: _UploadTarget,
    content_type: str,
    x_user_id: str | None,
) -> Sha256Reader:
    """PUT, then the disk-budget charge (a refusal deletes the bytes)."""
    reader = await _put_streamed(file, target, content_type)
    _charge_upload_quota(
        request,
        target.s3_client,
        target.bucket,
        target.key,
        (reader.md5.hexdigest(), reader.size),
        x_user_id,
    )
    return reader


async def _write_upload(
    request: Request,
    file: UploadFile,
    target: _UploadTarget,
    x_user_id: str | None,
    project_id: str | None,
) -> UploadResponse:
    """Claim (create-only), store, charge, record provenance, fire ingest."""
    content_type = file.content_type or "application/octet-stream"
    claim = None
    if target.create_only:
        claim = _claim_create_only(
            request, target.s3_client, target, _header_str(x_user_id)
        )
    try:
        reader = await _store_charged(request, file, target, content_type, x_user_id)
    except BaseException:
        if claim is not None:
            _release_claim(claim, target.bucket, target.key)
        raise
    stored = hashed(target.bucket, target.key, reader, content_type)
    _record_upload(
        request, target.s3_client, stored, project_id, x_user_id, target.source_kind
    )
    if project_id:
        # W4: every upload fires the ingest event so `triggers: on: ingest`
        # work. The md5 stands in for the ETag (a multipart ETag differs);
        # ingest re-reads the live ETag when they disagree (data_catalog.ingest).
        _fire_post_upload_ingest(
            target.s3_client,
            target.bucket,
            target.key,
            reader.md5.hexdigest(),
            project_id,
            x_user_id,
            file.filename or "",
        )
    return UploadResponse(
        key=target.key,
        bucket=target.bucket,
        uri=f"s3://{target.bucket}/{target.key}",
        size=reader.size,
        content_type=content_type,
        filename=file.filename,
        sha256=reader.sha256.hexdigest(),
    )


@router.post(
    "/presign",
    response_model=PresignResponse,
    summary="Generate presigned URL",
    description=f"""
    Generate a presigned URL for secure file upload or download (U-402).

    For downloads, `POST /umrs/files/download-capability` supersedes this route.

    **Upload workflow:**
    1. Client requests presigned upload URL
    2. Client uploads file directly to S3 using PUT with the presigned URL
    3. S3 validates signature and accepts the upload

    **Download workflow:**
    1. Client requests presigned download URL
    2. Client downloads file directly from S3 using GET
    3. URL expires after `ttl_sec` of the answer: at most
       {DOWNLOAD_MAX_TTL_SEC} seconds, also when more or nothing was asked for

    **Security:**
    - URLs are time-limited (upload: configurable TTL, max 24 hours;
      download: max {DOWNLOAD_MAX_TTL_SEC} seconds)
    - Keys are namespaced by project_id
    - Signatures prevent tampering
    """,
)
async def generate_presigned_url(
    request: PresignRequest,
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    x_user_id: str | None = Header(None),
) -> PresignResponse:
    """Generate presigned URL for upload or download.

    For download operations, if job_id is provided, validates that
    the job's task has completed before generating the URL.
    If blocking=true, waits until the download is ready or timeout.

    A signed store URL is direct transfer (ADR-128 D-2): a site whose
    ``data_transfer`` setting does not allow it refuses by name. For
    downloads ``/download-capability`` supersedes this route, and the
    lifetime here has the same upper bound.
    """
    require_direct()
    return await _generate_presigned_url_impl(
        request, project_id, config, x_user_id=x_user_id
    )


def _download_not_ready_error(job_id: str, attempt_status: str) -> UMRSWarningError:
    """Create HTTP 409 for download not ready."""
    warning = blocking_download_warning(job_id, attempt_status, retry_after=30)
    warning.details.setdefault("operation", "download")
    warning.details.setdefault("reason", "task_not_ready")
    return UMRSWarningError(warning, http_status=status.HTTP_409_CONFLICT)


def _raise_job_not_found(job_id: str, cause: Exception | None = None) -> NoReturn:
    """A missing job and another project's job read the same (H-1 A.2)."""
    raise_typed(
        PlatformError.files("job_not_found", f"Job {job_id} was not found"),
        cause=cause,
    )


def _job_visible(job: Any, project_id: str, is_admin: bool = False) -> bool:
    """Whether the caller's project (or a verified admin) may see *job*."""
    return is_admin or getattr(job, "project_id", None) == project_id


def _presign_attempt_status(job_store, job_id: str, project_id: str) -> str:
    """Status gating a presigned download: the active attempt's, else the job's.

    A job of another project is 404 like a missing one: the download key is
    the caller's own, and its readiness showed the foreign job's state
    (H-1, 2026-10-18).
    """
    from umrs.jobs.store import JobNotFoundError

    try:
        job = job_store.get_job(job_id)
        if not _job_visible(job, project_id):
            _raise_job_not_found(job_id)
        if not job.active_attempt_id:
            return job.status.value
        return job_store.get_attempt(job.active_attempt_id).status.value
    except HTTPException:
        raise
    except JobNotFoundError as exc:
        _raise_job_not_found(job_id, cause=exc)
    except Exception as exc:
        logger.warning(
            "Failed to read job status for presign download job_id=%s: %s",
            job_id,
            exc,
        )
        raise_typed(
            PlatformError.files(
                "auth_unavailable",
                "Job status is unavailable; download cannot be authorized",
            ),
            cause=exc,
        )


async def _await_download_readiness(request: PresignRequest, project_id: str) -> None:
    """Validate download readiness for a job_id (loop until ready / deadline / fail)."""
    from .jobs import get_optional_job_store as get_jobs_store

    job_store = get_jobs_store()
    if not job_store:
        raise_typed(
            PlatformError.files(
                "auth_unavailable",
                "Job status is unavailable; download cannot be authorized",
            )
        )

    deadline = asyncio.get_running_loop().time() + request.block_timeout
    while True:
        attempt_status = _presign_attempt_status(job_store, request.job_id, project_id)
        readiness = check_download_ready(
            request.job_id, attempt_status, blocking=request.blocking
        )
        if readiness["ready"]:
            break
        if not request.blocking or asyncio.get_running_loop().time() >= deadline:
            raise _download_not_ready_error(request.job_id, attempt_status)
        await asyncio.sleep(2)


async def _presign_upload(
    request: PresignRequest,
    s3_client: Any,
    bucket: str,
    key: str,
    ttl_sec: int,
    endpoint_override: str | None = None,
) -> str:
    """Compute URL for an upload (PUT) presign.

    ``endpoint_override`` pins a project-bound store's own endpoint (ADR-077);
    otherwise the server-wide presign endpoint applies.
    """
    # NOTE: for metadata support we still call boto3 directly here because the
    # shared utility doesn't handle per-object metadata.
    if request.metadata:
        params: dict[str, Any] = {
            "Bucket": bucket,
            "Key": key,
            "Metadata": request.metadata,
        }
        if request.content_type:
            params["ContentType"] = request.content_type
        return s3_client.generate_presigned_url(
            ClientMethod="put_object",
            Params=params,
            ExpiresIn=ttl_sec,
        )
    return generate_presigned_put(
        s3_client,
        bucket,
        key,
        content_type=request.content_type or "application/octet-stream",
        ttl=ttl_sec,
        endpoint_override=endpoint_override,
    )


def _presign_ttl(request: PresignRequest, config: S3Config) -> int:
    """The lifetime to sign for: the asked one (or the server's default)
    within the server's maximum. A download is cut to a download
    capability's maximum, never refused, so an older client still works."""
    ttl = min(request.ttl_sec or config.default_ttl, config.max_ttl)
    if request.operation == PresignedOperation.DOWNLOAD:
        return min(ttl, DOWNLOAD_MAX_TTL_SEC)
    return ttl


async def _generate_presigned_url_impl(
    request: PresignRequest,
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    *,
    x_user_id: str | None = None,
) -> PresignResponse:
    """Core presign implementation split by operation (upload/download)."""
    bucket = _namespace_bucket(request.bucket, config, x_user_id)
    if request.operation == PresignedOperation.DOWNLOAD and request.job_id:
        await _await_download_readiness(request, project_id)

    key = validate_key(request.key, project_id, warn_on_rename=True)
    _guard_presigned_write(request, bucket, key)
    ttl_sec = _presign_ttl(request, config)

    try:
        s3_client = config.get_client()

        if request.operation == PresignedOperation.UPLOAD:
            with unlogged_signing():
                url = await _presign_upload(
                    request,
                    s3_client,
                    bucket,
                    key,
                    ttl_sec,
                    endpoint_override=getattr(config, "presign_endpoint", None),
                )
            headers = {}
            if request.content_type:
                headers["Content-Type"] = request.content_type
            method = "PUT"
        else:
            with unlogged_signing():
                url = generate_presigned_get(
                    s3_client, bucket, key, ttl=ttl_sec, use_external_endpoint=False
                )
            headers = None
            method = "GET"

        expires_at = datetime.now(timezone.utc).replace(microsecond=0) + __import__(
            "datetime"
        ).timedelta(seconds=ttl_sec)

        logger.info(
            "Generated presigned %s URL",
            request.operation.value,
            extra={"project_id": project_id, "key": key, "ttl_sec": ttl_sec},
        )

        return PresignResponse(
            url=url,
            method=method,
            expires_at=expires_at.isoformat().replace("+00:00", "Z"),
            ttl_sec=ttl_sec,
            key=key,
            bucket=bucket,
            headers=headers,
        )

    except ClientError as e:
        logger.error(f"S3 error generating presigned URL: {e}")
        raise_typed(
            PlatformError.files(
                "presign_failed",
                f"Failed to generate presigned URL: {e.response['Error']['Message']}",
            ),
            cause=e,
        )
    except Exception as e:
        logger.error(f"Error generating presigned URL: {e}")
        raise_typed(
            PlatformError.files("presign_failed", "Failed to generate presigned URL"),
            cause=e,
        )


@router.post(
    "/presign/batch",
    response_model=PresignBatchResponse,
    summary="Generate multiple presigned URLs",
    description=(
        "Generate presigned URLs for multiple files in a single request. Each item "
        "has the bounds of `/umrs/files/presign`: a download URL lives at most "
        f"{DOWNLOAD_MAX_TTL_SEC} seconds. For downloads, "
        "`POST /umrs/files/download-capability` supersedes this route."
    ),
)
async def generate_presigned_urls_batch(
    request: PresignBatchRequest,
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    x_user_id: str | None = Header(None),
) -> PresignBatchResponse:
    """Generate multiple presigned URLs."""
    require_direct()  # the whole batch, not one error per item

    results = []
    errors = []

    for idx, req in enumerate(request.requests):
        try:
            result = await generate_presigned_url(req, project_id, config, x_user_id)
            results.append(result)
        except HTTPException as e:
            errors.append(
                {
                    "index": idx,
                    "key": req.key,
                    "error": e.detail,
                }
            )
        except Exception as e:
            errors.append(
                {
                    "index": idx,
                    "key": req.key,
                    "error": str(e),
                }
            )

    return PresignBatchResponse(results=results, errors=errors)


@router.delete(
    # ``:path``: every key /upload writes has a slash (``uploads/<id>_name``),
    # and a plain ``{file_id}`` never matched one, so no uploaded file could be
    # deleted (404 from the router, encoded or not; cycle-3, 2026-10-21).
    "/{file_id:path}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a file",
    description="Delete a file by its ID (key).",
)
async def delete_file(
    file_id: str,
    bucket: str | None = None,
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    x_user_id: str | None = Header(None),
) -> None:
    """Delete a file."""

    key = validate_key(file_id, project_id, warn_on_rename=True)
    bucket_name = _namespace_bucket(bucket, config, x_user_id)
    _refuse_prefixed_delete(bucket_name, key)
    if bucket and bucket_name not in _namespaced_buckets(config):
        _require_lifecycle_owned_bucket(bucket_name, x_user_id)

    try:
        s3_client = config.get_client()
        s3_client.delete_object(Bucket=bucket_name, Key=key)

        try:
            from umrs.api.catalog_store import get_optional_catalog_meta_store

            catalog_store = get_optional_catalog_meta_store()
            if catalog_store is not None:
                catalog_store.delete(project_id, key)
        except Exception:
            logger.exception("Failed to delete catalog metadata for %s", key)

        logger.info(
            "Deleted file",
            extra={
                "project_id": project_id,
                "key": key,
                "bucket": bucket_name,
            },
        )

    except ClientError as e:
        logger.error(f"S3 error deleting file: {e}")
        raise_typed(
            PlatformError.files("delete_failed", "Failed to delete file"), cause=e
        )


# -- personal / provisioned buckets the caller owns (ADR-079) -----------------


def _require_owned_bucket(bucket: str, user_id: str | None) -> None:
    """Refuse unless the verified caller owns *bucket* (or its input bucket,
    for an ``-output`` pair) or the bucket's ADR-080 access list admits
    them — the HPC lane's own ownership rule."""
    from umrs.server.step_staging import bucket_owned_by

    if (
        not isinstance(user_id, str)
        or not user_id
        or not bucket_owned_by(bucket, user_id)
    ):
        raise_typed(
            PlatformError.files(
                "bucket_denied",
                f"Bucket {bucket!r} is not one of yours or shared with you "
                "(create one with `r4 bucket create`; list them with "
                "`r4 bucket list`)",
            )
        )


def _bucket_lifecycle_owned_by(bucket: str, user_id: str | None) -> bool:
    """Whether *user_id* may perform lifecycle writes in *bucket*.

    ADR-080 access-list admission is object read/write, not ownership. A
    recorded personal owner is authoritative (including its ``-output``
    pair); otherwise retain the provisioned owner-prefix fallback without
    allowing the shared-access branch to become lifecycle ownership.
    """
    from umrs.server import step_staging

    if not user_id:
        return False
    personal_owner = step_staging._personal_owner(bucket)
    if personal_owner is not None:
        return personal_owner == user_id
    if step_staging._personal_shared(bucket, user_id):
        return False
    return step_staging.bucket_owned_by(bucket, user_id)


def _require_lifecycle_owned_bucket(bucket: str, user_id: str | None) -> None:
    """403 unless *user_id* owns the bucket for lifecycle writes."""
    if not _bucket_lifecycle_owned_by(bucket, user_id):
        raise_typed(
            PlatformError.files(
                "bucket_denied", f"Bucket {bucket!r} is not owned by user {user_id!r}"
            )
        )


def _namespace_bucket(bucket: str | None, config: S3Config, user_id: str | None) -> str:
    """Bucket for a project-namespaced key operation (presign, metadata,
    delete, exists): the caller project's store bucket, its ``-output`` pair,
    an ``S3_DOWNLOAD_EXTRA_BUCKETS`` entry or the server default bucket (the
    one the gateway's download ACL names) pass as before; any other bucket
    must be one the caller owns or is shared (``_require_owned_bucket``).

    These four routes honoured any caller-named ``bucket`` (H-1, 2026-10-17);
    the key stays project-prefixed either way. ``user_id`` is the
    ``X-User-ID`` that ``get_project_id`` verified with the identity tuple
    in strict mode.
    """
    if not bucket:
        return config.bucket
    if bucket in _cross_bucket_allowlist(config) or bucket == get_s3_config().bucket:
        return bucket
    _require_owned_bucket(bucket, user_id)
    return bucket


def _namespaced_buckets(config: S3Config) -> set[str]:
    """Buckets whose keys this API project-namespaces: the allowlist and the
    server default bucket (the ones ``_namespace_bucket`` passes as before)."""
    return _cross_bucket_allowlist(config) | {get_s3_config().bucket}


def _raw_key(key: str) -> str:
    """A key in an owned bucket keeps its own layout (no project prefix);
    traversal and empty keys are refused."""
    cleaned = str(key or "").strip().lstrip("/")
    if not cleaned or ".." in cleaned.split("/") or "\x00" in cleaned:
        raise_typed(PlatformError.files("traversal", f"Invalid key: {key!r}"))
    return cleaned


def _record_upload(
    request: Request,
    s3_client: Any,
    stored: HashedObject,
    project_id: str | None,
    x_user_id: str | None,
    source_kind: str = "local_upload",
) -> None:
    """Provenance row (``local_upload``, or ``review_record`` for a
    create-only save under ``reviews/``; server-hashed, so ``verified``) and
    one ``data.upload`` audit row for an object this route just stored
    (ADR-115 D-2/D-12, slices MB-S2a/MB-S2c). Neither ever fails the upload: with no
    database pool, or no ETag from the store, the object stays legacy."""
    from umrs.audit.security_events import emit_data

    uploader = _header_str(x_user_id)
    pool = getattr(request.app.state, "umrs_db_pool", None)
    row = None
    if pool is not None:  # no database: no row, and no ETag read for one
        row = provenance_row(
            s3_client,
            stored,
            source_kind,
            uploader=uploader,
            project_id=project_id or None,
        )
    written = row is not None and record_best_effort(pool, row)
    emit_data(
        "data.upload",
        actor=uploader or "",
        project_id=project_id or "",
        bucket=stored.bucket,
        key=stored.key,
        size=stored.size,
        sha256=stored.sha256,
        content_type=stored.content_type,
        source_kind=source_kind,
        provenance=written,
    )


class ListedObject(BaseModel):
    key: str
    size: int
    last_modified: str | None = None
    #: The store's ETag, unquoted (ADR-115 D-4): a review pins it.
    etag: str | None = None
    #: With ``fields=provenance``: the row at this ETag, else the legacy record.
    provenance: dict[str, Any] | None = None


class ListObjectsResponse(BaseModel):
    bucket: str
    prefix: str
    objects: list[ListedObject] = Field(default_factory=list)
    #: With ``delimiter=/``: the "folders" directly under ``prefix``.
    prefixes: list[str] = Field(default_factory=list)
    delimiter: str | None = None
    next_token: str | None = None


#: ``/files/list`` options (ADR-115 D-4): one delimiter, one extra field.
_LIST_DELIMITERS = frozenset({"/"})
_LIST_FIELDS = frozenset({"provenance"})


def _cross_bucket_allowlist(config: S3Config) -> set[str]:
    """Buckets a caller may read without project namespace enforcement.

    Upload bucket is per-project namespaced; workflow artifacts live in the
    paired ``<input>-output`` bucket with an internal layout (``runs/…``,
    ``results/…``). Additional allowed buckets via
    ``S3_DOWNLOAD_EXTRA_BUCKETS`` (comma separated).
    """
    allowed = {config.bucket, f"{config.bucket}-output"}
    extra = os.getenv("S3_DOWNLOAD_EXTRA_BUCKETS", "")
    allowed.update(b.strip() for b in extra.split(",") if b.strip())
    return allowed


def _resolve_download_key(
    path: str, bucket_name: str, project_id: str, config: S3Config
) -> str:
    """Resolve caller key (project-namespaced for upload bucket; raw for
    cross-bucket artifact reads) with traversal guard everywhere."""
    if bucket_name == config.bucket:
        return validate_key(path, project_id, warn_on_rename=True)
    # Cross-bucket reads (workflow artifact plane) use the bucket's own
    # layout; still reject traversal but do not re-namespace.
    key = path.strip("/")
    if ".." in key.split("/"):
        raise_typed(
            PlatformError.files("traversal", "Invalid key: path traversal not allowed")
        )
    return key


def _request_method(request: Request) -> str:
    return request.method


def _download_ask(
    method: Any, range_header: Any, if_range: Any, disposition: Any
) -> DownloadAsk:
    """The read options; non-string values (direct calls) mean "absent"."""
    return DownloadAsk(
        range_header=_header_str(range_header),
        if_range=_header_str(if_range),
        disposition=_header_str(disposition),
        head_only=_header_str(method) == "HEAD",
    )


def _download_target(
    path: str,
    bucket: str | None,
    project_id: str,
    config: S3Config,
    user_id: str | None,
) -> tuple[S3Config, str, str]:
    """``(store, bucket, key)`` of an object the caller may read, else the
    typed refusal: the one access rule of the relay download and of the
    download capability. No store call happens here."""
    bucket_name = bucket or config.bucket
    if bucket and bucket_name not in _cross_bucket_allowlist(config):
        _require_owned_bucket(bucket_name, user_id)
        store = bucket_store(bucket_name, project_id, get_s3_config())
        return store, bucket_name, _raw_key(path)
    if bucket_name not in _cross_bucket_allowlist(config):
        raise_typed(
            PlatformError.files(
                "bucket_denied", f"Bucket not in download allowlist: {bucket_name}"
            )
        )
    return (
        config,
        bucket_name,
        _resolve_download_key(path, bucket_name, project_id, config),
    )


_DOWNLOAD_ROUTE_SUMMARY = (
    "Stream a file from project storage (Phase-2l: no presigned URL exposure)"
)
_DOWNLOAD_ROUTE_DESCRIPTION = (
    "Stream the contents of an S3 object to the caller. The platform "
    "performs the S3 request internally (Phase 2l); never exposes "
    "presigned URLs to external clients. ADR-115 D-1: one byte range "
    "(`Range: bytes=a-b | a- | -n`) answers 206, an unsatisfiable one "
    "416; `If-Range` with another validator, several ranges or a "
    "malformed one answer the full 200; `HEAD` answers the headers; "
    "`?disposition=inline` applies to the media allowlist only."
)


@router.api_route(
    "/download/{path:path}",
    methods=["GET"],
    operation_id="download_file_stream_umrs_files_download__path__get",
    summary=_DOWNLOAD_ROUTE_SUMMARY,
    description=_DOWNLOAD_ROUTE_DESCRIPTION,
)
@router.api_route(
    "/download/{path:path}",
    methods=["HEAD"],
    operation_id="download_file_stream_umrs_files_download__path__head",
    summary=_DOWNLOAD_ROUTE_SUMMARY,
    description=_DOWNLOAD_ROUTE_DESCRIPTION,
)
async def download_file_stream(
    path: str,
    bucket: str | None = Query(
        None, description="Bucket name (defaults to configured bucket)"
    ),
    disposition: str | None = Query(
        None, description="`inline` for allowlisted media types; else attachment"
    ),
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    x_user_id: str | None = Header(None),
    range_header: str | None = Header(None, alias="Range"),
    if_range: str | None = Header(None, alias="If-Range"),
    method: str = Depends(_request_method),
):
    """Stream an S3 object stored in the caller's project namespace, or from a
    bucket the caller owns (ADR-079: personal/provisioned + ``-output``).

    Authorization (allowlist, ``_require_owned_bucket``) runs before any S3
    call; a ranged request never reaches the store before it passes."""
    ask = _download_ask(method, range_header, if_range, disposition)
    store, bucket_name, key = _download_target(
        path, bucket, project_id, config, x_user_id
    )
    return stream_object(store.get_client(), bucket_name, key, ask)


@router.post(
    "/download-capability",
    response_model=DownloadCapabilityResponse,
    summary="A short-lived direct GET for one object (ADR-128 D-2)",
    description=(
        "Where the site allows `direct` transfer: one presigned `GET` for "
        "exactly one object the caller may read through "
        "`/umrs/files/download` (same access rule, same 403 and 404). "
        "Otherwise 409 `intake.transfer_mode_not_allowed`, or 409 "
        "`files.direct_not_configured` where the site names no store address "
        "for clients; the client then downloads through the relay."
    ),
)
async def create_download_capability(
    body: DownloadCapabilityRequest,
    response: Response,
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    x_user_id: str | None = Header(None),
) -> DownloadCapabilityResponse:
    """Policy first, then the relay's access check, then one store ``HEAD``;
    the URL is a bearer capability and is never logged."""
    require_direct()
    store, bucket_name, key = _download_target(
        body.key, body.bucket, project_id, config, x_user_id
    )
    response.headers["Cache-Control"] = "private, no-store"
    return issue_download_capability(store, bucket_name, key, body.ttl_sec)


def _list_fields(fields: str | None) -> frozenset[str]:
    asked = frozenset(f.strip() for f in (fields or "").split(",") if f.strip())
    unknown = sorted(asked - _LIST_FIELDS)
    if unknown:
        raise_typed(
            PlatformError.files(
                "list_option_invalid", f"Unknown fields {unknown}; known: provenance"
            )
        )
    return asked


def _list_kwargs(
    bucket: str, prefix: str, token: str | None, limit: int, delimiter: str | None
) -> dict[str, Any]:
    if delimiter is not None and delimiter not in _LIST_DELIMITERS:
        raise_typed(
            PlatformError.files("list_option_invalid", "Only delimiter=/ is supported")
        )
    kwargs: dict[str, Any] = {
        "Bucket": bucket,
        "Prefix": prefix.lstrip("/"),
        "MaxKeys": limit,
    }
    if token:
        kwargs["ContinuationToken"] = token
    if delimiter:
        kwargs["Delimiter"] = delimiter
    return kwargs


def _unquoted(etag: Any) -> str | None:
    return (etag.strip('"') or None) if isinstance(etag, str) else None


def _listed(item: dict[str, Any]) -> ListedObject:
    modified = item.get("LastModified")
    return ListedObject(
        key=str(item.get("Key")),
        size=int(item.get("Size") or 0),
        last_modified=modified.isoformat() if modified else None,
        etag=_unquoted(item.get("ETag")),
    )


def _with_provenance(
    request: Request, bucket: str, objects: list[ListedObject]
) -> list[ListedObject]:
    """Each object's provenance in ONE batched SELECT for the page (never a
    ``head_object`` or a query per key); legacy without a database. An
    object listed without an ETag reads legacy too: no row can prove it
    describes the listed version ("" would match any version's row)."""
    refs: list[ObjectRef] = [(bucket, obj.key, obj.etag) for obj in objects if obj.etag]
    found = lookup_many_best_effort(
        getattr(request.app.state, "umrs_db_pool", None), refs
    )
    return [
        obj.model_copy(
            update={"provenance": _provenance_of(found, bucket, obj).as_dict()}
        )
        for obj in objects
    ]


def _provenance_of(
    found: dict[tuple[str, str], ObjectProvenance], bucket: str, obj: ListedObject
) -> ObjectProvenance:
    return found.get((bucket, obj.key)) or legacy_record(bucket, obj.key, "")


def _emit_tree_audit(
    result: ListObjectsResponse, actor: str | None, project_id: str
) -> None:
    """Audit a completed folder-shaped listing without changing its response."""
    if result.delimiter != "/":
        return
    from umrs.audit.security_events import emit_data

    emit_data(
        "data.tree",
        actor=actor or "",
        project_id=project_id,
        outcome="success",
        bucket=result.bucket,
        prefix=result.prefix,
        delimiter=result.delimiter,
        object_count=len(result.objects),
        prefix_count=len(result.prefixes),
        has_next=result.next_token is not None,
    )


@router.get(
    "/list",
    response_model=ListObjectsResponse,
    summary="List objects in a bucket the caller owns (ADR-079)",
)
async def list_owned_objects(
    request: Request,
    bucket: str = Query(..., description="A bucket you own, or its -output pair"),
    prefix: str = Query("", description="Key prefix"),
    token: str | None = Query(None, description="next_token of the previous page"),
    limit: int = Query(1000, ge=1, le=1000),
    delimiter: str | None = Query(
        None, description="`/`: one level; sub-folders come back in `prefixes`"
    ),
    fields: str | None = Query(None, description="`provenance`: add each object's row"),
    project_id: str = Depends(get_project_id),
    x_user_id: str | None = Header(None),
) -> ListObjectsResponse:
    """Keys, sizes and ETags under *prefix*; with ``delimiter=/`` one level
    of a folder tree (``prefixes``, ADR-115 D-4). The server lists, the
    caller never gets a credential or a presigned URL. The store is the one
    the runner writes the bucket in (ADR-115 D-3). ``limit`` counts objects
    and prefixes together (S3 ``MaxKeys``); ``next_token`` pages both."""
    _require_owned_bucket(bucket, x_user_id)
    wanted = _list_fields(fields)
    kwargs = _list_kwargs(bucket, prefix, token, limit, delimiter)
    s3_client = bucket_store(bucket, project_id, get_s3_config()).get_client()
    try:
        page = await asyncio.to_thread(s3_client.list_objects_v2, **kwargs)
    except ClientError as e:
        raise_typed(
            PlatformError.files("list_failed", f"Failed to list {bucket}"), cause=e
        )
    objects = [_listed(item) for item in page.get("Contents") or []]
    if "provenance" in wanted:
        objects = await asyncio.to_thread(_with_provenance, request, bucket, objects)
    result = ListObjectsResponse(
        bucket=bucket,
        prefix=kwargs["Prefix"],
        objects=objects,
        prefixes=[str(p.get("Prefix")) for p in page.get("CommonPrefixes") or []],
        delimiter=delimiter,
        next_token=page.get("NextContinuationToken")
        if page.get("IsTruncated")
        else None,
    )
    _emit_tree_audit(result, x_user_id, project_id)
    return result


@router.post(
    "/exists",
    summary="Check if files exist",
    description="Check if one or more files exist in storage.",
)
async def check_files_exist(
    keys: list[str],
    bucket: str | None = None,
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    x_user_id: str | None = Header(None),
) -> dict[str, bool]:
    """Check if files exist."""

    bucket_name = _namespace_bucket(bucket, config, x_user_id)
    results = {}

    try:
        s3_client = config.get_client()

        for key in keys:
            namespaced_key = validate_key(key, project_id, warn_on_rename=True)
            try:
                s3_client.head_object(Bucket=bucket_name, Key=namespaced_key)
                results[key] = True
            except ClientError as e:
                if e.response["Error"]["Code"] == "404":
                    results[key] = False
                else:
                    raise

        return results

    except ClientError as e:
        logger.error(f"S3 error checking files: {e}")
        raise_typed(
            PlatformError.files("bucket_unreachable", "Failed to check files"), cause=e
        )


# =============================================================================
# Download Status & Blocking Mode (Issue #87)
# =============================================================================


class DownloadStatusResponse(BaseModel):
    """Response for download readiness check."""

    ready: bool
    job_id: str
    status: str
    message: str | None = None
    warnings: list[dict[str, Any]] | None = None
    retry_after: int | None = None
    blocking: bool = False


def _visible_job(job_store, job_id: str, scope: tuple[str, bool]):
    """The job if the caller may see it (``scope`` = project, verified admin).

    A missing job and another project's job are both 404
    ``files.job_not_found``: download-status answered any job's state by id
    with no identity (H-1 A.2, 2026-10-18). Store failures propagate.
    """
    from umrs.jobs.store import JobNotFoundError

    try:
        job = job_store.get_job(job_id)
    except JobNotFoundError as exc:
        _raise_job_not_found(job_id, cause=exc)
    if not _job_visible(job, *scope):
        _raise_job_not_found(job_id)
    return job


def _attempt_ready_state(job_store, job_id: str, job) -> DownloadStatusResponse | None:
    """Return ready response or None when attempt isn't ready (blocking poll only)."""
    try:
        attempt = job_store.get_attempt(job.active_attempt_id)
        status_result = check_download_ready(
            job_id, attempt.status.value, blocking=False
        )
        if status_result["ready"]:
            return DownloadStatusResponse(
                ready=True,
                job_id=job_id,
                status=attempt.status.value,
                message="Download is ready",
            )
    except Exception:
        logger.warning(
            "Failed to read attempt status for job %s during blocking poll",
            job_id,
            exc_info=True,
        )
    return None


def _poll_once(
    job_store, job_id: str, scope: tuple[str, bool]
) -> DownloadStatusResponse | None:
    """One blocking-poll step: the ready response, or None to keep polling.

    A missing or foreign job ends the poll with 404 at once.
    """
    try:
        job = _visible_job(job_store, job_id, scope)
    except HTTPException:
        raise
    except Exception:
        logger.warning(
            "Failed to read job status for job %s during blocking poll",
            job_id,
            exc_info=True,
        )
        return None
    if job.active_attempt_id:
        return _attempt_ready_state(job_store, job_id, job)
    return None


async def _poll_job_until_ready(
    job_store, job_id: str, timeout: int, scope: tuple[str, bool]
) -> DownloadStatusResponse:
    """Blocking poll until ready or timeout."""
    start = time.time()
    while time.time() - start < timeout:
        ready_state = _poll_once(job_store, job_id, scope)
        if ready_state is not None:
            return ready_state
        await asyncio.sleep(2)

    return DownloadStatusResponse(
        ready=False,
        job_id=job_id,
        status="timeout",
        message=f"Download not ready within {timeout}s timeout",
        warnings=[
            {
                "category": "blocking",
                "message": f"Timed out waiting for job {job_id} to complete",
                "suggestion": "Check job status or increase timeout",
            }
        ],
        blocking=True,
    )


def _status_from_attempt(job_id: str, attempt) -> DownloadStatusResponse:
    """Build response from an attempt's readiness evaluation."""
    status_result = check_download_ready(job_id, attempt.status.value, blocking=False)
    not_ready_warning = status_result.get("error")
    return DownloadStatusResponse(
        ready=status_result["ready"],
        job_id=job_id,
        status=attempt.status.value,
        message=(
            None
            if status_result["ready"]
            else (
                not_ready_warning.get("message")
                if isinstance(not_ready_warning, dict)
                else None
            )
        ),
        warnings=(
            [not_ready_warning]
            if not status_result["ready"] and isinstance(not_ready_warning, dict)
            else None
        ),
        blocking=status_result.get("blocking", False),
        retry_after=30 if not status_result["ready"] else None,
    )


def _nonblocking_job_status(
    job_store, job_id: str, scope: tuple[str, bool]
) -> DownloadStatusResponse:
    """Single-shot (non-blocking) readiness check."""
    try:
        job = _visible_job(job_store, job_id, scope)
        if job.active_attempt_id:
            attempt = job_store.get_attempt(job.active_attempt_id)
            return _status_from_attempt(job_id, attempt)
        if job.status.value in ("completed",):
            return DownloadStatusResponse(
                ready=True,
                job_id=job_id,
                status=job.status.value,
                message="Download is ready",
            )
        return DownloadStatusResponse(
            ready=False,
            job_id=job_id,
            status=job.status.value,
            message=f"Task is {job.status.value} — download not available yet",
            retry_after=30,
        )
    except HTTPException:
        raise
    except Exception:
        logger.warning(
            "Failed to determine download status for job %s",
            job_id,
            exc_info=True,
        )
        return DownloadStatusResponse(
            ready=False,
            job_id=job_id,
            status="unknown",
            message=f"Could not determine status for job {job_id}",
            retry_after=10,
        )


@router.get(
    "/download-status",
    response_model=DownloadStatusResponse,
    summary="Check download readiness",
    description=(
        "Check if a job's download is ready. Returns current task status. "
        "Use blocking=true to wait until ready or timeout."
    ),
)
async def check_download_status(
    job_id: str = Query(..., description="Job ID to check"),
    blocking: bool = Query(False, description="Block until download is ready"),
    timeout: int = Query(300, ge=0, le=3600, description="Max seconds to block"),
    project_id: str = Depends(get_project_id),
    x_verified_is_admin: str | None = Header(None),
) -> DownloadStatusResponse:
    """Check if download is ready for a job, optionally blocking.

    Only the caller's project's jobs are visible (a verified admin sees
    every job); a missing or foreign job is 404. ``get_project_id`` checks
    the gateway HMAC over the identity tuple, admin flag included, in
    strict mode.

    Returns:
        - ready=true: Download is available
        - ready=false: Task still running (include status)
        - With blocking=true: Polls until ready or timeout
    """

    from .jobs import get_optional_job_store as get_jobs_store

    job_store = get_jobs_store()
    if not job_store:
        raise_typed(
            PlatformError.files(
                "auth_unavailable",
                "Job status is unavailable; download readiness cannot be determined",
            )
        )

    scope = (project_id, _header_bool(x_verified_is_admin))
    if blocking and timeout > 0:
        return await _poll_job_until_ready(job_store, job_id, timeout, scope)

    return _nonblocking_job_status(job_store, job_id, scope)


def _head_or_404(s3_client: Any, bucket: str, key: str) -> dict[str, Any]:
    try:
        return dict(s3_client.head_object(Bucket=bucket, Key=key))
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            raise_typed(
                PlatformError.files("not_found", f"File not found: {key}"), cause=e
            )
        logger.error("S3 error getting file metadata: %s", e)
        raise_typed(
            PlatformError.files("metadata_failed", "Failed to get file metadata"),
            cause=e,
        )


def _metadata_from_head(bucket: str, key: str, head: dict[str, Any]) -> FileMetadata:
    modified = head.get("LastModified", datetime.now(timezone.utc))
    return FileMetadata(
        key=key,
        bucket=bucket,
        size=head.get("ContentLength", 0),
        content_type=head.get("ContentType"),
        last_modified=modified.isoformat() + "Z",
        etag=_unquoted(head.get("ETag")) or "",
        metadata=head.get("Metadata", {}),
    )


def _raw_key_metadata(
    request: Request,
    bucket: str,
    key: str,
    project_id: str | None,
    x_user_id: str | None,
) -> FileMetadata:
    """``bucket/key`` as the bucket holds it (no project re-namespacing) in a
    bucket the caller owns or is shared, with its provenance at the live
    ETag (ADR-115 D-4). One HEAD, one SELECT."""
    _require_owned_bucket(bucket, x_user_id)
    object_key = _raw_key(key)
    s3_client = bucket_store(bucket, project_id, get_s3_config()).get_client()
    meta = _metadata_from_head(
        bucket, object_key, _head_or_404(s3_client, bucket, object_key)
    )
    pool = getattr(request.app.state, "umrs_db_pool", None)
    found = lookup_many_best_effort(pool, [(bucket, object_key, meta.etag or "")])
    return meta.model_copy(update={"provenance": found[(bucket, object_key)].as_dict()})


@router.get(
    "/metadata/{key:path}",
    response_model=FileMetadata,
    summary="Raw-key metadata and provenance in an owned or shared bucket",
    description=(
        "ADR-115 D-4: the key exactly as the bucket holds it (``runs/<id>/x.mp4`` "
        "in an ``-output`` bucket), never re-namespaced into the project; the "
        "bucket must be yours or shared with you (ADR-080). Returns ContentType, "
        "ETag, size, user metadata and the provenance row at that ETag."
    ),
)
async def get_raw_key_metadata(
    request: Request,
    key: str,
    bucket: str = Query(..., description="A bucket you own or that is shared with you"),
    project_id: str = Depends(get_project_id),
    x_user_id: str | None = Header(None),
) -> FileMetadata:
    return await asyncio.to_thread(
        _raw_key_metadata, request, bucket, key, project_id, x_user_id
    )


# Declared after /download/{path:path}: a download of a key ending in
# "/metadata" stays a download.
@router.get(
    # ``:path``: every key /upload writes has a slash (``uploads/<id>_name``);
    # a plain ``{file_id}`` never matched one, so no uploaded file's metadata
    # could be read (404 from the router, encoded or not; cycle-3, 2026-10-22).
    "/{file_id:path}/metadata",
    response_model=FileMetadata,
    summary="Get file metadata",
    description="Get metadata for a file by its ID (key).",
)
async def get_file_metadata(
    request: Request,
    file_id: str,
    bucket: str | None = None,
    project_id: str = Depends(get_project_id),
    config: S3Config = Depends(get_project_s3_config),
    x_user_id: str | None = Header(None),
) -> FileMetadata:
    """Get file metadata. A ``bucket`` the caller owns or is shared holds
    raw keys (ADR-079 layout): read there as the raw-key route does, so
    ``runs/<id>/x.mp4?bucket=<own>-output`` is that object, not a
    re-namespaced ``<project>/runs/...`` 404 (ADR-115 D-4, MB-S2b)."""
    if bucket and bucket not in _namespaced_buckets(config):
        return await asyncio.to_thread(
            _raw_key_metadata, request, bucket, file_id, project_id, x_user_id
        )
    key = validate_key(file_id, project_id, warn_on_rename=True)
    bucket_name = _namespace_bucket(bucket, config, x_user_id)
    head = _head_or_404(config.get_client(), bucket_name, key)
    return _metadata_from_head(bucket_name, key, head)
