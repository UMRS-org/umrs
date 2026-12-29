"""Bytes-to-central-ingest upload (WP-15, dual-corpus dwell).

Context: rag facade uploads used to proxy bytes to the DEPLOYED mini-rivault
RAG endpoint (endpoint corpus). The ADR-027/WP-15 target is the central
node-keyed corpus, and the gap's remaining leg was "upload facade →
knowledge_ingest ownership move". The owner decision (2026-09-11) is
**dual-corpus dwell**: old endpoint-corpus rows stay readable as long-
standing minted data; NEW uploads route into the central durable ingest
plane (this module).

Route shape: accept bytes → stage at
``knowledge-uploads/<project>/<uuid>/<basename>`` in the configured S3
bucket → submit a KNOWLEDGE_INGEST durable job with an ``s3_uri`` source
(native kind in the ingest source registry). Returns 202 + job_id.
Failure semantics: s3 staging or runtime unavailability = honest 503;
nothing is silently dual-written (a "both routes succeeded" mash was the
pre-dwell ambiguity this leg closes).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Request,
    UploadFile,
)
from fastapi import status as http_status

from umrs.data_catalog.provenance import HashedObject, hashed

from ..shared.storage.project_storage import (
    ProjectStorageUnavailable,
    project_s3_config,
)
from ..shared.storage.s3_config import S3Config, get_s3_config
from ._knowledge_mutation_guard import (
    enforce_graph_mutation_authorization,
)
from .files import _record_upload, get_project_id
from .governance import guard_ingest
from .knowledge_v2 import _resolve_ingest_target
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/knowledge", tags=["knowledge"])
logger = logging.getLogger(__name__)

_BUCKET_PREFIX = "knowledge-uploads"
_SAFE_BASENAME_MAX = 200


def _safe_basename(name: str) -> str:
    """Strip path components + cap length (uploaded name is caller-shaped)."""
    base = (name or "").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    base = base.replace("\x00", "").strip() or "upload.bin"
    return base[:_SAFE_BASENAME_MAX]


_KNOWLEDGE_UPLOAD_MAX_BYTES = 512 * 1024 * 1024


def _refuse_oversize_upload(size: int | None) -> None:
    """Typed 413 when a known upload size passes the knowledge upload cap."""
    if isinstance(size, int) and size > _KNOWLEDGE_UPLOAD_MAX_BYTES:
        raise_typed(
            PlatformError.knowledge2(
                "upload_too_large",
                f"Upload exceeds {_KNOWLEDGE_UPLOAD_MAX_BYTES // (1024 * 1024)} MiB limit",
            )
        )


class _UploadTooLarge(Exception):
    """The streamed part passed the cap (a part whose size was not known)."""


class _StagingReader:
    """File-like view boto3 stages the part through: sha256 and size as it
    streams, refused once the cap is passed. Only one chunk is held at a time."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.sha256 = hashlib.sha256()
        self.md5 = hashlib.md5(usedforsecurity=False)
        self.size = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._raw.read(size)
        self.size += len(chunk)
        if self.size > _KNOWLEDGE_UPLOAD_MAX_BYTES:
            raise _UploadTooLarge
        self.sha256.update(chunk)
        self.md5.update(chunk)
        return chunk


async def _stage_hashed_upload(
    file: UploadFile, *, bucket: str, staged_key: str, client: Any
) -> HashedObject:
    """Size-check and stream the part, returning its server-computed hashes.

    Venue faults are honest 503s and oversize uploads are 413s. The returned
    object carries the SHA-256 and byte size for the per-user disk ledger
    (ADR-051 D-3), plus the MD5 used to verify a single-part ETag. The part is
    streamed, never read whole: ``await file.read()`` held the upload in
    memory (cycle-3 N4: a 400 MiB /umrs/rag/upload, +412 MiB peak RSS).
    """
    # The part's size first: refusing only after read() held the whole
    # oversize body in memory (2026-10-21: a 700 MiB upload, +683 MiB RSS).
    _refuse_oversize_upload(getattr(file, "size", None))
    reader = _StagingReader(file.file)
    try:
        await asyncio.to_thread(
            client.upload_fileobj,
            reader,
            bucket,
            staged_key,
            ExtraArgs={"ContentType": file.content_type or "application/octet-stream"},
        )
    except _UploadTooLarge:
        _cleanup_staged_bytes(client=client, bucket=bucket, staged_key=staged_key)
        _refuse_oversize_upload(reader.size)
    except Exception as exc:  # venue fault: fail honest, never silent-fallback
        raise_typed(
            PlatformError.knowledge2("unavailable", f"S3 staging unavailable: {exc}"),
            cause=exc,
        )
    return hashed(
        bucket, staged_key, reader, file.content_type or "application/octet-stream"
    )


async def _stage_upload_bytes(
    file: UploadFile, *, bucket: str, staged_key: str, client: Any
) -> tuple[str, int]:
    """Compatibility wrapper for callers that need only SHA-256 and size."""
    stored = await _stage_hashed_upload(
        file, bucket=bucket, staged_key=staged_key, client=client
    )
    return stored.sha256, stored.size


def _cleanup_staged_bytes(*, client: Any, bucket: str, staged_key: str) -> None:
    """Best-effort delete of bytes staged for a refused upload.

    Never masks the typed quota refusal — a cleanup failure is logged and
    swallowed (the follow-up sweep still exists for catastrophic residue).
    """
    try:
        client.delete_object(Bucket=bucket, Key=staged_key)
    except Exception:  # noqa: BLE001 — never mask the typed quota refusal; sweep owns residue
        logger.warning("staged-bytes cleanup failed for refused upload: %s", staged_key)


def _erased_here(pool: Any, project_id: str, content_hash: str) -> bool:
    """Whether the project erased these bytes on request (ADR-118 D-6)."""
    from umrs.knowledge.redaction import ERASED_BYTES_SQL

    if pool is None:
        return False
    conn = pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(ERASED_BYTES_SQL, (project_id, content_hash))
            return cur.fetchone() is not None
    finally:
        pool.putconn(conn)


async def _refuse_erased(
    request: Request, project_id: str, content_hash: str, *, client: Any, bucket: str, key: str
) -> None:
    """409 for an erased document, and its staged bytes go. The ingest would
    refuse it too, but the uploader hears it at once."""
    from umrs.knowledge.redaction import ERASED

    pool = getattr(request.app.state, "umrs_db_pool", None)
    if await asyncio.to_thread(_erased_here, pool, project_id, content_hash):
        _cleanup_staged_bytes(client=client, bucket=bucket, staged_key=key)
        raise_typed(PlatformError.knowledge_guard("conflict", ERASED))


async def _submit_upload_ingest(
    *,
    bucket: str,
    staged_key: str,
    basename: str,
    content_type: str,
    proposal_id: str | None,
    project_id: str,
    target_graph_id: str,
    user_id: str = "",
    origin_actor: str = "user",
    provenance: dict[str, Any] | None = None,
    scope_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Submit the KNOWLEDGE_INGEST job against the staged key (503 on no runtime).

    ``origin_actor`` rides the spec to the understand chain (D-35, K1.1(a)):
    an agent upload, admitted only with an approved proposal, lands its
    graph rows ``proposed``, never ``established``. The actor is the
    ``x-r4-actor`` header, so this holds for clients that set it (K-12).
    """
    from umrs.jobs.models import JobType
    from umrs.server.durable_job_runtime import get_runtime

    runtime = get_runtime()
    if runtime is None:
        raise_typed(
            PlatformError.knowledge2(
                "unavailable",
                (
                    "UMRS durable job runtime not available "
                    "(staged object retained for operator cleanup)"
                ),
            )
        )
    spec: dict[str, Any] = {
        "sources": [
            {
                "kind": "s3_uri",
                "uri": f"s3://{bucket}/{staged_key}",
                "filename": basename,
                "content_type": content_type,
                # ADR-108 D-6: validated again where the artifact is stored.
                **({"provenance": provenance} if provenance else {}),
            }
        ],
        "allow_domains": [],
        "project_id": project_id,
        "graph_id": target_graph_id,
        "source": "knowledge_upload",
        "origin_actor": origin_actor,
        **(scope_fields or {}),
    }
    if proposal_id:
        spec["proposal_id"] = proposal_id
    try:
        # The uploader owns the job (and its chained understand/embed jobs):
        # an ownerless job is invisible to `r4 job list` and 403 on describe.
        job_id = await runtime.submit_job_sync(
            job_type=JobType.KNOWLEDGE_INGEST,
            project_id=project_id,
            spec=spec,
            user_id=user_id,
        )
    except Exception as exc:
        raise_typed(
            PlatformError.knowledge2("failure", f"Ingest submit failed: {exc}"),
            cause=exc,
        )
    logger.info(
        "knowledge upload staged → ingest queued: %s (key=%s graph=%s)",
        job_id,
        staged_key,
        target_graph_id,
    )
    return {
        "status": "queued",
        "job_id": job_id,
        "job_type": JobType.KNOWLEDGE_INGEST.value,
        "s3_key": staged_key,
        "graph_id": target_graph_id,
        "dwell_contract": "central-write/endpoint-read-only",
    }


def _upload_s3_config(project_id: str) -> S3Config:
    """Select the request project's store, refusing an unreadable binding."""
    try:
        bound = project_s3_config(project_id)
    except ProjectStorageUnavailable as exc:
        logger.warning("project storage binding unavailable for %s", project_id)
        raise_typed(
            PlatformError.knowledge2("unavailable", "S3 storage unavailable"),
            cause=exc,
        )
    return bound if bound is not None else get_s3_config()


@router.post("/upload", status_code=http_status.HTTP_202_ACCEPTED)
async def knowledge_upload(
    request: Request,
    file: UploadFile = File(...),
    graph_id: str | None = None,
    provenance: str | None = Form(None),
    project_id: str = Depends(get_project_id),
) -> dict[str, Any]:
    """Stage bytes → central durable ingest (dual-corpus dwell contract).
    # auth: verified

    202 with the durable job id; the job writes knowledge_nodes/edges into
    the resolved graph (default: the project's default graph).
    """
    # 1. Identity + filename sanity.
    if not (file.filename or "").strip():
        raise_typed(PlatformError.knowledge2("bad_request", "Filename required"))

    user_id = request.headers.get("x-user-id", "")

    # 2. Ingest governance + mutation authority (same gates as /ingest).
    guard_ingest(
        project_id,
        "knowledge.upload",
        user_id=user_id,
        details={"filename": file.filename},
    )
    from umrs.api.knowledge_v2 import _ingest_scope, _scope_fields, _scoped_actor

    scope = _ingest_scope(request, project_id)  # ADR-108 D-3
    target_graph_id = _resolve_ingest_target(request, project_id, graph_id)
    enforce_graph_mutation_authorization(
        request,
        target_graph_id=target_graph_id,
        proposal_id=request.headers.get("x-proposal-id"),
    )

    # 3. Stage bytes → charge per-user disk ledger (ADR-051 D-3) → submit.
    config = _upload_s3_config(project_id)
    basename = _safe_basename(file.filename)
    staged_key = f"{_BUCKET_PREFIX}/{project_id}/{uuid4()}/{basename}"
    stored = await _stage_hashed_upload(
        file,
        bucket=config.bucket,
        staged_key=staged_key,
        client=config.get_client(),
    )
    content_hash, byte_size = stored.sha256, stored.size
    await _refuse_erased(
        request,
        project_id,
        content_hash,
        client=config.get_client(),
        bucket=config.bucket,
        key=staged_key,
    )
    # Disk budget: per-user, charged once per unique content hash, refusal
    # is typed quota.disk_bytes_exceeded. Staged bytes are cleaned up on
    # refusal — otherwise an attacker could inflate shared S3 storage by
    # deliberately exceeding their own quota (follow-up closed 2026-09-15).
    if user_id:
        from umrs.api.disk_ledger import DiskLedger

        pool = getattr(request.app.state, "umrs_db_pool", None)
        if pool is not None:
            conn = pool.getconn()
            try:
                DiskLedger(conn).charge(
                    user_id, content_hash=content_hash, byte_size=byte_size
                )
            except Exception:
                _cleanup_staged_bytes(
                    client=config.get_client(), bucket=config.bucket, staged_key=staged_key
                )
                raise
            finally:
                pool.putconn(conn)
    try:
        _record_upload(
            request,
            config.get_client(),
            stored,
            project_id,
            user_id,
        )
    except Exception:  # provenance is best-effort, never an upload refusal
        logger.warning("knowledge upload provenance failed for %s", staged_key, exc_info=True)
    return await _submit_upload_ingest(
        bucket=config.bucket,
        staged_key=staged_key,
        basename=basename,
        content_type=file.content_type or "application/octet-stream",
        proposal_id=request.headers.get("x-proposal-id"),
        project_id=project_id,
        target_graph_id=target_graph_id,
        user_id=user_id,
        origin_actor=_scoped_actor(request, scope),
        provenance=_form_provenance(provenance),
        scope_fields=_scope_fields(scope),
    )


def _form_provenance(raw: str | None) -> dict[str, Any] | None:
    """The upload's ``provenance`` form field (JSON), bounded; None when
    absent or malformed (never a refused upload)."""
    import json

    from umrs.knowledge.client_provenance import clean_provenance

    if not isinstance(raw, str) or not raw:
        return None  # absent, or a framework default object (plain call)
    try:
        return clean_provenance(json.loads(raw))
    except ValueError:
        return None
