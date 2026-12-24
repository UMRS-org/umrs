"""Relay parts of an intake upload record (wave I-2 of the alpha plan, 2026-12-20).

``PUT /umrs/uploads/manifests/{id}/parts/{n}`` with the header
``X-Part-SHA256`` (r4 ``FilesClient.upload_part``, r4-web
``uploadMissingParts``; ADR-115 D-5, ADR-128 D-2 relay mode): the raw body
streams through UMRS into a native S3 multipart upload in the record's own
bucket, through the store that bucket resolves to (ADR-115 D-3), never
``config.bucket``.

* Only the record's owner sends parts, and only while it is ``uploading``.
* Part ``n`` is 1..``expected_parts``. A part larger than the record's part
  size (at most 64 MiB) is 413 ``intake.part_too_large``; every part but the
  last must be exactly the part size, and the last must bring the total to
  the declared size, else 400 ``intake.part_size_mismatch``.
* UMRS hashes the bytes as they arrive; a digest that differs from
  ``X-Part-SHA256`` is 400 ``intake.part_sha256_mismatch``. A refused part
  reaches neither S3 nor the record.
* The record keeps, per part, the ETag S3 returned (never one a client
  claims), the size and the SHA-256.
* Sending a received part again with the same SHA-256 is answered 200 with no
  second upload; with another SHA-256 it is 409.

The S3 multipart upload is created with the first part, not at create: a
record that never sends a byte (a refused create, a client that stops, an
``already_present`` answer) leaves nothing open in the store, and create stays
a database-only step. Its id is set on the record once
(``claim_upload_id``); a loser of a race aborts its own upload.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import tempfile
import threading
import time
import weakref
from typing import IO, Any, NoReturn

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import Request
from starlette.concurrency import run_in_threadpool

from umrs.data_catalog.intake_uploads import (
    STATUS_UPLOADING,
    IntakeUploadManifest,
)
from umrs.shared.storage.s3_config import S3Config

from . import files as files_api
from ._intake_record import MAX_PART_SIZE
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
#: A part this small stays in memory while it is spooled; larger ones go to disk.
_SPOOL_IN_MEMORY = 8 << 20
#: Parts received at once per process (each holds at most one 64 MiB spool).
_PART_SLOTS_ENV = "UMRS_INTAKE_PART_CONCURRENCY"
_DEFAULT_PART_SLOTS = 4
_slots_by_loop: weakref.WeakKeyDictionary[Any, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)
#: Striped locks: one part number of one record is received by one thread at a
#: time in this process, so a repeated send never races its own upload_part.
_PART_LOCKS = tuple(threading.Lock() for _ in range(64))


def _part_slots() -> asyncio.Semaphore:
    """The process's part-upload semaphore for the running event loop."""
    loop = asyncio.get_running_loop()
    slots = _slots_by_loop.get(loop)
    if slots is None:
        count = max(1, int(os.getenv(_PART_SLOTS_ENV, str(_DEFAULT_PART_SLOTS))))
        slots = _slots_by_loop.setdefault(loop, asyncio.Semaphore(count))
    return slots


def _part_lock(manifest_id: str, part_no: int) -> threading.Lock:
    return _PART_LOCKS[hash((manifest_id, part_no)) % len(_PART_LOCKS)]


def _refuse(name: str, message: Any) -> NoReturn:
    raise_typed(PlatformError.intake(name, message))


# -- checks before any byte is read -------------------------------------------------


def require_open_record(manifest: IntakeUploadManifest) -> None:
    """409 unless *manifest* is an upload record that still takes parts."""
    if not manifest.is_record:
        _refuse(
            "conflict",
            "a legacy manifest takes no relay parts; create an upload record "
            "(bucket, key, size, sha256_declared)",
        )
    if manifest.status != STATUS_UPLOADING:
        _refuse("conflict", f"the upload is {manifest.status}; it takes no parts")


def require_client_lane(manifest: IntakeUploadManifest) -> None:
    """409 for the transfer worker's record: its bytes come from the source
    alone, so its owner may watch or abort it, never send a part or complete
    it (provenance says the server fetched them)."""
    if manifest.is_server_lane:
        _refuse(
            "conflict",
            "the site's transfer worker is importing this file; it takes no "
            "parts from a client",
        )


def part_sha256(header: str | None) -> str:
    """The part's declared SHA-256 (64 lowercase hex), else 400."""
    value = (header or "").strip().lower()
    if not _SHA256_RE.fullmatch(value):
        _refuse("bad_request", "X-Part-SHA256 must be 64 hex characters")
    return value


def part_target_size(manifest: IntakeUploadManifest, part_no: int) -> int:
    """The size part *part_no* must have: the part size, or the rest."""
    if not 1 <= part_no <= manifest.expected_parts:
        _refuse(
            "bad_request",
            f"part {part_no} is outside 1..{manifest.expected_parts}",
        )
    part_size = int(manifest.part_size or MAX_PART_SIZE)
    if part_no < manifest.expected_parts:
        return part_size
    return int(manifest.size_declared or 0) - part_size * (manifest.expected_parts - 1)


def received_part(
    manifest: IntakeUploadManifest, part_no: int, sha256: str
) -> dict[str, Any] | None:
    """The recorded part when it holds these bytes (a repeated send), None
    when the part is not received yet; 409 when it holds other bytes."""
    detail = manifest.parts_detail.get(str(part_no))
    if detail is None:
        return None
    if detail.get("sha256") != sha256:
        raise_typed(
            PlatformError.intake(
                "conflict",
                {
                    "error": "part_already_received",
                    "part": part_no,
                    "message": f"part {part_no} was received with another SHA-256",
                },
            )
        )
    return detail


def part_limit(manifest: IntakeUploadManifest) -> int:
    return min(int(manifest.part_size or MAX_PART_SIZE), MAX_PART_SIZE)


def _too_large(limit: int) -> NoReturn:
    _refuse("part_too_large", f"a part of this upload is at most {limit} bytes")


def check_declared_length(request: Request, limit: int) -> None:
    """413 before reading when Content-Length already says too much."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        _too_large(limit)


# -- receiving the bytes ------------------------------------------------------------------


async def spool_body(request: Request, sink: IO[bytes], limit: int) -> tuple[int, str]:
    """Copy the request body into *sink*, hashing it; ``(size, sha256)``.

    Stops with 413 at the first byte past *limit*.
    """
    digest = hashlib.sha256()
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            _too_large(limit)
        digest.update(chunk)
        sink.write(chunk)
    return size, digest.hexdigest()


def verify_part(size: int, digest: str, expected_size: int, sha256: str) -> None:
    """400 when the part has the wrong size or does not hash to *sha256*."""
    if size != expected_size:
        raise_typed(
            PlatformError.intake(
                "part_size_mismatch",
                {
                    "error": "part_size_mismatch",
                    "expected_bytes": expected_size,
                    "received_bytes": size,
                    "message": f"this part must be {expected_size} bytes, got {size}",
                },
            )
        )
    if digest != sha256:
        _refuse(
            "part_sha256_mismatch",
            "the part's bytes do not hash to its X-Part-SHA256 header",
        )


# -- the object store -------------------------------------------------------------------


def _store_error(exc: Exception) -> str:
    if isinstance(exc, ClientError):
        return str(exc.response.get("Error", {}).get("Code") or "")
    return ""


def _store_unavailable(what: str, exc: Exception) -> NoReturn:
    raise_typed(
        PlatformError.intake("store_unavailable", f"the object store did not {what}"),
        cause=exc,
    )


def store_client(manifest: IntakeUploadManifest, default: S3Config) -> Any:
    """The S3 client of the record's bucket (ADR-115 D-3), as at create."""
    config = files_api.bucket_store(
        manifest.target_bucket, manifest.project_id, default
    )
    return config.get_client()


def _start_upload(client: Any, manifest: IntakeUploadManifest) -> str:
    extra: dict[str, Any] = {"Metadata": {"upload_manifest_id": manifest.manifest_id}}
    if manifest.content_type:
        extra["ContentType"] = manifest.content_type
    try:
        created = client.create_multipart_upload(
            Bucket=manifest.target_bucket, Key=manifest.target_key, **extra
        )
    except (ClientError, BotoCoreError) as exc:
        _store_unavailable("start the multipart upload", exc)
    return str(created["UploadId"])


def _abort_quietly(client: Any, manifest: IntakeUploadManifest, upload_id: str) -> None:
    try:
        client.abort_multipart_upload(
            Bucket=manifest.target_bucket, Key=manifest.target_key, UploadId=upload_id
        )
    except (ClientError, BotoCoreError):  # the store's lifecycle sweeps it
        logger.warning(
            "could not abort S3 upload %s of %s", upload_id, manifest.manifest_id
        )


def multipart_upload_id(store: Any, manifest: IntakeUploadManifest, client: Any) -> str:
    """The record's S3 multipart upload, created on the first part."""
    if manifest.s3_upload_id:
        return manifest.s3_upload_id
    created = _start_upload(client, manifest)
    held = store.claim_upload_id(manifest.manifest_id, created)
    if held != created:
        _abort_quietly(client, manifest, created)
    if held is None:
        _refuse("conflict", "the upload stopped taking parts")
    manifest.s3_upload_id = held
    return str(held)


def _send_part(
    client: Any,
    manifest: IntakeUploadManifest,
    upload_id: str,
    part_no: int,
    spool: IO[bytes],
    size: int,
) -> str:
    """``upload_part`` from the spool; the ETag S3 returned."""
    spool.seek(0)
    try:
        sent = client.upload_part(
            Bucket=manifest.target_bucket,
            Key=manifest.target_key,
            UploadId=upload_id,
            PartNumber=part_no,
            Body=spool,
            ContentLength=size,
        )
    except (ClientError, BotoCoreError) as exc:
        if _store_error(exc) == "NoSuchUpload":
            _refuse("conflict", "the upload was aborted")
        _store_unavailable("take the part", exc)
    return str(sent.get("ETag") or "").strip('"')


# -- one part ---------------------------------------------------------------------------


def _current(store: Any, manifest_id: str) -> IntakeUploadManifest:
    manifest = store.get(manifest_id)
    if manifest is None:
        _refuse("not_found", f"Manifest '{manifest_id}' not found")
    require_open_record(manifest)
    return manifest


def store_part(
    store: Any,
    manifest_id: str,
    part_no: int,
    sha256: str,
    spool: IO[bytes],
    size: int,
    default: S3Config,
) -> tuple[dict[str, Any], bool]:
    """Upload one verified part and record it; ``(detail, repeated)``.

    Runs in a worker thread, under the part's lock: the record is read again
    there, so a repeated send that raced this one is answered from it. Two
    processes sending the same part at once are not serialized: S3 keeps the
    last body, the record the first ETag, and completion (wave I-3), which
    names each part by its recorded ETag, refuses the mismatch.
    """
    with _part_lock(manifest_id, part_no):
        manifest = _current(store, manifest_id)
        earlier = received_part(manifest, part_no, sha256)
        if earlier is not None:
            return earlier, True
        client = store_client(manifest, default)
        upload_id = multipart_upload_id(store, manifest, client)
        etag = _send_part(client, manifest, upload_id, part_no, spool, size)
        detail = {"etag": etag, "size_bytes": size, "sha256": sha256, "at": time.time()}
        if not store.record_part(manifest_id, part_no, detail):
            # Another process recorded the part, or the upload stopped.
            return received_part(
                _current(store, manifest_id), part_no, sha256
            ) or detail, True
        return detail, False


def part_answer(
    store: Any, manifest_id: str, part_no: int, detail: dict[str, Any], repeated: bool
) -> dict[str, Any]:
    """The PUT answer: the part as recorded and the resume state."""
    manifest = store.get(manifest_id)
    received = list(manifest.received_parts) if manifest else []
    missing = manifest.missing_parts() if manifest else []
    return {
        "status": "ok",
        "manifest_id": manifest_id,
        "part": part_no,
        "etag": detail.get("etag"),
        "size_bytes": detail.get("size_bytes"),
        "sha256": detail.get("sha256"),
        "already_received": repeated,
        "received_parts": received,
        "missing_parts": missing,
    }


async def receive_part(
    request: Request,
    manifest: IntakeUploadManifest,
    part_no: int,
    sha256_header: str | None,
    *,
    store: Any,
    default: S3Config,
) -> dict[str, Any]:
    """Check, spool, hash, upload and record one relay part (module doc).

    Per-part spooling, not whole-object assembly: ``upload_part`` needs a
    known length, so each part (at most 64 MiB) is copied to its own
    temporary file while it is hashed, sent to S3, and the file dropped.
    """
    require_open_record(manifest)
    require_client_lane(manifest)
    sha256 = part_sha256(sha256_header)
    expected = part_target_size(manifest, part_no)
    earlier = received_part(manifest, part_no, sha256)
    if earlier is not None:
        return await run_in_threadpool(
            part_answer, store, manifest.manifest_id, part_no, earlier, True
        )
    limit = part_limit(manifest)
    check_declared_length(request, limit)
    async with _part_slots():
        with tempfile.SpooledTemporaryFile(max_size=_SPOOL_IN_MEMORY) as spool:
            size, digest = await spool_body(request, spool, limit)
            verify_part(size, digest, expected, sha256)
            detail, repeated = await run_in_threadpool(
                store_part,
                store,
                manifest.manifest_id,
                part_no,
                sha256,
                spool,
                size,
                default,
            )
    return await run_in_threadpool(
        part_answer, store, manifest.manifest_id, part_no, detail, repeated
    )


# -- abort ----------------------------------------------------------------------------------


def abort_multipart(manifest: IntakeUploadManifest, default: S3Config) -> None:
    """Abort the record's S3 multipart upload, if it has one and is open.

    An upload S3 no longer knows counts as aborted; any other store failure is
    503 and leaves the record as it was, so the DELETE can be retried.
    """
    upload_id = manifest.s3_upload_id
    if not upload_id or manifest.status != STATUS_UPLOADING:
        return
    client = store_client(manifest, default)
    try:
        client.abort_multipart_upload(
            Bucket=manifest.target_bucket, Key=manifest.target_key, UploadId=upload_id
        )
    except (ClientError, BotoCoreError) as exc:
        if _store_error(exc) != "NoSuchUpload":
            _store_unavailable("abort the multipart upload", exc)


def abort_late_multipart(
    store: Any, manifest_id: str, aborted: str | None, default: S3Config
) -> None:
    """Abort an S3 upload a part started while the record was being aborted."""
    with contextlib.suppress(Exception):
        current = store.get(manifest_id)
        if current is not None and current.s3_upload_id not in (None, aborted):
            _abort_quietly(
                store_client(current, default), current, current.s3_upload_id
            )


__all__ = [
    "abort_late_multipart",
    "abort_multipart",
    "receive_part",
]
