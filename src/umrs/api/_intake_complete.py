"""Completing an intake upload record (wave I-3 of the alpha plan, 2026-12-20).

``POST /umrs/uploads/manifests/{id}/complete`` (r4
``FilesClient.complete_multipart_upload``, r4-web ``uploadDurableFile``;
ADR-115 D-5) on an upload record whose parts have all arrived:

1. ``complete_multipart_upload`` in the record's own bucket, each part named
   by the ETag S3 returned for it (kept by wave I-2). No temp-file assembly.
2. A ``pending`` provenance row for the new object version: ``local_upload``,
   or ``source_import`` with the origin and its lane in ``source_ref`` when
   the record carries an ADR-131 D-4 origin. The hash is left empty: only
   ``OBJECT_VERIFY`` attests the whole object. A row an earlier upload of the
   same bytes left at ``mismatch`` starts over.
3. An ``OBJECT_VERIFY`` job for the object with the declared SHA-256.
4. The record moves ``uploading`` -> ``verifying`` (a compare-and-set), and
   the answer is ``{"status": "verifying", ...}`` at once. The verdict is
   taken up by ``_intake_verify``.

Missing parts are 409 with their numbers. Completing again answers the
record's state (``verifying``, ``verified`` or ``mismatch``). Every step is
idempotent and the state move comes last, so a crash or a lost answer before
it leaves the record ``uploading`` and a repeated complete finishes it: S3
answers ``NoSuchUpload`` for an upload it already completed, and the object
then names this record in its metadata (``upload_manifest_id``, set at the
first part).

A ``mode: direct`` record (ADR-128 D-2, step A5d; ``_intake_direct``) holds no
client-confirmed parts: its parts went from the client to the store. For it
the server lists the parts the store holds, and refuses (409) before
completing when one is missing or the stored sizes do not sum to the
declared, reserved size.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, NoReturn

from botocore.exceptions import BotoCoreError, ClientError

from umrs.data_catalog.intake_uploads import (
    STATUS_MISMATCH,
    STATUS_UPLOADING,
    STATUS_VERIFIED,
    STATUS_VERIFYING,
    IntakeUploadManifest,
)
from umrs.data_catalog.provenance import (
    ObjectProvenance,
    content_type_for,
    record_best_effort,
    record_upload,
)
from umrs.shared.storage.s3_config import S3Config

from . import _intake_direct as direct
from . import _intake_parts as parts
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

#: The states a completed record is in; complete answers them as they are.
COMPLETED = (STATUS_VERIFYING, STATUS_VERIFIED, STATUS_MISMATCH)
#: S3 refusals that name the recorded parts (a part sent twice at once by two
#: processes: S3 kept one body, the record the other ETag).
_PART_REFUSALS = ("InvalidPart", "InvalidPartOrder", "EntityTooSmall")
#: Lane of an origin that names none: the bytes came through a client.
DEFAULT_LANE = "client"
#: The origin in ``source_ref`` (ADR-131 D-4): always these keys.
ORIGIN_KEYS = (
    "kind",
    "source_id",
    "lane",
    "remote_path",
    "remote_version",
    "remote_checksum",
)


def _refuse(message: Any) -> NoReturn:
    raise_typed(PlatformError.intake("conflict", message))


def answer(manifest: IntakeUploadManifest, **extra: Any) -> dict[str, Any]:
    """The complete answer: the record's state, never an object-store URL."""
    return {
        "status": manifest.status,
        "manifest_id": manifest.manifest_id,
        "bucket": manifest.target_bucket,
        "key": manifest.target_key,
        "etag": manifest.final_etag,
        "size_bytes": manifest.size_bytes,
        "sha256_declared": manifest.sha256_declared,
        "manifest": manifest.to_dict(),
        **extra,
    }


# -- checks --------------------------------------------------------------------------


def missing_parts(manifest: IntakeUploadManifest) -> list[int]:
    """Parts with no recorded S3 ETag."""
    return [
        n
        for n in range(1, manifest.expected_parts + 1)
        if not (manifest.parts_detail.get(str(n)) or {}).get("etag")
    ]


def require_completable(manifest: IntakeUploadManifest) -> None:
    """409 unless *manifest* is an ``uploading`` record holding every part.
    A direct record's parts are checked in the store instead
    (:func:`parts_of`); it only needs its multipart upload here."""
    if not manifest.is_record:
        _refuse(
            "a legacy manifest cannot be completed (its parts were presigned, "
            "a route removed in wave I-2); create an upload record"
        )
    if manifest.status != STATUS_UPLOADING:
        _refuse(f"the upload is {manifest.status}; it cannot be completed")
    if direct.is_direct(manifest) and manifest.s3_upload_id:
        return
    missing = missing_parts(manifest)
    if missing or not manifest.s3_upload_id:
        _refuse(
            {
                "error": "incomplete upload",
                "missing_parts": missing,
                "manifest_id": manifest.manifest_id,
            }
        )


# -- the object store ---------------------------------------------------------------------


def part_list(manifest: IntakeUploadManifest) -> list[dict[str, Any]]:
    """Each part by the ETag S3 returned for it (quoted, as S3 sent it)."""
    return [
        {"PartNumber": n, "ETag": f'"{manifest.parts_detail[str(n)]["etag"]}"'}
        for n in range(1, manifest.expected_parts + 1)
    ]


def parts_of(client: Any, manifest: IntakeUploadManifest) -> list[dict[str, Any]]:
    """The parts to complete: the recorded ones, or for a direct record the
    ones the store holds, checked (``_intake_direct.parts_to_complete``)."""
    if direct.is_direct(manifest):
        return direct.parts_to_complete(client, manifest)
    return part_list(manifest)


def object_of_record(client: Any, manifest: IntakeUploadManifest) -> str | None:
    """The ETag of the object at the record's key when this record's
    multipart upload made it (its metadata names the record); else None."""
    try:
        head = client.head_object(
            Bucket=manifest.target_bucket, Key=manifest.target_key
        )
    except (ClientError, BotoCoreError):
        return None
    if (head.get("Metadata") or {}).get("upload_manifest_id") != manifest.manifest_id:
        return None
    return str(head.get("ETag") or "").strip('"') or None


def drop_if_ours(client: Any, manifest: IntakeUploadManifest) -> bool:
    """Delete the object at the record's key when this record made it (a
    completion that lost to an abort or the TTL janitor)."""
    if object_of_record(client, manifest) is None:
        return False
    client.delete_object(Bucket=manifest.target_bucket, Key=manifest.target_key)
    return True


def _refused(client: Any, manifest: IntakeUploadManifest, exc: Exception) -> str:
    """The object's ETag when S3 completed the upload already, else a refusal."""
    code = parts._store_error(exc)
    if code == "NoSuchUpload":
        etag = object_of_record(client, manifest)
        if etag:
            return etag
        _refuse("the upload was aborted")
    if code in _PART_REFUSALS:
        _refuse(
            {
                "error": "parts_refused",
                "code": code,
                "message": "the object store refused the recorded parts; "
                "abort this upload and send it again",
            }
        )
    parts._store_unavailable("complete the multipart upload", exc)


def finish_multipart(client: Any, manifest: IntakeUploadManifest) -> str:
    """``complete_multipart_upload``; the new object's ETag (no quotes)."""
    try:
        done = client.complete_multipart_upload(
            Bucket=manifest.target_bucket,
            Key=manifest.target_key,
            UploadId=manifest.s3_upload_id,
            MultipartUpload={"Parts": parts_of(client, manifest)},
        )
    except (ClientError, BotoCoreError) as exc:
        return _refused(client, manifest, exc)
    etag = str(done.get("ETag") or "").strip('"') or object_of_record(client, manifest)
    if not etag:
        _refuse("the object store did not name the completed object")
    return etag


# -- provenance and the verify job -------------------------------------------------------


def source_of(manifest: IntakeUploadManifest) -> tuple[str, dict[str, Any]]:
    """``(source_kind, source_ref)``: ``source_import`` with every origin
    key (``ORIGIN_KEYS``, null when the origin left it out) and its lane
    when the record has an origin (ADR-131 D-4), else ``local_upload``."""
    ref: dict[str, Any] = {
        "intake_upload": manifest.manifest_id,
        "batch_id": manifest.batch_id,
        "client_relpath": manifest.client_relpath,
        "root_label": manifest.root_label,
    }
    if not manifest.origin:
        return "local_upload", ref
    origin = {key: manifest.origin.get(key) for key in ORIGIN_KEYS}
    origin["lane"] = origin["lane"] or DEFAULT_LANE
    return "source_import", {**ref, **origin}


def provenance_of(manifest: IntakeUploadManifest, etag: str) -> ObjectProvenance:
    """The ``pending`` row of the completed object version."""
    kind, ref = source_of(manifest)
    return ObjectProvenance(
        bucket=manifest.target_bucket,
        key=manifest.target_key,
        etag=etag,
        size=int(manifest.size_declared or 0),
        sha256=None,
        sha256_state="pending",
        content_type=manifest.content_type or content_type_for(manifest.target_key),
        source_kind=kind,
        source_ref=ref,
        uploader=manifest.owner,
        project_id=manifest.project_id,
    )


def job_store() -> Any:
    """The durable job store (test-patchable)."""
    from .jobs import get_job_store

    return get_job_store()


#: How often ``OBJECT_VERIFY`` is queued for one upload, the first included.
VERIFY_ROUNDS = 3


def verify_spec(
    manifest: IntakeUploadManifest, etag: str, again: int = 0
) -> dict[str, Any]:
    """The ``OBJECT_VERIFY`` spec; the record id, the ETag and the round
    (*again*, 0 at completion) make its idempotency key."""
    spec = {
        "bucket": manifest.target_bucket,
        "key": manifest.target_key,
        "sha256": manifest.sha256_declared,
        "etag": etag,
        "intake_upload": manifest.manifest_id,
    }
    return {**spec, "again": again} if again else spec


def _verify_key(manifest: IntakeUploadManifest, spec: dict[str, Any]) -> str:
    from umrs.jobs.models import JobType, compute_idempotency_key

    owner = manifest.owner or manifest.project_id
    return compute_idempotency_key(
        manifest.project_id, owner, JobType.OBJECT_VERIFY, spec
    )


def last_verify(manifest: IntakeUploadManifest) -> tuple[int, Any]:
    """The round and the job of the newest ``OBJECT_VERIFY`` of a completed
    upload; ``(0, None)`` when there is none."""
    store, found = job_store(), (0, None)
    for again in range(VERIFY_ROUNDS):
        spec = verify_spec(manifest, str(manifest.final_etag), again)
        job = store.get_job_by_idempotency_key(
            manifest.project_id, _verify_key(manifest, spec)
        )
        if job is None:
            break
        found = (again, job)
    return found


def verify_is_open(manifest: IntakeUploadManifest) -> bool:
    """A verify job of the completed upload has not ended."""
    from umrs.jobs.models import TERMINAL_JOB_STATUSES

    _again, job = last_verify(manifest)
    return job is not None and job.status not in TERMINAL_JOB_STATUSES


def enqueue_verify(manifest: IntakeUploadManifest, etag: str, again: int = 0) -> str:
    """Queue ``OBJECT_VERIFY`` once per completed upload and round; the job
    id."""
    from umrs.jobs.models import JobType, RestartPolicy
    from umrs.jobs.store import DuplicateJobError, InvalidTransitionError

    spec = verify_spec(manifest, etag, again)
    owner = manifest.owner or manifest.project_id
    store = job_store()
    try:
        job_id = store.create_job(
            project_id=manifest.project_id,
            user_id=owner,
            job_type=JobType.OBJECT_VERIFY,
            spec=spec,
            idempotency_key=_verify_key(manifest, spec),
            restart_policy=RestartPolicy.ON_CRASH,
        )
    except DuplicateJobError as exc:  # a repeated complete: the same job
        job_id = exc.existing_job_id
    with contextlib.suppress(InvalidTransitionError):  # queued already
        store.enqueue_job(job_id)
    return str(job_id)


def _queue_verify(manifest: IntakeUploadManifest, etag: str) -> str:
    """:func:`enqueue_verify`, 503 when the job store does not answer (the
    record stays ``uploading``; complete can be sent again)."""
    try:
        return enqueue_verify(manifest, etag)
    except Exception as exc:  # noqa: BLE001 — never verifying without a job
        raise_typed(
            PlatformError.intake(
                "store_unavailable", "the job store did not take the verify job"
            ),
            cause=exc,
        )


# -- complete ---------------------------------------------------------------------------


def _after_move(
    store: Any, client: Any, manifest: IntakeUploadManifest, moved: bool, job_id: str
) -> dict[str, Any]:
    """The answer once the record moved, or another complete moved it; an
    abort or the TTL janitor that won leaves no object behind."""
    current = store.get(manifest.manifest_id) or manifest
    if current.status in COMPLETED:
        return answer(current, verify_job_id=job_id, idempotent=not moved)
    with contextlib.suppress(ClientError, BotoCoreError):
        drop_if_ours(client, current)
    _refuse(f"the upload is {current.status}; it cannot be completed")


def complete_record(
    manifest: IntakeUploadManifest, *, store: Any, pool: Any, default: S3Config
) -> dict[str, Any]:
    """Complete one upload record (module doc); answers ``verifying``."""
    if manifest.status in COMPLETED:
        return answer(manifest, idempotent=True)
    require_completable(manifest)
    client = parts.store_client(manifest, default)
    etag = finish_multipart(client, manifest)
    record_best_effort(pool, provenance_of(manifest, etag), record_upload)
    job_id = _queue_verify(manifest, etag)
    moved = store.transition(
        manifest.manifest_id,
        STATUS_UPLOADING,
        status=STATUS_VERIFYING,
        final_etag=etag,
        size_bytes=int(manifest.size_declared or 0),
        assembled_at=time.time(),
    )
    logger.info(
        "Upload record completed: id=%s bucket=%s etag=%s verify_job=%s moved=%s",
        manifest.manifest_id,
        manifest.target_bucket,
        etag,
        job_id,
        moved,
    )
    return _after_move(store, client, manifest, moved, job_id)


__all__ = [
    "COMPLETED",
    "ORIGIN_KEYS",
    "answer",
    "complete_record",
    "drop_if_ours",
    "enqueue_verify",
    "last_verify",
    "missing_parts",
    "object_of_record",
    "part_list",
    "provenance_of",
    "source_of",
    "verify_is_open",
]
