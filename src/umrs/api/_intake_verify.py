"""The verdict on a completed intake upload (wave I-3 of the alpha plan, 2026-12-20).

``OBJECT_VERIFY`` (``umrs.jobs.object_verify``) re-reads the object and
records its verdict on the object version's provenance row, in Postgres.
:func:`reconcile` reads that verdict for one ``verifying`` record and
finishes it; the TTL janitor pass (``_intake_janitor``) runs it for every
``verifying`` record, and ``GET /manifests/{id}`` for the record it reads:

* ``verified`` with the declared SHA-256: the reservation is settled into a
  charge (decision A6: reserve at create, settle on success), the record's
  origin is kept on the verified provenance row (``keep_origin``), the normal
  ingest path runs (catalog stub, ``DATA_INGESTION``) and ``on: ingest``
  workflow triggers fire, except for a record with a ``batch_id`` (ADR-115
  D-6: the batch owns them); the record becomes ``verified``;
* ``mismatch``: the object version is deleted, the reservation released, the
  record becomes ``mismatch``; the provenance row stays ``mismatch``; nothing
  is ingested or triggered;
* no verdict, and the object is gone or a newer upload's: none can come, so
  the reservation is released and the record ends as ``aborted``;
* no verdict, and the verify job ended without one (failed or cancelled): it
  is queued again, ``VERIFY_ROUNDS`` times in all, then the object is deleted
  and the record ends as ``aborted``. While the owner has lost the account or
  the project the record waits: verifying it would start their ingest;
* no verdict yet (``pending``, or a verified row with another hash, which the
  queued verify turns into ``mismatch``): nothing.

A reconciler rather than a hook in the job: the verdict and the record are
both in Postgres, so a restart between them loses nothing, and the jobs layer
may not import the API (``.importlinter``). The state move is a
compare-and-set that comes last; settle and release are keyed on the
reservation, so a restart or a second process settles or releases once. The
ingest runs before the move: a repeat finds the ``DATA_INGESTION`` job of
this object version already there (its idempotency key), and
``trigger_post_upload_ingestion`` then ingests again but fires no trigger.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import PurePosixPath
from typing import Any

from botocore.exceptions import ClientError
from fastapi import HTTPException

from umrs.data_catalog.intake_uploads import (
    STATUS_ABORTED,
    STATUS_MISMATCH,
    STATUS_VERIFIED,
    STATUS_VERIFYING,
    IntakeUploadManifest,
)
from umrs.data_catalog.provenance import (
    adopt_legacy,
    lookup,
    made_by_another_upload,
    upload_verdict,
)
from umrs.shared.storage.s3_config import S3Config

from . import _intake_complete as complete
from . import _intake_parts as parts
from . import _intake_record as record
from .disk_ledger import DiskLedger

logger = logging.getLogger(__name__)

_ABSENT = frozenset({"404", "NoSuchKey", "NotFound"})
MISMATCH_NOTE = "the stored bytes do not hash to the declared SHA-256"


REPLACED_NOTE = "a newer upload replaced this object before it was verified"
DELETED_NOTE = "the object was deleted before it was verified"
UNVERIFIED_NOTE = "the server could not verify the object; send the file again"


def verdict(pool: Any, manifest: IntakeUploadManifest) -> str | None:
    """``verified``, ``mismatch`` or None (no verdict on this upload yet, no
    database). Another upload of the same bytes has the same row, and its
    verdict says nothing here (``provenance.upload_verdict``)."""
    if pool is None or not manifest.final_etag:
        return None
    conn = pool.getconn()
    try:
        row = lookup(
            conn, manifest.target_bucket, manifest.target_key, manifest.final_etag
        )
    finally:
        pool.putconn(conn)
    said = upload_verdict(row, manifest.manifest_id)
    if said == "mismatch":
        return STATUS_MISMATCH
    if said == "verified" and row.sha256 == manifest.sha256_declared:
        return STATUS_VERIFIED
    return None


# -- verified ---------------------------------------------------------------------------


def settle(pool: Any, manifest: IntakeUploadManifest) -> int:
    """Settle the reservation into a charge of the verified bytes; the bytes
    still reserved afterwards (0 once settled). A lowered limit does not
    refuse admitted bytes (``DiskLedger.settle``); a refusal here would come
    only from a typed error and keeps the reservation for the next pass."""
    if pool is None:
        return 0
    conn = pool.getconn()
    try:
        DiskLedger(conn).settle(
            manifest.owner,
            reservation_id=manifest.manifest_id,
            content_hash=manifest.sha256_declared,
            byte_size=int(manifest.size_bytes or manifest.size_declared or 0),
        )
    except HTTPException:
        logger.warning(
            "intake %s: the settle was refused; the reservation stays",
            manifest.manifest_id,
        )
        return int(manifest.reserved_bytes)
    except Exception:
        with contextlib.suppress(Exception):
            conn.rollback()
        raise
    finally:
        pool.putconn(conn)
    return 0


def ingest(manifest: IntakeUploadManifest) -> str | None:
    """The normal ingest path; per-file ``on: ingest`` triggers only when the
    record has no batch (ADR-115 D-6)."""
    from umrs.data_catalog import triggers

    return triggers.trigger_post_upload_ingestion(
        None,  # unused by the trigger; the ingestion job resolves the store
        manifest.target_bucket,
        s3_key=manifest.target_key,
        object_etag=str(manifest.final_etag),
        project_id=manifest.project_id,
        owner=manifest.owner or manifest.project_id,
        filename=PurePosixPath(manifest.target_key).name,
        dispatch_triggers=not manifest.batch_id,
    )


def keep_origin(pool: Any, manifest: IntakeUploadManifest) -> None:
    """The record's origin on the verified row (ADR-131 D-4, wave S-2).

    Completion writes it on the pending row, best effort; when that write
    was lost, ``OBJECT_VERIFY`` attested the object as ``legacy`` and this
    gives the row the record's ``source_kind`` and ``source_ref``
    (``source_import`` with the origin, else ``local_upload``). A row that
    has an origin keeps it (``provenance.adopt_legacy``); repeats are
    no-ops. Best effort like every other provenance write here: a database
    fault is logged and the verified upload still ingests (it runs after the
    settle, so raising would strand a verified record in ``verifying``)."""
    if pool is None or not manifest.final_etag:
        return
    row = complete.provenance_of(manifest, manifest.final_etag)
    conn = pool.getconn()
    try:
        adopt_legacy(conn, row)
        conn.commit()
    except Exception:
        with contextlib.suppress(Exception):
            conn.rollback()
        logger.warning(
            "intake %s: origin not kept on provenance",
            manifest.manifest_id,
            exc_info=True,
        )
    finally:
        pool.putconn(conn)


def on_verified(store: Any, pool: Any, manifest: IntakeUploadManifest) -> bool:
    """Settle, keep the origin, ingest, then ``verifying`` -> ``verified``."""
    kept = settle(pool, manifest)
    keep_origin(pool, manifest)
    ingest(manifest)
    return bool(
        store.transition(
            manifest.manifest_id,
            STATUS_VERIFYING,
            status=STATUS_VERIFIED,
            reserved_bytes=kept,
        )
    )


# -- mismatch ---------------------------------------------------------------------------


def stored(client: Any, manifest: IntakeUploadManifest) -> dict[str, Any] | None:
    """The HEAD answer for the record's key; None when no object is there.
    Any other store failure raises (the pass tries again)."""
    try:
        return client.head_object(
            Bucket=manifest.target_bucket, Key=manifest.target_key
        )
    except ClientError as exc:
        if parts._store_error(exc) in _ABSENT:
            return None
        raise


def why_gone(client: Any, manifest: IntakeUploadManifest) -> str | None:
    """Why the record's object is certainly not the stored one any more, else
    None (it is there, or the store did not name a version)."""
    head = stored(client, manifest)
    if head is None:
        return DELETED_NOTE
    live = str(head.get("ETag") or "").strip('"')
    if live and live != manifest.final_etag:
        return REPLACED_NOTE
    if made_by_another_upload(head, manifest.manifest_id):
        return REPLACED_NOTE
    return None


def drop_version(client: Any, manifest: IntakeUploadManifest) -> bool:
    """Delete the record's object version; a newer write at the key stays."""
    gone = why_gone(client, manifest)
    if gone:
        logger.warning(
            "intake %s: %s/%s not deleted: %s",
            manifest.manifest_id,
            manifest.target_bucket,
            manifest.target_key,
            gone,
        )
        return False
    client.delete_object(Bucket=manifest.target_bucket, Key=manifest.target_key)
    return True


def on_mismatch(
    store: Any, pool: Any, manifest: IntakeUploadManifest, default: S3Config
) -> bool:
    """Delete the object, release the reservation, then ``verifying`` ->
    ``mismatch``. No ingest and no trigger."""
    drop_version(parts.store_client(manifest, default), manifest)
    record.release(pool, manifest)
    return bool(
        store.transition(
            manifest.manifest_id,
            STATUS_VERIFYING,
            status=STATUS_MISMATCH,
            reserved_bytes=0,
            error_note=MISMATCH_NOTE,
        )
    )


def end_gone(
    store: Any, pool: Any, manifest: IntakeUploadManifest, default: S3Config
) -> str | None:
    """A record without a verdict whose object was deleted, or replaced by a
    newer write: no verdict can come any more, so release the reservation and
    end it. A newer object is not touched. None while the object is live."""
    note = why_gone(parts.store_client(manifest, default), manifest)
    return None if note is None else _abort(store, pool, manifest, note)


def _abort(store: Any, pool: Any, manifest: IntakeUploadManifest, note: str) -> str:
    record.release(pool, manifest)
    store.transition(
        manifest.manifest_id,
        STATUS_VERIFYING,
        status=STATUS_ABORTED,
        reserved_bytes=0,
        error_note=note,
    )
    return STATUS_ABORTED


# -- a verify job that ended without a verdict ---------------------------------------------


def _owner_lost(pool: Any, manifest: IntakeUploadManifest) -> bool:
    from umrs.admin.account_cascade import standing_now

    return bool(standing_now(manifest.owner, manifest.project_id, pool=pool))


def _next_round(manifest: IntakeUploadManifest) -> int | None:
    """The verify round to queue now; None while a job of one is open."""
    from umrs.jobs.models import TERMINAL_JOB_STATUSES, JobStatus

    again, job = complete.last_verify(manifest)
    if job is None or job.status == JobStatus.PLANNED:  # made, never queued
        return again
    return again + 1 if job.status in TERMINAL_JOB_STATUSES else None


def verify_again(
    store: Any, pool: Any, manifest: IntakeUploadManifest, default: S3Config
) -> str | None:
    """Queue the verify again when its job ended without a verdict; after the
    last round delete the object and end the record."""
    if pool is None:  # no verdict can be read
        return None
    again = _next_round(manifest)
    if again is None or verdict(pool, manifest) or _owner_lost(pool, manifest):
        return None
    if again < complete.VERIFY_ROUNDS:
        complete.enqueue_verify(manifest, str(manifest.final_etag), again)
        return None
    drop_version(parts.store_client(manifest, default), manifest)
    return _abort(store, pool, manifest, UNVERIFIED_NOTE)


# -- the reconciler ---------------------------------------------------------------------


def reconcile(
    store: Any, pool: Any, manifest: IntakeUploadManifest, default: S3Config
) -> str | None:
    """Finish one ``verifying`` record on its verdict; the state it reached
    (None while there is no verdict)."""
    if manifest.status != STATUS_VERIFYING:
        return None
    found = verdict(pool, manifest)
    if found == STATUS_VERIFIED:
        on_verified(store, pool, manifest)
    elif found == STATUS_MISMATCH:
        on_mismatch(store, pool, manifest, default)
    elif manifest.final_etag:
        return end_gone(store, pool, manifest, default) or verify_again(
            store, pool, manifest, default
        )
    return found


def reconcile_quietly(
    store: Any, pool: Any, manifest: IntakeUploadManifest, default: S3Config
) -> IntakeUploadManifest:
    """:func:`reconcile` for a read: the record as it is afterwards; a
    failure is logged and the janitor pass tries again."""
    try:
        reconcile(store, pool, manifest, default)
    except Exception:  # a read never fails on the reconciler
        logger.warning(
            "intake %s: verdict not taken up", manifest.manifest_id, exc_info=True
        )
    return store.get(manifest.manifest_id) or manifest


__all__ = [
    "DELETED_NOTE",
    "MISMATCH_NOTE",
    "UNVERIFIED_NOTE",
    "drop_version",
    "end_gone",
    "ingest",
    "keep_origin",
    "on_mismatch",
    "on_verified",
    "reconcile",
    "reconcile_quietly",
    "settle",
    "verdict",
    "verify_again",
]
