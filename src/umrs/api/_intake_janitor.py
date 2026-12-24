"""The intake upload pass of the janitor (wave I-3 of the alpha plan, 2026-12-20).

One pass on every cycle of the existing orchestrator janitor
(``Janitor.add_periodic_pass``, wired at sidecar boot; no scheduler of its
own):

* **TTL.** A record still ``uploading`` with no activity (create or part) for
  ``UMRS_INTAKE_UPLOAD_TTL_HOURS`` (default 72) moves to ``expired`` (a
  compare-and-set, so a complete or an abort racing it wins or loses whole);
  then its S3 multipart upload is aborted (``NoSuchUpload`` counts as
  aborted; an object a racing complete made is deleted) and its reservation
  released. A record whose cleanup failed stays ``expired`` with bytes still
  reserved, and a later pass finishes it.
* **Lost reservations.** A reservation older than an hour without a record
  (the process stopped between the two writes) is deleted.
* **Verdicts.** ``verifying`` records are reconciled with their
  ``OBJECT_VERIFY`` verdict (``_intake_verify.reconcile``), the one looked at
  longest ago first, so records that wait do not keep the others from it.

Every step is idempotent, and the state lives in Postgres, so a restart
between any two of them is finished by the next pass.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from umrs.data_catalog.intake_uploads import (
    STATUS_EXPIRED,
    STATUS_UPLOADING,
    STATUS_VERIFYING,
    IntakeUploadManifest,
)
from umrs.shared.storage.s3_config import S3Config

from . import _intake_complete as complete
from . import _intake_parts as parts
from . import _intake_record as record
from . import _intake_verify as verify

logger = logging.getLogger(__name__)

TTL_ENV = "UMRS_INTAKE_UPLOAD_TTL_HOURS"
DEFAULT_TTL_HOURS = 72.0
#: Records one pass looks at per state.
BATCH = 100
#: The age at which a reservation must have its record.
RECORD_GRACE_S = 3600.0
PASS_NAME = "intake_uploads"


def ttl_seconds() -> float:
    """The idle time after which an open upload expires (a bad or
    non-positive value means the default)."""
    try:
        hours = float(os.getenv(TTL_ENV, str(DEFAULT_TTL_HOURS)))
    except ValueError:
        hours = DEFAULT_TTL_HOURS
    return (hours if hours > 0 else DEFAULT_TTL_HOURS) * 3600


def _safely(work: Callable[[IntakeUploadManifest], Any], manifest: Any) -> Any:
    """``work(manifest)``; a failure is logged, and one record never stops
    the pass."""
    try:
        return work(manifest)
    except Exception:  # the next pass tries again
        logger.warning(
            "intake janitor: %s not finished", manifest.manifest_id, exc_info=True
        )
        return None


def _to_the_back(store: Any, manifest: IntakeUploadManifest) -> None:
    """Touch a record this pass could not finish: ``stale`` names it last."""
    store.transition(
        manifest.manifest_id, manifest.status, error_note=manifest.error_note
    )


# -- TTL ----------------------------------------------------------------------------------


def abort_upload(client: Any, manifest: IntakeUploadManifest) -> bool:
    """Abort the record's S3 multipart upload; True when S3 no longer knew
    it (aborted or completed before). Another failure raises."""
    try:
        client.abort_multipart_upload(
            Bucket=manifest.target_bucket,
            Key=manifest.target_key,
            UploadId=manifest.s3_upload_id,
        )
    except (ClientError, BotoCoreError) as exc:
        if parts._store_error(exc) == "NoSuchUpload":
            return True
        raise
    return False


def clean_expired(
    store: Any, pool: Any, manifest: IntakeUploadManifest, default: S3Config
) -> bool:
    """Abort the S3 upload of an ``expired`` record, drop an object a racing
    complete made, release the reservation; True (a failure raises)."""
    if manifest.s3_upload_id:
        client = parts.store_client(manifest, default)
        if abort_upload(client, manifest):
            complete.drop_if_ours(client, manifest)
    record.release(pool, manifest)
    store.transition(manifest.manifest_id, STATUS_EXPIRED, reserved_bytes=0)
    return True


def expire_stale(store: Any, pool: Any, default: S3Config, now: float) -> int:
    """Expire the idle ``uploading`` records; how many expired."""
    expired = 0
    for manifest in store.stale(
        status=STATUS_UPLOADING, before=now - ttl_seconds(), limit=BATCH
    ):
        if not store.transition(
            manifest.manifest_id, STATUS_UPLOADING, status=STATUS_EXPIRED
        ):
            continue
        expired += 1
        logger.info("intake janitor: %s expired", manifest.manifest_id)
        _safely(lambda m: clean_expired(store, pool, m, default), manifest)
    return expired


def finish_expired(store: Any, pool: Any, default: S3Config, now: float) -> int:
    """Clean the ``expired`` records an earlier pass left with bytes reserved;
    how many were cleaned."""
    cleaned = 0
    for manifest in store.stale(
        status=STATUS_EXPIRED, before=now, limit=BATCH, min_reserved=1
    ):
        if _safely(lambda m: clean_expired(store, pool, m, default), manifest):
            cleaned += 1
        else:
            _safely(lambda m: _to_the_back(store, m), manifest)
    return cleaned


# -- verdicts -----------------------------------------------------------------------------


def reconcile_verifying(store: Any, pool: Any, default: S3Config, now: float) -> int:
    """Take up the verdicts of ``verifying`` records; how many finished."""
    finished = 0
    for manifest in store.stale(status=STATUS_VERIFYING, before=now, limit=BATCH):
        if _safely(lambda m: verify.reconcile(store, pool, m, default), manifest):
            finished += 1
        else:
            _safely(lambda m: _to_the_back(store, m), manifest)
    return finished


def run_pass(
    store: Any, pool: Any, default: S3Config, now: float | None = None
) -> dict[str, int]:
    """One janitor pass over the intake upload records and reservations."""
    now = time.time() if now is None else now
    counts = {
        "expired": expire_stale(store, pool, default, now),
        "expired_cleaned": finish_expired(store, pool, default, now),
        "verdicts": reconcile_verifying(store, pool, default, now),
        "reservations_dropped": store.drop_lost_reservations(now - RECORD_GRACE_S),
    }
    if any(counts.values()):
        logger.info("intake janitor: %s", counts)
    return counts


def wire_janitor(janitor: Any, pool_of: Callable[[], Any]) -> None:
    """Run :func:`run_pass` on every janitor cycle (sidecar boot). *pool_of*
    gives the app's database pool; the process provenance pool stands in."""

    def intake_pass() -> dict[str, int]:
        from umrs.data_catalog.provenance import provenance_pool

        from . import intake_uploads as routes

        pool = pool_of() or provenance_pool()
        return run_pass(routes._get_store(), pool, routes.get_s3_config())

    janitor.add_periodic_pass(PASS_NAME, intake_pass)


__all__ = [
    "DEFAULT_TTL_HOURS",
    "TTL_ENV",
    "clean_expired",
    "expire_stale",
    "finish_expired",
    "reconcile_verifying",
    "run_pass",
    "ttl_seconds",
    "wire_janitor",
]
