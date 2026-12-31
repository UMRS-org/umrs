"""Direct-mode parts of an intake upload record (ADR-128 D-2, step A5d).

For a record created with ``mode: direct`` on a site that allows it,
``POST /umrs/uploads/manifests/{id}/parts/{n}/capability`` answers one
presigned ``UploadPart`` URL. The part's bytes then go from the client to the
object store; they do not pass through UMRS.

What the URL is bound to (all of it is in the signature):

* the record's bucket and key, and the client-facing address of the site file
  (``data_transfer.client_endpoint``): nothing of the request chooses a host;
* the S3 multipart upload UMRS created for this record (the client never
  creates, completes or aborts one);
* the part number, 1..``expected_parts``;
* the exact size of that part (a signed ``Content-Length``): the part size,
  or the rest for the last part;
* a lifetime of 30 to 900 seconds.

The client receives URLs only, never a store credential. A URL is a bearer
capability: it is never logged and never stored (:func:`unlogged_signing`).

A site without the address, and a project bound to its own store (ADR-077),
answer 409 ``files.direct_not_configured``: the client sends the parts
through the relay ``PUT`` instead, which a direct record also takes.

Completion stays the server's (``_intake_complete``). A direct part is not
confirmed by the client, so for a direct record the server asks the store
which parts it holds (:func:`parts_to_complete`): every part must be there,
none beyond the planned count, and the sizes the store reports must sum to
the declared (reserved) size, else the complete is refused before anything is
completed, queued or settled. ``OBJECT_VERIFY`` then decides ``verified``, as
for the relay.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, NoReturn

import boto3
from botocore.config import Config as BotoConfig
from pydantic import BaseModel, ConfigDict, Field

from umrs.data_catalog.intake_uploads import STATUS_UPLOADING, IntakeUploadManifest
from umrs.shared.storage.s3_config import S3Config

from . import _intake_parts as parts
from . import files as files_api
from ._direct_download import client_signing_endpoint, unlogged_signing
from ._intake_record import MAX_PARTS, require_mode
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

DIRECT = "direct"
RELAY = "relay"
#: Lifetime of a part capability, in seconds: the default and the bounds.
DEFAULT_TTL_SEC = 300
MIN_TTL_SEC = 30
MAX_TTL_SEC = 900
#: ``ListParts`` page size, and the pages an upload of ``MAX_PARTS`` can have.
_LIST_PAGE = 1000
_LIST_PAGES = MAX_PARTS // _LIST_PAGE + 1


class PartCapabilityRequest(BaseModel):
    """The optional body of the capability route: only a lifetime."""

    model_config = ConfigDict(extra="forbid")

    ttl_sec: int | None = Field(
        None,
        ge=MIN_TTL_SEC,
        le=MAX_TTL_SEC,
        description=f"Lifetime in seconds ({MIN_TTL_SEC}-{MAX_TTL_SEC})",
    )


def _refuse(message: Any) -> NoReturn:
    raise_typed(PlatformError.intake("conflict", message))


def is_direct(manifest: IntakeUploadManifest) -> bool:
    """The record was created with ``mode: direct``."""
    return manifest.mode == DIRECT


# -- the capability -----------------------------------------------------------------------


def require_direct_record(manifest: IntakeUploadManifest) -> None:
    """409 unless *manifest* is an open, client-lane, direct-mode record."""
    parts.require_open_record(manifest)
    parts.require_client_lane(manifest)
    if not is_direct(manifest):
        _refuse(
            {
                "error": "not_a_direct_upload",
                "mode": manifest.mode,
                "message": f"this upload was created with mode {manifest.mode!r}; "
                "send its parts through PUT .../parts/{n}",
            }
        )


def signing_endpoint(store: S3Config) -> str:
    """The client-facing address of *store*, else 409 (use the relay)."""
    endpoint = client_signing_endpoint(store)
    if not endpoint:
        raise_typed(
            PlatformError.files(
                "direct_not_configured",
                {
                    "error": "direct_not_configured",
                    "mode": DIRECT,
                    "use_mode": RELAY,
                    "message": "this site names no client address for this "
                    "object store; send the parts through PUT .../parts/{n}",
                },
            )
        )
    return endpoint


def _signing_client(store: S3Config, endpoint: str) -> Any:
    """A client that only signs: the store's own credentials and region,
    the client-facing address, path-style so the host is the address."""
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=store.access_key,
        aws_secret_access_key=store.secret_key,
        region_name=store.region,
        config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"}),
        verify=getattr(store, "verify", True),
    )


def sign_part(
    signer: Any,
    manifest: IntakeUploadManifest,
    upload_id: str,
    part_no: int,
    size: int,
    ttl: int,
) -> str:
    """One presigned ``UploadPart``: bucket, key, upload id, part number and
    ``Content-Length`` are signed. Never log the result."""
    with unlogged_signing():
        return str(
            signer.generate_presigned_url(
                ClientMethod="upload_part",
                Params={
                    "Bucket": manifest.target_bucket,
                    "Key": manifest.target_key,
                    "UploadId": upload_id,
                    "PartNumber": part_no,
                    "ContentLength": size,
                },
                ExpiresIn=ttl,
                HttpMethod="PUT",
            )
        )


def _still_open(store: Any, manifest: IntakeUploadManifest) -> None:
    """Touch the record (an upload whose parts go to the store shows no other
    activity to the TTL janitor); 409 when an abort or the janitor won."""
    if not store.transition(
        manifest.manifest_id, STATUS_UPLOADING, error_note=manifest.error_note
    ):
        _refuse("the upload stopped taking parts")


def issue_part_capability(
    manifest: IntakeUploadManifest,
    part_no: int,
    ttl_sec: int | None,
    *,
    store: Any,
    default: S3Config,
) -> dict[str, Any]:
    """The capability for part *part_no* of the caller's own direct record
    (module doc). Every refusal comes before the store is asked anything."""
    require_direct_record(manifest)
    require_mode(DIRECT)
    size = parts.part_target_size(manifest, part_no)
    config = files_api.bucket_store(
        manifest.target_bucket, manifest.project_id, default
    )
    endpoint = signing_endpoint(config)
    upload_id = parts.multipart_upload_id(store, manifest, config.get_client())
    ttl = min(max(ttl_sec or DEFAULT_TTL_SEC, MIN_TTL_SEC), MAX_TTL_SEC)
    signer = _signing_client(config, endpoint)
    url = sign_part(signer, manifest, upload_id, part_no, size, ttl)
    _still_open(store, manifest)
    expires = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(seconds=ttl)
    logger.info(
        "Issued a part capability",
        extra={"manifest_id": manifest.manifest_id, "part": part_no, "ttl_sec": ttl},
    )
    return {
        "status": "ok",
        "mode": DIRECT,
        "method": "PUT",
        "url": url,
        "headers": {"Content-Length": str(size)},
        "manifest_id": manifest.manifest_id,
        "part": part_no,
        "size_bytes": size,
        "ttl_sec": ttl,
        "expires_at": expires.isoformat().replace("+00:00", "Z"),
    }


# -- completion: what the store holds -------------------------------------------------


def stored_parts(client: Any, manifest: IntakeUploadManifest) -> dict[int, dict]:
    """The parts the store holds for the record's multipart upload, by
    number (``ListParts``, every page). A store error is the caller's."""
    found: dict[int, dict] = {}
    marker = 0
    for _ in range(_LIST_PAGES):
        page = client.list_parts(
            Bucket=manifest.target_bucket,
            Key=manifest.target_key,
            UploadId=manifest.s3_upload_id,
            PartNumberMarker=marker,
            MaxParts=_LIST_PAGE,
        )
        for part in page.get("Parts") or []:
            found[int(part["PartNumber"])] = part
        if not page.get("IsTruncated"):
            return found
        marker = int(page.get("NextPartNumberMarker") or max(found, default=0))
    _refuse("the object store lists more parts than an upload may have")


def _require_every_part(
    manifest: IntakeUploadManifest, stored: dict[int, dict]
) -> None:
    planned = range(1, manifest.expected_parts + 1)
    missing = [n for n in planned if not (stored.get(n) or {}).get("ETag")]
    if missing:
        _refuse(
            {
                "error": "incomplete upload",
                "missing_parts": missing,
                "manifest_id": manifest.manifest_id,
            }
        )
    beyond = sorted(n for n in stored if n not in planned)
    if beyond:
        _refuse(
            {
                "error": "unexpected_parts",
                "parts": beyond[:20],
                "message": "the object store holds parts beyond this upload's "
                "plan; abort this upload and send it again",
            }
        )


def _require_declared_size(
    manifest: IntakeUploadManifest, stored: dict[int, dict]
) -> None:
    """The sizes the store reports sum to the declared size, which is what
    was reserved; a part with no reported size counts as a mismatch."""
    declared = int(manifest.size_declared or 0)
    sizes = [part.get("Size") for part in stored.values()]
    total = sum(int(size) for size in sizes if size is not None)
    if total == declared and None not in sizes:
        return
    _refuse(
        {
            "error": "stored_size_mismatch",
            "declared_bytes": declared,
            "stored_bytes": total,
            "exceeds_reservation": total > declared,
            "message": f"the object store holds {total} bytes for this upload, "
            f"{declared} were declared and reserved; send the wrong part "
            "again, or abort this upload",
        }
    )


def parts_to_complete(
    client: Any, manifest: IntakeUploadManifest
) -> list[dict[str, Any]]:
    """The ``Parts`` of ``CompleteMultipartUpload`` for a direct record: each
    planned part by the ETag the store lists now. 409 when a part is missing,
    one is beyond the plan, or the stored sizes do not sum to the declared
    size. A part replaced after this listing has another ETag, and the store
    then refuses the completion."""
    stored = stored_parts(client, manifest)
    _require_every_part(manifest, stored)
    _require_declared_size(manifest, stored)
    return [
        {"PartNumber": n, "ETag": stored[n]["ETag"]}
        for n in range(1, manifest.expected_parts + 1)
    ]


__all__ = [
    "DEFAULT_TTL_SEC",
    "MAX_TTL_SEC",
    "MIN_TTL_SEC",
    "PartCapabilityRequest",
    "is_direct",
    "issue_part_capability",
    "parts_to_complete",
    "signing_endpoint",
    "stored_parts",
]
