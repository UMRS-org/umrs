"""Direct transfer on the files routes (ADR-128 D-2): the policy gate and the
download capability.

A site's ``data_transfer`` setting names the transfer modes it allows;
without the setting, relay only. The routes that hand a caller a signed store
URL ask :func:`require_direct` first, so a relay-only site refuses by name
and never issues one. The relay (``/umrs/files/download``) is untouched and
always there.

A download capability is one presigned ``GET`` for exactly one object key,
with a bounded lifetime, signed for the host the site's clients use. It is a
bearer capability: it is never logged and never stored.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import boto3
from botocore.config import Config as BotoConfig
from pydantic import BaseModel, ConfigDict, Field

from umrs.shared.storage.s3_config import S3Config

from ._ranged_download import _head as head_or_404
from ._ranged_download import content_disposition, object_meta
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

DIRECT = "direct"
RELAY = "relay"
#: Lifetime of a download capability, in seconds: the default and the bounds.
DEFAULT_TTL_SEC = 300
MIN_TTL_SEC = 30
MAX_TTL_SEC = 900


class DownloadCapabilityRequest(BaseModel):
    """One object the caller may read through ``/umrs/files/download``."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., min_length=1, max_length=1024, description="Object key")
    bucket: str | None = Field(
        None, description="Bucket name (defaults to the project's bucket)"
    )
    ttl_sec: int | None = Field(
        None,
        ge=MIN_TTL_SEC,
        le=MAX_TTL_SEC,
        description=f"Lifetime in seconds ({MIN_TTL_SEC}-{MAX_TTL_SEC})",
    )


class DownloadCapabilityResponse(BaseModel):
    """A short-lived ``GET`` for one object, straight from the store."""

    mode: Literal["direct"] = DIRECT
    method: Literal["GET"] = "GET"
    url: str
    bucket: str
    key: str
    ttl_sec: int
    expires_at: str
    size: int | None = None
    etag: str | None = None


def require_direct() -> None:
    """Refuse by name unless the site allows direct transfer.

    The intake lane's own check (409 ``intake.transfer_mode_not_allowed``,
    with the modes the site does allow), so one rule decides for every route.
    """
    from ._intake_record import require_mode  # imports the files routes

    require_mode(DIRECT)


def client_signing_endpoint(store: S3Config) -> str | None:
    """The store endpoint the site's clients use for *store*, or ``None``.

    No site setting names that host yet. ``S3_PRESIGN_ENDPOINT`` is the
    address compute nodes use and ``S3_ENDPOINT_URL`` the server's own; a
    URL signed for either does not work for a client outside the site.
    Until a setting exists this answers ``None`` and the capability route
    refuses, so the client uses the relay.
    """
    return None


def _require_signing_endpoint(store: S3Config) -> str:
    endpoint = client_signing_endpoint(store)
    if not endpoint:
        raise_typed(
            PlatformError.files(
                "direct_not_configured",
                {
                    "error": "direct_not_configured",
                    "mode": DIRECT,
                    "use_mode": RELAY,
                    "message": "this site names no object store address for "
                    "clients; download through /umrs/files/download",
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
    )


def _unquoted(etag: Any) -> str | None:
    return etag.strip('"') or None if isinstance(etag, str) else None


def issue_download_capability(
    store: S3Config, bucket: str, key: str, ttl_sec: int | None
) -> DownloadCapabilityResponse:
    """Sign one ``GET`` of ``bucket/key`` for the client-facing address.

    The caller has already passed the relay's access check. A missing object
    is the relay's 404, and the store serves the object as an attachment, as
    the relay does.
    """
    endpoint = _require_signing_endpoint(store)
    head = dict(head_or_404(store.get_client(), bucket, key))
    ttl = min(max(ttl_sec or DEFAULT_TTL_SEC, MIN_TTL_SEC), MAX_TTL_SEC)
    url = _signing_client(store, endpoint).generate_presigned_url(
        ClientMethod="get_object",
        Params={
            "Bucket": bucket,
            "Key": key,
            "ResponseContentDisposition": content_disposition(
                object_meta(head, key), None
            ),
        },
        ExpiresIn=ttl,
        HttpMethod="GET",
    )
    expires = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(seconds=ttl)
    logger.info(
        "Issued a download capability", extra={"bucket": bucket, "ttl_sec": ttl}
    )
    return DownloadCapabilityResponse(
        url=url,
        bucket=bucket,
        key=key,
        ttl_sec=ttl,
        expires_at=expires.isoformat().replace("+00:00", "Z"),
        size=head.get("ContentLength"),
        etag=_unquoted(head.get("ETag")),
    )


__all__ = [
    "DEFAULT_TTL_SEC",
    "MAX_TTL_SEC",
    "MIN_TTL_SEC",
    "DownloadCapabilityRequest",
    "DownloadCapabilityResponse",
    "client_signing_endpoint",
    "issue_download_capability",
    "require_direct",
]
