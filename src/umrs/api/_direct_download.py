"""Direct transfer on the files routes (ADR-128 D-2): the policy gate and the
download capability.

A site's ``data_transfer`` setting names the transfer modes it allows;
without the setting, relay only. The routes that hand a caller a signed store
URL ask :func:`require_direct` first, so a relay-only site refuses by name
and never issues one. The relay (``/umrs/files/download``) is untouched and
always there.

A download capability is one presigned ``GET`` for exactly one object key,
with a bounded lifetime, signed for the host the site's clients use. It is a
bearer capability: it is never logged and never stored. That holds at
``DEBUG`` too, where the signing library would write the signed request and
its signature (:func:`unlogged_signing`).
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import boto3
from botocore.config import Config as BotoConfig
from pydantic import BaseModel, ConfigDict, Field

from umrs.orchestrator.site_config import get_site_config
from umrs.shared.storage import s3_config as site_store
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


def _is_site_store(store: S3Config) -> bool:
    """Whether *store* is the site's own object store.

    A project-bound store (ADR-077) is another store at another address, and
    so is anything that does not answer at the site store's endpoint with
    the site store's access key. Unknown reads as "not the site's".
    """
    from umrs.shared.storage.project_storage import ProjectS3Config

    if isinstance(store, ProjectS3Config) or getattr(store, "locator", None):
        return False
    site = site_store.get_s3_config()
    return bool(site.endpoint_url) and (store.endpoint_url, store.access_key) == (
        site.endpoint_url,
        site.access_key,
    )


def client_signing_endpoint(store: S3Config) -> str | None:
    """The store endpoint the site's clients use for *store*, or ``None``.

    It is ``data_transfer.client_endpoint`` of the site file, and only for
    the site's own store: that address does not name a project-bound store
    (ADR-077), so a bound project gets ``None`` and its clients relay.
    ``S3_PRESIGN_ENDPOINT`` is the address compute nodes use and
    ``S3_ENDPOINT_URL`` the server's own; a URL signed for either does not
    work for a client outside the site, so neither is ever a fallback.
    Nothing of the request reaches this function: no header, body field or
    registry row can choose the host a capability is signed for.
    """
    endpoint = get_site_config().data_transfer.client_endpoint
    if not endpoint or not _is_site_store(store):
        return None
    return endpoint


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
                    "message": "this site names no client address for this "
                    "object store; download through /umrs/files/download",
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


_signing: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "umrs_signing_a_capability", default=False
)


class _NoSigningRecords(logging.Filter):
    """Drop what the signing library writes while a capability is signed.

    At ``DEBUG`` it logs the canonical request and the signature: together
    they are the URL. Only records made inside :func:`unlogged_signing` are
    dropped; every other use of the library logs as before.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not _signing.get()


logging.getLogger("botocore.auth").addFilter(_NoSigningRecords())


@contextlib.contextmanager
def unlogged_signing() -> Iterator[None]:
    """Sign a bearer URL inside this: the signing library's log is silent."""
    token = _signing.set(True)
    try:
        yield
    finally:
        _signing.reset(token)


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
    with unlogged_signing():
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
    "unlogged_signing",
]
