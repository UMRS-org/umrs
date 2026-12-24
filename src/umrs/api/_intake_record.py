"""The intake upload record (wave I-1 of the alpha plan, 2026-12-20).

``POST /umrs/uploads/manifests`` takes the body the clients send (r4
``FilesClient.create_multipart_upload``, r4-web ``uploadDurableFile``;
ADR-115 D-5): ``bucket``, a raw ``key``, ``size``, ``sha256_declared``,
``client_relpath``, ``root_label``, ``client_mtime``, an optional
``batch_id``, and optionally ``part_size``, ``content_type``, ``mode``
(ADR-128 D-2) and ``origin`` (ADR-131 D-4; :class:`UploadOrigin` shows the
wire shape). Before anything is stored:

* the bucket must be one the caller owns or is shared (ADR-079/080), else 403;
  server-only and create-only prefixes are refused as for a presigned write;
* the bucket's store must resolve (ADR-115 D-3; an unreadable binding is 503);
* an ``origin`` has known keys only, a ``lane`` of ``client`` or ``server``
  and a ``remote_path`` that is a path on the source, else 422 (wave S-2);
  ``lane: server`` is the transfer worker's alone and is refused from every
  caller until that worker has an identity (403
  ``intake.server_lane_refused``, wave S-4);
  it never enters de-duplication (``already_present``, resume), which keys
  on the declared SHA-256 and size: a repeated create resumes the open
  record and keeps that record's origin;
* the transfer mode must be one the site allows (``data_transfer``), else
  409 ``intake.transfer_mode_not_allowed``; relay is the default;
* when provenance already holds a ``verified`` row of the same bucket, key,
  size and SHA-256, the answer is ``already_present`` and no manifest is made;
* the declared size is reserved in the disk ledger (decision A6): a create
  over quota is refused with ``quota.disk_bytes_exceeded``.

The record is owned by the creating user: only they read, list, write or
abort it; an admin may read it. Abort releases the reservation. Parts
(wave I-2, ``_intake_parts``), completion and verification (I-3,
``_intake_complete``, ``_intake_verify``) and lookup (I-4, ``_intake_lookup``)
are not here.
"""

from __future__ import annotations

import contextlib
import logging
import re
import uuid
from typing import Any, Literal

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from umrs.data_catalog.intake_uploads import (
    STATUS_ABORTED,
    STATUS_EXPIRED,
    STATUS_UPLOADING,
    IntakeUploadManifest,
)
from umrs.data_catalog.provenance import ObjectProvenance, lookup_many_best_effort
from umrs.knowledge.access_scope import CallerScope, project_writable
from umrs.orchestrator.site_config import get_site_config
from umrs.shared.storage.s3_config import S3Config

from . import files as files_api
from .disk_ledger import DiskLedger
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

MIB = 1 << 20
#: ADR-115 D-5: a relay part is at most 64 MiB; the clients default to it.
MAX_PART_SIZE = 64 * MIB
DEFAULT_PART_SIZE = MAX_PART_SIZE
#: S3 multipart: every part but the last is at least 5 MiB.
MIN_PART_SIZE = 5 * MIB
MAX_PARTS = 10000
DEFAULT_MODE = "relay"

#: The fields the record form needs; the legacy form needs the other two.
RECORD_FIELDS = ("bucket", "key", "size", "sha256_declared")
LEGACY_FIELDS = ("target_key", "expected_parts")


#: ``origin.kind``: an adapter kind name (``webdav``), lower case.
ORIGIN_KIND_PATTERN = r"^[a-z][a-z0-9_-]*$"
#: ``origin.source_id``: the source record's id; no spaces, no slashes.
ORIGIN_SOURCE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]*$"
#: A leading ``name:`` (a drive letter ``C:`` or a URL scheme ``file:``).
_SCHEME_OR_DRIVE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _has_control(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def remote_path_problem(value: str) -> str | None:
    """Why *value* is not a remote path, else None. A remote path is the
    file's POSIX path on its source (``/projects/cam-a/clip.mp4``, or
    relative to the source root): never a local path (``C:\\``, ``~/``),
    a URL, a ``.``/``..`` segment or a control character."""
    segments = value.split("/")
    checks = (
        (_has_control(value), "contains a control character"),
        ("\\" in value, "contains a backslash; a remote path uses '/'"),
        (value.startswith("~"), "is a local home path"),
        (bool(_SCHEME_OR_DRIVE.match(value)), "is a drive or URL, not a path"),
        (any(s in (".", "..") for s in segments), "has a '.' or '..' segment"),
    )
    return next((f"remote_path {why}" for failed, why in checks if failed), None)


class UploadOrigin(BaseModel):
    """Where the bytes came from (ADR-131 D-4), kept on the record and
    written into the object's provenance (``source_kind = source_import``,
    ``source_ref``) at completion. Known keys only, bounded strings::

        "origin": {
          "kind": "webdav",                    # required, adapter kind
          "source_id": "nc-lab",               # optional, the source's id
          "lane": "client",                    # "client" (default) | "server"
          "remote_path": "/cam-a/clip.mp4",    # required, path on the source
          "remote_version": "5f1e2a7c",        # optional, ETag or mtime
          "remote_checksum": "SHA256:ab12..."  # optional, the remote's checksum
        }
    """

    model_config = ConfigDict(extra="forbid")

    kind: str = Field(..., min_length=1, max_length=64, pattern=ORIGIN_KIND_PATTERN)
    source_id: str | None = Field(
        default=None, min_length=1, max_length=128, pattern=ORIGIN_SOURCE_ID_PATTERN
    )
    lane: Literal["client", "server"] = "client"
    remote_path: str = Field(..., min_length=1, max_length=1024)
    remote_version: str | None = Field(default=None, min_length=1, max_length=256)
    remote_checksum: str | None = Field(default=None, min_length=1, max_length=256)

    @field_validator("remote_path")
    @classmethod
    def _a_remote_path(cls, value: str) -> str:
        problem = remote_path_problem(value)
        if problem:
            raise ValueError(problem)
        return value

    @field_validator("remote_version", "remote_checksum")
    @classmethod
    def _printable(cls, value: str | None) -> str | None:
        if value is not None and _has_control(value):
            raise ValueError("contains a control character")
        return value


class RecordFields(BaseModel):
    """The create body the clients send (ADR-115 D-5)."""

    bucket: str | None = Field(default=None, min_length=3, max_length=63)
    key: str | None = Field(default=None, min_length=1, max_length=1024)
    size: int | None = Field(default=None, ge=0)
    sha256_declared: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    part_size: int | None = Field(default=None, ge=1, le=MAX_PART_SIZE)
    content_type: str | None = Field(default=None, max_length=255)
    client_relpath: str | None = Field(default=None, max_length=1024)
    root_label: str | None = Field(default=None, min_length=1, max_length=64)
    client_mtime: float | None = None
    batch_id: str | None = Field(default=None, min_length=1, max_length=128)
    mode: Literal["relay", "direct"] | None = None
    origin: UploadOrigin | None = None


def _given(body: Any, names: tuple[str, ...]) -> int:
    return sum(1 for name in names if getattr(body, name) is not None)


def check_form(body: Any) -> str:
    """``"record"`` or ``"legacy"``; ValueError (422) for a mix or a gap."""
    given = (_given(body, RECORD_FIELDS), _given(body, LEGACY_FIELDS))
    if given == (len(RECORD_FIELDS), 0):
        return "record"
    if given == (0, len(LEGACY_FIELDS)):
        return "legacy"
    raise ValueError(
        "send bucket, key, size and sha256_declared (the upload record), "
        "or the legacy target_key and expected_parts, not a mix"
    )


# -- checks ------------------------------------------------------------------


def _bad_request(message: str) -> None:
    raise_typed(PlatformError.intake("bad_request", message))


def plan_parts(size: int, requested: int | None) -> tuple[int, int]:
    """``(part_size, expected_parts)``: 64 MiB by default, at most 64 MiB,
    at least 5 MiB unless the upload is one part, at most 10000 parts."""
    part_size = requested or DEFAULT_PART_SIZE
    parts = max(1, -(-size // part_size))
    if parts > 1 and part_size < MIN_PART_SIZE:
        _bad_request(
            f"part_size {part_size} is below {MIN_PART_SIZE} bytes; only a "
            "single-part upload may use a smaller part"
        )
    if parts > MAX_PARTS:
        _bad_request(
            f"size {size} needs {parts} parts; at most {MAX_PARTS} are allowed"
        )
    return part_size, parts


def require_mode(requested: str | None) -> str:
    """The transfer mode, when the site allows it (ADR-128 D-2): refused by
    name, never switched to another mode."""
    mode = requested or DEFAULT_MODE
    transfer = get_site_config().data_transfer
    if not transfer.allows(mode):
        raise_typed(
            PlatformError.intake(
                "transfer_mode_not_allowed",
                {
                    "error": "transfer_mode_not_allowed",
                    "mode": mode,
                    "modes_allowed": list(transfer.modes_allowed),
                    "message": f"this site does not allow {mode!r} transfers",
                },
            )
        )
    return mode


def require_origin_lane(origin: UploadOrigin | None, caller: CallerScope) -> None:
    """``origin.lane`` is a statement about who fetched the bytes (ADR-131
    D-6). ``client`` is what any caller may say of its own upload.
    ``server`` says the site's transfer worker fetched them with a stored
    credential: only that worker may say it. No caller identity names the
    worker yet (a signed tuple names a user, a project and the admin flag),
    so ``server`` is refused from every caller, an admin included."""
    if origin is None or origin.lane != "server":
        return
    logger.warning(
        "upload origin lane 'server' refused for user=%s", caller.user_id or "-"
    )
    raise_typed(
        PlatformError.intake(
            "server_lane_refused",
            {
                "error": "server_lane_refused",
                "lane": "server",
                "message": "origin.lane 'server' is the site transfer worker's "
                "alone; an upload a client makes says 'client'",
            },
        )
    )


def require_user(caller: CallerScope) -> str:
    """The record's owner: a verified user, never a bare project."""
    if not caller.user_id:
        raise_typed(
            PlatformError.intake("forbidden", "an upload record needs a verified user")
        )
    return caller.user_id


def validate_target(
    bucket: str, key: str, user_id: str, project_id: str | None, default: S3Config
) -> str:
    """The raw key in *bucket*, when the caller may write it there (403
    otherwise) and the bucket's store resolves (503 otherwise)."""
    files_api._require_owned_bucket(bucket, user_id)
    raw_key = files_api._raw_key(key)
    if files_api._client_write_rule(bucket, raw_key):
        raise_typed(
            PlatformError.files(
                "prefix_write_denied",
                f"{raw_key!r} in {bucket!r} is create-only: save it through "
                "POST /umrs/files/upload, never through an intake upload",
            )
        )
    files_api.bucket_store(bucket, project_id, default)
    return raw_key


# -- already present -----------------------------------------------------------


def present_row(
    pool: Any, bucket: str, key: str, sha256: str, size: int
) -> ObjectProvenance | None:
    """The newest provenance row of ``bucket/key`` when it is ``verified``
    with this SHA-256 and size; None otherwise (also with no database)."""
    if pool is None:
        return None
    row = lookup_many_best_effort(pool, [(bucket, key, "")]).get((bucket, key))
    if row is None or row.sha256_state != "verified":
        return None
    return row if (row.sha256, row.size) == (sha256, size) else None


def already_present(row: ObjectProvenance) -> dict[str, Any]:
    """The create answer for bytes the store already holds: no manifest."""
    return {
        "status": "already_present",
        "already_present": True,
        "bucket": row.bucket,
        "key": row.key,
        "etag": row.etag,
        "size": row.size,
        "sha256": row.sha256,
        "sha256_state": row.sha256_state,
    }


# -- the disk-ledger reservation (decision A6) ---------------------------------


def _on_ledger(pool: Any, work: Any) -> Any:
    """``work(DiskLedger)`` on a pooled connection. A quota refusal passes
    through; any other failure is 503 ``quota.unavailable`` (fail closed:
    no reservation, no upload)."""
    conn = pool.getconn()
    try:
        return work(DiskLedger(conn))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 — never upload without the ledger
        with contextlib.suppress(Exception):
            conn.rollback()
        raise_typed(
            PlatformError.quota("unavailable", "the disk ledger is not reachable"),
            cause=exc,
        )
    finally:
        pool.putconn(conn)


def reserve(pool: Any, manifest: IntakeUploadManifest) -> None:
    """Reserve the declared size for *manifest* (no database: no ledger)."""
    if pool is None:
        return
    size = int(manifest.size_declared or 0)
    _on_ledger(
        pool,
        lambda ledger: ledger.reserve(
            manifest.owner, reservation_id=manifest.manifest_id, byte_size=size
        ),
    )
    manifest.reserved_bytes = size


def release(pool: Any, manifest: IntakeUploadManifest) -> int:
    """Release *manifest*'s reservation; the bytes released."""
    if pool is None or not manifest.reserved_bytes:
        manifest.reserved_bytes = 0
        return 0
    released = _on_ledger(pool, lambda ledger: ledger.release(manifest.manifest_id))
    manifest.reserved_bytes = 0
    return int(released)


def store_reserved(store: Any, pool: Any, manifest: IntakeUploadManifest) -> None:
    """Persist *manifest*; a failed write gives its reservation back."""
    try:
        store.create(manifest)
    except Exception:
        with contextlib.suppress(Exception):
            release(pool, manifest)
        raise


# -- the record ------------------------------------------------------------------


def open_duplicate(
    store: Any, owner: str, bucket: str, key: str, body: RecordFields
) -> IntakeUploadManifest | None:
    """The caller's open record of the same object and bytes, if any: a
    repeated create resumes it instead of reserving the bytes twice."""
    for manifest in store.list(
        owner=owner, bucket=bucket, status=STATUS_UPLOADING, key_prefix=key, limit=20
    ):
        same = (manifest.target_key, manifest.sha256_declared, manifest.size_declared)
        if (
            same == (key, body.sha256_declared, body.size)
            and manifest.batch_id == body.batch_id
        ):
            return manifest
    return None


def build_record(
    body: RecordFields, *, owner: str, project_id: str, key: str, mode: str
) -> IntakeUploadManifest:
    """A new record (not yet stored, nothing reserved)."""
    part_size, parts = plan_parts(int(body.size or 0), body.part_size)
    return IntakeUploadManifest(
        manifest_id=f"ul-{uuid.uuid4().hex[:12]}",
        project_id=project_id,
        owner=owner,
        target_key=key,
        target_bucket=str(body.bucket),
        expected_parts=parts,
        size_declared=body.size,
        sha256_declared=str(body.sha256_declared),
        part_size=part_size,
        content_type=body.content_type,
        batch_id=body.batch_id,
        mode=mode,
        origin=body.origin.model_dump(exclude_none=True) if body.origin else None,
        client_relpath=body.client_relpath,
        root_label=body.root_label,
        client_mtime=body.client_mtime,
    )


def create_record(
    body: RecordFields,
    request: Request,
    *,
    caller: CallerScope,
    project_id: str,
    store: Any,
    default_store: S3Config,
) -> dict[str, Any]:
    """Create (or resume) one upload record; see the module doc."""
    owner = require_user(caller)
    require_origin_lane(body.origin, caller)
    bucket = str(body.bucket)
    key = validate_target(bucket, str(body.key), owner, project_id, default_store)
    mode = require_mode(body.mode)
    manifest = build_record(
        body, owner=owner, project_id=project_id, key=key, mode=mode
    )
    pool = getattr(request.app.state, "umrs_db_pool", None)
    row = present_row(pool, bucket, key, str(body.sha256_declared), int(body.size or 0))
    if row is not None:
        return already_present(row)
    existing = open_duplicate(store, owner, bucket, key, body)
    if existing is not None:
        return {"status": "ok", "manifest": existing.to_dict(), "resumed": True}
    reserve(pool, manifest)
    store_reserved(store, pool, manifest)
    logger.info(
        "Upload record created: id=%s owner=%s bucket=%s parts=%d reserved=%d",
        manifest.manifest_id,
        owner,
        bucket,
        manifest.expected_parts,
        manifest.reserved_bytes,
    )
    return {"status": "ok", "manifest": manifest.to_dict()}


# -- access and abort ------------------------------------------------------------


def may_access(
    manifest: IntakeUploadManifest, caller: CallerScope, *, write: bool
) -> bool:
    """A record is its owner's; an admin may read it. A legacy manifest
    keeps the project rule (H-1, 2026-10-17)."""
    if not manifest.is_record:
        return project_writable(manifest.project_id, caller)
    if caller.user_id and caller.user_id == manifest.owner:
        return True
    return caller.is_admin and not write


def abort(store: Any, pool: Any, manifest: IntakeUploadManifest) -> dict[str, Any]:
    """Abort an open upload and release its reservation (idempotent).

    Only an ``uploading`` record is aborted; an aborted or expired one answers
    as it is. A completed one (``verifying`` and after, wave I-3, or a legacy
    ``assembled``) is 409: its reservation belongs to the verification."""
    if manifest.status in (STATUS_ABORTED, STATUS_EXPIRED):
        return {
            "status": manifest.status,
            "manifest": manifest.to_dict(),
            "released_bytes": 0,
        }
    if manifest.status != STATUS_UPLOADING:
        raise_typed(
            PlatformError.intake(
                "conflict", f"a {manifest.status} upload cannot be aborted"
            )
        )
    released = release(pool, manifest)
    manifest.status = STATUS_ABORTED
    store.save(manifest)
    return {
        "status": STATUS_ABORTED,
        "manifest": manifest.to_dict(),
        "released_bytes": released,
    }


def list_owner(caller: CallerScope, requested: str | None) -> str:
    """Whose records a list shows: the caller's; an admin may name another."""
    if requested and caller.is_admin:
        return requested
    return require_user(caller)


__all__ = [
    "DEFAULT_PART_SIZE",
    "MAX_PART_SIZE",
    "MIN_PART_SIZE",
    "RecordFields",
    "UploadOrigin",
    "abort",
    "check_form",
    "create_record",
    "list_owner",
    "may_access",
    "plan_parts",
    "remote_path_problem",
    "require_mode",
    "require_origin_lane",
]
