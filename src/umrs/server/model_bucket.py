"""The bucket folder of a science model entry (2026-12-18, plan step B2).

A request names the folder as ``{"type": "s3_ref", "bucket": "<bucket>",
"key": "<folder>/"}``, the form ``ModelRef`` stores and every model answer
shows. A run copies the folder in with ``stage_inputs.prefixes``, so the
bucket and the key follow the rules of that copy, and so does the question
who may read the bucket: ``bucket_owned_by``, asked for the caller. An
administrator gets no exception, because the copy knows none either.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
from collections.abc import Callable
from typing import Any

from botocore.exceptions import ClientError

from umrs.data_catalog.provenance import (
    ObjectProvenance,
    lookup_many_best_effort,
    provenance_pool,
)
from umrs.model_registry.models import FolderState, ModelRef, ModelRefType
from umrs.model_registry.script_contract import ModelScript, folder_prefix
from umrs.model_registry.store import BucketNotReadableError
from umrs.pipeline_sdk.staged_s3 import check_bucket_name, check_key_text, rows_sha256

from .step_executor import StepExecutionError
from .step_staging import (
    DEFAULT_CAPS,
    StagedObject,
    _check_totals,
    _list_prefix,
    bucket_owned_by,
    if_match,
)

_FIELDS = {"type", "bucket", "key"}
_BLOCK = 1024 * 1024
#: The bytes a registration reads itself, in the files whose SHA-256 the
#: server did not record when they were uploaded. It runs inside the request.
MAX_READ_BYTES = 64 * 1024 * 1024
#: Rows of ``object_provenance`` whose SHA-256 the server computed itself.
_HASHED_STATES = ("verified", "pending")


def _bucket_folder(raw: Any) -> ModelRef:
    """The folder *raw* names. Raises ValueError naming the defect."""
    if (
        not isinstance(raw, dict)
        or set(raw) != _FIELDS
        or raw["type"] != ModelRefType.S3_REF.value
    ):
        raise ValueError(
            'model_ref must be {"type": "s3_ref", "bucket": "<bucket>", '
            '"key": "<folder>/"}'
        )
    key = check_key_text(folder_prefix(raw["key"], "model_ref.key"))
    return ModelRef.s3(check_bucket_name(raw["bucket"]), key)


def check_folder_readable(model_ref: ModelRef | None, user_id: str) -> None:
    """Refuse a bucket *user_id* may not read; a missing one gets the same answer."""
    if model_ref is None or model_ref.ref_type is not ModelRefType.S3_REF:
        return
    if not bucket_owned_by(str(model_ref.bucket), user_id):
        raise BucketNotReadableError(user_id, str(model_ref.bucket))


def bucket_folder_or_none(raw: Any, user_id: str) -> ModelRef | None:
    """The checked ``model_ref`` of a request, or None when it has none."""
    if raw is None:
        return None
    model_ref = _bucket_folder(raw)
    check_folder_readable(model_ref, user_id)
    return model_ref


def with_folder_state(
    folder: ModelRef | None,
    script: ModelScript | None,
    client_of: Callable[[ModelRef], Any],
    *,
    user_id: str | None,
    pool: Any = None,
) -> ModelRef | None:
    """*folder* with the state of its files now, when *script* runs from it.

    Every registration of a script model calls this (HTTPS and ZeroMQ), so a
    run uses exactly the files that were there. *client_of* gives the client
    of the store that holds the folder; *user_id* is the person who registers;
    *pool* the database of provenance rows (default: the one of this process).
    """
    if folder is None or script is None or folder.ref_type is not ModelRefType.S3_REF:
        return folder
    reader = FolderReader(client_of(folder), user_id, pool)
    state = read_folder_state(reader, folder, script.file)
    return dataclasses.replace(folder, folder_state=state)


@dataclasses.dataclass(frozen=True)
class FolderReader:
    """Where registration reads a folder: the store, the person who registers
    and the database of provenance rows (None: the one of this process)."""

    s3_client: Any
    user_id: str | None
    pool: Any = None


def read_folder_state(reader: FolderReader, folder: ModelRef, file: str) -> FolderState:
    """The SHA-256 of every file of the model *folder*; *file* is its script.

    Registration records the result, so a run uses exactly these files. The
    SHA-256 the upload route recorded when the person who registers sent the
    file is taken as it is (the step checks the contents anyway); the other
    files are read, at most ``MAX_READ_BYTES``. Raises ValueError when the
    folder cannot be run.
    """
    place = f"s3://{folder.bucket}/{folder.key}"
    listed = _listed(reader.s3_client, folder)
    _check_runnable(listed, file, place)
    digests = _recorded_sha256(reader, listed)
    unread = {name: row for name, row in listed.items() if name not in digests}
    _check_read_size(unread, place)
    digests |= {name: _sha256(reader.s3_client, row) for name, row in unread.items()}
    return FolderState(
        script_sha256=digests[file],
        files_sha256=rows_sha256(
            (name, row.size, digests[name]) for name, row in listed.items()
        ),
        listing_sha256=_listing_sha256(listed),
    )


def _check_runnable(listed: dict[str, StagedObject], file: str, place: str) -> None:
    """Refuse a folder without the script *file*, or with compiled Python:
    Python could load it in place of a checked ``.py`` file."""
    if file not in listed:
        raise ValueError(f"the model folder {place} has no script {file!r}")
    compiled = sorted(name for name in listed if is_compiled_python(name))
    if compiled:
        raise ValueError(
            f"the model folder {place} holds compiled Python ({compiled[0]}). "
            "Delete such files (.pyc, __pycache__) and register again"
        )
    try:
        _check_totals(list(listed.values()), DEFAULT_CAPS)
    except StepExecutionError as exc:
        raise ValueError(exc.message) from exc


def _recorded_sha256(
    reader: FolderReader, listed: dict[str, StagedObject]
) -> dict[str, str]:
    """The SHA-256 the server recorded for the listed version of each file
    when the person who registers uploaded it, by name: one query. A file
    without one is missing from the answer.

    A row names a version by its ETag, the MD5 of the bytes, and the first
    row of a version stays. Another writer of the bucket could upload other
    bytes with the same MD5 and size first; the row of that upload must not
    name what the model runs, so the file is read instead.
    """
    if not reader.user_id:
        return {}
    versions = {name: row.etag.strip('"') for name, row in listed.items()}
    refs = [
        (row.bucket, row.key, versions[name])
        for name, row in listed.items()
        if versions[name]
    ]
    found = lookup_many_best_effort(reader.pool or provenance_pool(), refs)
    recorded = {}
    for name, row in listed.items():
        known = found.get((row.bucket, row.key))
        if _hashed_upload(known, reader.user_id, (versions[name], row.size)):
            recorded[name] = known.sha256
    return recorded


def _hashed_upload(
    known: ObjectProvenance | None, user_id: str, version: tuple[str, int]
) -> bool:
    """*known* is a SHA-256 the server computed for *version* (ETag, size)
    of a file that *user_id* uploaded."""
    if known is None or known.uploader != user_id or not known.sha256:
        return False
    return known.sha256_state in _HASHED_STATES and (known.etag, known.size) == version


def _check_read_size(unread: dict[str, StagedObject], place: str) -> None:
    size = sum(row.size for row in unread.values())
    if size <= MAX_READ_BYTES:
        return
    largest = max(unread, key=lambda name: unread[name].size)
    raise ValueError(
        f"the server has no SHA-256 of your upload for {len(unread)} files of {place} "
        f"({size} bytes, largest {largest}), and reads at most "
        f"{MAX_READ_BYTES} bytes during a registration. Upload the files "
        "through UMRS, for example with `umrs model register --from <folder>`: "
        "the upload records their SHA-256"
    )


def unchanged_folder_state(s3_client: Any, folder: ModelRef) -> FolderState:
    """The recorded state of *folder*, if the folder still holds those files.

    Only the listing is read: names, sizes and ETags. The step compares the
    contents. Raises ValueError, which asks to register the model again.
    """
    place = f"s3://{folder.bucket}/{folder.key}"
    again = "Register the model again to run the files that are there now"
    state = folder.folder_state
    if state is None:
        raise ValueError(f"the files of {place} were not recorded. {again}")
    if _listing_sha256(_listed(s3_client, folder)) != state.listing_sha256:
        raise ValueError(
            f"the model folder {place} changed after registration. {again}"
        )
    return state


def is_compiled_python(name: str) -> bool:
    """Python reads such a file in place of the source next to it."""
    return name.endswith(".pyc") or "__pycache__" in name.split("/")


def _listing_sha256(listed: dict[str, StagedObject]) -> str:
    return rows_sha256((name, row.size, row.etag) for name, row in listed.items())


def _listed(s3_client: Any, folder: ModelRef) -> dict[str, StagedObject]:
    """The files of *folder* by their name in it, as the run will list them."""
    prefix = str(folder.key)
    try:
        rows = _list_prefix(s3_client, str(folder.bucket), prefix, DEFAULT_CAPS)
    except StepExecutionError as exc:
        cause = exc.__cause__
        if cause is None or _is_missing(cause):
            raise ValueError(exc.message) from exc
        raise cause from None  # the store does not answer
    return {row.key[len(prefix) :]: row for row in rows}


def _is_missing(exc: BaseException) -> bool:
    return _error_code(exc) == "NoSuchBucket"


def _error_code(exc: BaseException) -> str:
    if not isinstance(exc, ClientError):
        return ""
    return str(exc.response.get("Error", {}).get("Code") or "")


def _sha256(s3_client: Any, row: StagedObject) -> str:
    """SHA-256 of the listed version of *row*; never more than its size."""
    changed = f"s3://{row.bucket}/{row.key} changed while it was read. Try again"
    try:
        stored = s3_client.get_object(Bucket=row.bucket, Key=row.key, **if_match(row))
    except ClientError as exc:
        if _error_code(exc) in ("PreconditionFailed", "412"):
            raise ValueError(changed) from exc
        raise
    digest, size = hashlib.sha256(), 0
    with contextlib.closing(stored["Body"]) as body:
        while block := body.read(min(_BLOCK, row.size + 1 - size)):
            digest.update(block)
            size += len(block)
            if size > row.size:
                break
    if size != row.size:
        raise ValueError(changed)
    return digest.hexdigest()
