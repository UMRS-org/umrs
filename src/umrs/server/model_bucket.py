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
import re
from collections.abc import Callable, Mapping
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
#: The bytes a registration reads itself, in the files whose recorded SHA-256
#: it cannot take (``_recorded_sha256``). It runs inside the request.
MAX_READ_BYTES = 64 * 1024 * 1024
#: Rows of ``object_provenance`` whose SHA-256 the server computed itself.
_HASHED_STATES = ("verified", "pending")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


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
    local_sha256: Any = None,
) -> ModelRef | None:
    """*folder* with the state of its files now, when *script* runs from it.

    Every registration of a script model calls this (HTTPS and ZeroMQ), so a
    run uses exactly the files that were there. *client_of* gives the client
    of the store that holds the folder; *user_id* is the person who registers;
    *pool* the database of provenance rows (default: the one of this process);
    *local_sha256* what the client sent with a local folder (``sent_sha256``).
    """
    if folder is None or script is None or folder.ref_type is not ModelRefType.S3_REF:
        return folder
    sent = sent_sha256(local_sha256)
    reader = FolderReader(client_of(folder), user_id, pool, sent)
    state = read_folder_state(reader, folder, script.file)
    return dataclasses.replace(folder, folder_state=state)


def sent_sha256(raw: Any) -> dict[str, str] | None:
    """The ``local_sha256`` of a request: the SHA-256 that the client computed
    for each file of the local folder it sent, by name in the folder. A
    request for a folder without a local copy sends none: None. Raises
    ValueError."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or len(raw) > DEFAULT_CAPS.max_in_objects:
        raise ValueError(
            f"local_sha256 must map at most {DEFAULT_CAPS.max_in_objects} file "
            "names to their SHA-256"
        )
    if not all(_is_sha256(value) for value in raw.values()):
        raise ValueError("local_sha256 must give each SHA-256 as 64 hex digits")
    return dict(raw)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


@dataclasses.dataclass(frozen=True)
class FolderReader:
    """Where registration reads a folder: the store, the person who registers,
    the database of provenance rows (None: the one of this process) and the
    SHA-256 their client sent for the files of their local copy, by name
    (None: the request has no local copy)."""

    s3_client: Any
    user_id: str | None
    pool: Any = None
    sent: Mapping[str, str] | None = None


def read_folder_state(reader: FolderReader, folder: ModelRef, file: str) -> FolderState:
    """The SHA-256 of every file of the model *folder*; *file* is its script.

    Registration records the result, so a run uses exactly these files. The
    SHA-256 the upload route recorded is taken as it is when the person who
    registers sent those bytes (``_recorded_sha256``; the step checks the
    contents anyway); the other files are read, at most ``MAX_READ_BYTES``.
    When the client sent the SHA-256 of a local copy, the folder must hold
    exactly those files with exactly those contents (``_check_local_copy``).
    Raises ValueError when the folder cannot be run.
    """
    place = f"s3://{folder.bucket}/{folder.key}"
    listed = _listed(reader.s3_client, folder)
    _check_runnable(listed, file, place)
    if reader.sent is not None:
        _check_names_sent(reader.sent, listed, place)
    digests = _recorded_sha256(reader, listed)
    unread = {name: row for name, row in listed.items() if name not in digests}
    _check_read_size(unread, place, reader.sent is not None)
    digests |= {name: _sha256(reader.s3_client, row) for name, row in unread.items()}
    if reader.sent is not None:
        _check_local_copy(reader.sent, digests, place)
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
    """The SHA-256 the server recorded for the listed version of each file,
    by name: one query. A file without one is missing from the answer.

    A row names a version by its ETag, the MD5 of the bytes, and the first
    row of a version stays. Another writer of the bucket could upload other
    bytes with the same MD5 and size first; the row of that upload must not
    name what the model runs. So a row counts only when the person who
    registers uploaded it, or when their client computed the same SHA-256
    for the file of their local copy: then they hold those very bytes. The
    other files are read instead.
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
        version = (versions[name], row.size)
        if _hashed_upload(known, version) and _sent_by(known, reader, name):
            recorded[name] = known.sha256
    return recorded


def _hashed_upload(known: ObjectProvenance | None, version: tuple[str, int]) -> bool:
    """*known* is a SHA-256 the server computed for *version* (ETag, size)."""
    if known is None or not known.sha256:
        return False
    return known.sha256_state in _HASHED_STATES and (known.etag, known.size) == version


def _sent_by(known: ObjectProvenance, reader: FolderReader, name: str) -> bool:
    """The person who registers uploaded *known*, or holds its bytes: their
    client sent its SHA-256 for the file *name* of their local copy."""
    if known.uploader == reader.user_id:
        return True
    return reader.sent is not None and known.sha256 == reader.sent.get(name)


#: What helps when the folder is not the local copy the client sent.
_NOT_YOUR_COPY = (
    "Another writer of the bucket can have changed the folder after your "
    "upload. Register again, or send the folder to a bucket that only you "
    "write to: `umrs model register --from <folder> --bucket <bucket>` (in "
    "Python: bucket=...)"
)


def _check_names_sent(
    sent: Mapping[str, str], listed: dict[str, StagedObject], place: str
) -> None:
    """Refuse a folder whose files are not those of the local copy: a file
    the registrant does not have would be staged next to the script and
    could be imported in place of a module of Python."""
    extra = sorted(set(listed) - set(sent))
    if extra:
        raise ValueError(
            f"the model folder {place} holds files that are not in your local "
            f"copy: {', '.join(extra)}. Delete them from the folder, or send "
            "the folder to a bucket that only you write to: `umrs model "
            "register --from <folder> --bucket <bucket>` (in Python: bucket=...)"
        )
    missing = sorted(set(sent) - set(listed))
    if missing:
        raise ValueError(
            f"the model folder {place} lacks files of your local copy: "
            f"{', '.join(missing)}. {_NOT_YOUR_COPY}"
        )


def _check_local_copy(
    sent: Mapping[str, str], digests: Mapping[str, str], place: str
) -> None:
    """Refuse a folder file whose SHA-256 (read, or taken from a row) is not
    the one the client sent for its local copy."""
    changed = sorted(
        name for name, digest in digests.items() if sent.get(name) != digest
    )
    if changed:
        raise ValueError(
            f"the contents of {', '.join(changed)} in {place} are not those of "
            f"your local copy. {_NOT_YOUR_COPY}"
        )


#: What helps when a registration would read too much, by whether the client
#: sent the SHA-256 of a local copy.
_READ_ADVICE = {
    False: "Register from a local copy of the folder: `umrs model register "
    "--from <folder>` (in Python: Session.register_model) sends the SHA-256 of "
    "each file, and uploads the files the server does not hold",
    True: "The SHA-256 recorded for these files is not the one of your files: "
    "another writer of the bucket can have sent other contents under these "
    "names first. Send the folder to a bucket that only you write to: "
    "`umrs model register --from <folder> --bucket <bucket>` (in Python: "
    "bucket=...)",
}


def _check_read_size(unread: dict[str, StagedObject], place: str, sent: bool) -> None:
    size = sum(row.size for row in unread.values())
    if size <= MAX_READ_BYTES:
        return
    largest = max(unread, key=lambda name: unread[name].size)
    raise ValueError(
        f"the server has no SHA-256 it can take for {len(unread)} files of {place} "
        f"({size} bytes, largest {largest}), and reads at most "
        f"{MAX_READ_BYTES} bytes during a registration. {_READ_ADVICE[sent]}"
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
