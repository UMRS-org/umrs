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
) -> ModelRef | None:
    """*folder* with the state of its files now, when *script* runs from it.

    Every registration of a script model calls this (HTTPS and ZeroMQ), so a
    run uses exactly the files that were there. *client_of* gives the client
    of the store that holds the folder.
    """
    if folder is None or script is None or folder.ref_type is not ModelRefType.S3_REF:
        return folder
    state = read_folder_state(client_of(folder), folder, script.file)
    return dataclasses.replace(folder, folder_state=state)


def read_folder_state(s3_client: Any, folder: ModelRef, file: str) -> FolderState:
    """Read every file of the model *folder* once; *file* is its script.

    Registration records the result, so a run uses exactly these files. A
    folder with compiled Python is refused: Python could load it in place of
    a checked ``.py`` file. Raises ValueError when the folder cannot be run.
    """
    place = f"s3://{folder.bucket}/{folder.key}"
    listed = _listed(s3_client, folder)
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
    digests = {name: _sha256(s3_client, row) for name, row in listed.items()}
    return FolderState(
        script_sha256=digests[file],
        files_sha256=rows_sha256(
            (name, row.size, digests[name]) for name, row in listed.items()
        ),
        listing_sha256=_listing_sha256(listed),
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
