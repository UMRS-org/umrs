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
import hashlib
from typing import Any

from botocore.exceptions import ClientError

from umrs.model_registry.models import ModelRef, ModelRefType
from umrs.model_registry.script_contract import folder_prefix
from umrs.model_registry.script_workflow import FolderState
from umrs.model_registry.store import BucketNotReadableError
from umrs.pipeline_sdk.staged_s3 import check_bucket_name, check_key_text, rows_sha256

from .step_executor import StepExecutionError
from .step_staging import DEFAULT_CAPS, StagedObject, _list_prefix, bucket_owned_by

_FIELDS = {"type", "bucket", "key"}
#: All Python files of a model together. They are read before every run.
MAX_PYTHON_BYTES = 16 * 1024 * 1024
MAX_PYTHON_FILES = 1000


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


def stored_folder_state(s3_client: Any, folder: ModelRef, file: str) -> FolderState:
    """The state of the model *folder* in its bucket now; *file* is its script.

    Whoever may write to the bucket can change a file, so the run names the
    state it was made for. Raises ValueError when the folder cannot be run.
    """
    place = f"s3://{folder.bucket}/{folder.key}"
    listed = _listed(s3_client, folder)
    if file not in listed:
        raise ValueError(f"the model folder {place} has no script {file!r}")
    python = {name: row for name, row in listed.items() if name.endswith(".py")}
    if len(python) > MAX_PYTHON_FILES:
        raise ValueError(f"{place} holds more than {MAX_PYTHON_FILES} Python files")
    if sum(row.size for row in python.values()) > MAX_PYTHON_BYTES:
        raise ValueError(
            f"the Python files in {place} are larger than {MAX_PYTHON_BYTES} bytes"
        )
    digests = {name: _sha256(s3_client, row) for name, row in python.items()}
    return FolderState(
        script_sha256=digests[file],
        python_sha256=rows_sha256(digests.items()),
        files_sha256=rows_sha256(
            (name, row.size, row.etag) for name, row in listed.items()
        ),
    )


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
    return (
        isinstance(exc, ClientError)
        and exc.response.get("Error", {}).get("Code") == "NoSuchBucket"
    )


def _sha256(s3_client: Any, row: StagedObject) -> str:
    stored = s3_client.get_object(Bucket=row.bucket, Key=row.key)
    digest = hashlib.sha256()
    with contextlib.closing(stored["Body"]) as body:
        while block := body.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()
