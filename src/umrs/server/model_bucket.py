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
from umrs.model_registry.store import BucketNotReadableError
from umrs.pipeline_sdk.staged_s3 import check_bucket_name, check_key_text

from .step_staging import bucket_owned_by

_FIELDS = {"type", "bucket", "key"}
_MISSING_CODES = {"NoSuchKey", "NoSuchBucket", "404"}
#: The script is read whole, here and by the step.
MAX_SCRIPT_BYTES = 16 * 1024 * 1024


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


def stored_script_sha256(s3_client: Any, folder: ModelRef, file: str) -> str:
    """SHA-256 of the script as it is in the bucket now. Raises ValueError when
    the folder has no such file or the file is too large to be a script."""
    key = f"{folder.key}{file}"
    try:
        stored = s3_client.get_object(Bucket=folder.bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in _MISSING_CODES:
            raise
        raise ValueError(
            f"the model folder s3://{folder.bucket}/{folder.key} has no script {file!r}"
        ) from exc
    with contextlib.closing(stored["Body"]) as body:
        text = body.read(MAX_SCRIPT_BYTES + 1)
    if len(text) > MAX_SCRIPT_BYTES:
        raise ValueError(f"script {file!r} is larger than {MAX_SCRIPT_BYTES} bytes")
    return hashlib.sha256(text).hexdigest()
