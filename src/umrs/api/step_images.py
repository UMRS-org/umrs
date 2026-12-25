"""Owner-scoped registration of uploaded step-image archives (ADR-110 D-3).

These routes register metadata and queue inspection only. They never upload
or read archive bytes, and they do not make an image executable or trusted by
a site (ADR-110 D-8). Until archive inspection runs, ``archive_sha256`` holds
the object version (``VersionId``, or its ETag when the bucket has no version
id).
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from umrs.step_images.store import (
    StepImageCapExceeded,
    StepImageStore,
    StepImageTagConflict,
)

from ._verified_headers import CallerIdentity, get_verified_caller
from .files import (
    S3Config,
    _head_or_404,
    _raw_key,
    _require_owned_bucket,
    bucket_store,
    get_project_id,
    get_s3_config,
)
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/step-images", tags=["step-images"])


class RegisterStepImage(BaseModel):
    """An archive already present in a bucket the caller may read."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=255)
    tag: str = Field(..., min_length=1, max_length=128)
    bucket: str = Field(..., min_length=1, max_length=255)
    key: str = Field(..., min_length=1, max_length=1024)


def _store(request: Request) -> Any:
    cached = getattr(request.app.state, "step_image_store", None)
    if cached is not None:
        return cached
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        raise_typed(
            PlatformError.models("unavailable", "Step-image registry is unavailable")
        )
    cached = request.app.state.step_image_store = StepImageStore(pool)
    return cached


def _not_found() -> None:
    raise_typed(PlatformError.verified("not_found", "Step image not found"))


def _object_version(head: dict[str, Any]) -> str:
    version = str(head.get("VersionId") or "").strip()
    if version and version != "null":
        return f"s3-version:{version}"
    etag = str(head.get("ETag") or "").strip().strip('"')
    if etag:
        return f"s3-etag:{etag}"
    raise_typed(
        PlatformError.files(
            "metadata_failed", "The uploaded archive has no recorded object version"
        )
    )


def _queue_check(
    *,
    owner: str,
    project_id: str,
    body: RegisterStepImage,
    version: str,
    size_bytes: int,
) -> None:
    """Use the process's existing durable job store, when one is configured."""
    from umrs.api.jobs import get_optional_job_store
    from umrs.step_images.check_job import enqueue_check

    job_store = get_optional_job_store()
    if job_store is None:
        raise HTTPException(
            status_code=503,
            detail="Step-image check queue is unavailable; retry registration",
        )
    enqueue_check(
        owner=owner,
        name=body.name,
        tag=body.tag,
        bucket=body.bucket,
        key=body.key,
        version=version,
        size_bytes=size_bytes,
        project_id=project_id,
        job_store=job_store,
    )


def _register(
    request: Request,
    body: RegisterStepImage,
    caller: CallerIdentity,
    project_id: str,
    default: S3Config,
) -> dict[str, Any]:
    # This is the files API's bucket-read decision, not a second ownership rule.
    _require_owned_bucket(body.bucket, caller.user_id)
    key = _raw_key(body.key)
    client = bucket_store(body.bucket, project_id, default).get_client()
    head = _head_or_404(client, body.bucket, key)
    try:
        version = _object_version(head)
        row = _store(request).register(
            owner=caller.user_id,
            name=body.name,
            tag=body.tag,
            image_id="",
            archive_sha256=version,
            diff_ids=[],
            base_image_id=None,
            size_bytes=int(head.get("ContentLength", 0)),
            object_version=version,
        )
        _queue_check(
            owner=caller.user_id,
            project_id=project_id,
            body=body,
            version=version,
            size_bytes=int(head.get("ContentLength", 0)),
        )
        return row
    except StepImageTagConflict as exc:
        raise_typed(PlatformError.models("conflict", str(exc)), cause=exc)
    except StepImageCapExceeded as exc:
        raise_typed(
            PlatformError.quota("active_projects_exceeded", str(exc)), cause=exc
        )


@router.post("", status_code=status.HTTP_201_CREATED)
async def register_step_image(
    body: RegisterStepImage,
    request: Request,
    caller: CallerIdentity = Depends(get_verified_caller),
    project_id: str = Depends(get_project_id),
    default: S3Config = Depends(get_s3_config),
) -> dict[str, Any]:
    """Register an uploaded archive as pending. # auth: verified"""
    return await asyncio.to_thread(_register, request, body, caller, project_id, default)


@router.get("")
async def list_step_images(
    request: Request,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> dict[str, Any]:
    """List only the caller's registered images. # auth: verified"""
    rows = await asyncio.to_thread(_store(request).list, caller.user_id)
    return {"images": rows}


@router.get("/{name}/{tag}")
async def get_step_image(
    name: str,
    tag: str,
    request: Request,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> dict[str, Any]:
    """Show one of the caller's images; another owner's row is 404. # auth: verified"""
    row = await asyncio.to_thread(_store(request).get, caller.user_id, name, tag)
    if row is None:
        _not_found()
    return row


@router.put("/{name}/{tag}/pin")
async def pin_step_image(
    name: str,
    tag: str,
    request: Request,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> dict[str, Any]:
    """Pin one of the caller's images. # auth: verified"""
    row = await asyncio.to_thread(
        _store(request).set_pinned, caller.user_id, name, tag, True
    )
    if row is None:
        _not_found()
    return row


@router.delete("/{name}/{tag}/pin")
async def unpin_step_image(
    name: str,
    tag: str,
    request: Request,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> dict[str, Any]:
    """Clear one of the caller's image pins. # auth: verified"""
    row = await asyncio.to_thread(
        _store(request).set_pinned, caller.user_id, name, tag, False
    )
    if row is None:
        _not_found()
    return row


@router.delete("/{name}/{tag}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_step_image(
    name: str,
    tag: str,
    request: Request,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> Response:
    """Remove only the registry row, never the uploaded object. # auth: verified"""
    deleted = await asyncio.to_thread(
        _store(request).delete, caller.user_id, name, tag
    )
    if not deleted:
        _not_found()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["RegisterStepImage", "router"]
