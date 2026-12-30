"""Self-service personal buckets (ADR-079).

``POST /umrs/buckets`` creates ``<caller>.<project>.<alias>`` and its
``-output`` pair on the caller project's object store (the server's own, or
the ADR-077 bound store of a bound project: ADR-115 D-3) and records the
caller as owner; ``GET /umrs/buckets`` lists the caller's buckets (personal and the
provisioned ones of their user config). The caller then moves data with the
files API (``bucket=``) and names the bucket in a workflow's ``bucket``
param; the HPC lane stages it because the ownership record matches the run
owner (ADR-074 D-5). No credential or presigned URL is ever returned.

``GET /umrs/buckets/{bucket}/status`` says whether the object pipeline has
indexed a bucket, from the same status store the ZeroMQ ``STATUS`` command
reads; ``POST /umrs/buckets/{bucket}/ready`` starts indexing a list of stored
objects, as ``PROCESS_OBJECTS`` does over ZeroMQ (parent ADR-128 D-1).

``PUT /umrs/buckets/{bucket}/pipeline`` gives a personal bucket its pipeline
settings, so no user config file is needed (parent ADR-128, step A3);
``POST /umrs/buckets`` with ``modality`` does it in the same request. The model
is one of the server's presets, or with ``registered_model`` a system embedding
model of the registry (step A6).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, NoReturn

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, HTTPException, Request
from psycopg2 import Error as DatabaseError
from pydantic import BaseModel, ConfigDict, Field

from umrs.model_registry.models import (
    ModelEntry,
    ModelScope,
    ModelStatus,
    ModelType,
)
from umrs.model_registry.store import (
    AccessContext,
    ModelNotFoundError,
    ModelStore,
)
from umrs.shared.model_ids import is_model_id
from umrs.shared.storage.s3_config import get_s3_config
from umrs.shared.storage.user_buckets import (
    UserBucket,
    UserBucketError,
    bucket_name,
    get_user_bucket_store,
)

from ._access import checked_access, resource_caller
from ._verified_headers import CallerIdentity, get_verified_caller
from .files import _raw_key, bucket_store
from .models import get_optional_model_store
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/buckets", tags=["buckets"])

_REGISTERED_MODEL_HELP = (
    "In place of model: name or id (mdl-...) of a system embedding model of the"
    " registry, for text and text_file"
)


class CreateBucketRequest(BaseModel):
    project: str = Field(
        ..., description="Your project / experiment name, e.g. opossum"
    )
    alias: str = Field(..., description="Short bucket alias, e.g. videos")
    modality: str | None = Field(
        None,
        description=(
            "Data type, e.g. text_file or image: the object pipeline can then"
            " index the bucket"
        ),
    )
    model: str | None = Field(
        None, description="Model preset for the modality; default: the server's choice"
    )
    registered_model: str | None = Field(None, description=_REGISTERED_MODEL_HELP)


class BucketAccessUpdate(BaseModel):
    """ADR-080 object-access list update (canonical scope grammar)."""

    access: list[str] = Field(
        default_factory=list,
        description=(
            "user:<id> | project:<id> | circle:<proj>/<id> | system; [] = owner only"
        ),
    )


class BucketInfo(BaseModel):
    bucket: str
    output_bucket: str
    owner: str
    project: str = ""
    alias: str = ""
    access: list[str] = Field(default_factory=list)
    kind: str = (
        "personal"  # personal (ADR-079) | provisioned (user config) | shared (ADR-080)
    )


class BucketPipelineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modality: str = Field(..., description="Data type, e.g. text_file or image")
    model: str | None = Field(
        None, description="Model preset for the modality; default: the server's choice"
    )
    registered_model: str | None = Field(None, description=_REGISTERED_MODEL_HELP)
    task: str | None = Field(None, description="Default: the task of the model preset")


class RegisteredModelName(BaseModel):
    id: str
    name: str


class BucketPipeline(BaseModel):
    bucket: str
    modality: str
    task: str
    model: str = Field(
        ..., description="Model preset, or the name of the registered model"
    )
    registered_model: RegisteredModelName | None = Field(
        None, description="The registered model; null for a preset"
    )
    changed: bool = Field(
        ..., description="false: the pipeline used these settings already"
    )
    objects_indexed: int = Field(
        ..., description="Distinct objects indexed with these settings"
    )
    objects_set_aside: int = Field(
        0,
        description=(
            "Objects indexed with the settings before these ones. Their rows are"
            " kept, but not used: index the objects again"
        ),
    )
    objects_unfinished: int = Field(
        0,
        description=(
            "Objects still waiting or being indexed with the settings before"
            " these ones: send them again too"
        ),
    )
    message: str


class CreatedBucket(BucketInfo):
    pipeline: BucketPipeline | None = Field(
        None, description="The settings made by this request; null without modality"
    )


class BucketListResponse(BaseModel):
    buckets: list[BucketInfo] = Field(default_factory=list)


class BucketStatus(BaseModel):
    """The object pipeline's view of one bucket. When the pipeline does not
    index it, ``reason`` says why when that is known."""

    bucket: str
    pipeline_configured: bool = Field(
        ..., description="false: the pipeline does not index this bucket"
    )
    reason: str | None = Field(
        None,
        description="Why saved registered-model settings are not in use",
        exclude_if=lambda value: value is None,
    )
    settings_source: str | None = Field(
        None, description="api (PUT .../pipeline) | config_file (it wins over the API)"
    )
    modality: str | None = None
    model: str | None = Field(
        None,
        description=(
            "Model preset or name of the registered model (api), or the model's"
            " name (config_file)"
        ),
    )
    registered_model: RegisteredModelName | None = Field(
        None, description="The registered model; null for any other"
    )
    status: str | None = Field(
        None, description="Idle | Queued | Pending | Running | Done | Error"
    )
    updated_at: str | None = None
    status_source: str | None = Field(
        None,
        description=(
            "live: from the work done since the server started;"
            " table_count: no such work, from the number of indexed objects"
        ),
    )
    objects_indexed: int | None = Field(
        None, description="Distinct objects in the bucket's table"
    )
    submitted: int | None = Field(None, description="Objects of the unfinished work")
    already_indexed: int | None = Field(
        None, description="Of those, the ones skipped because they are indexed"
    )
    waiting: int | None = Field(
        None, description="Objects to process in work that has not started to run"
    )
    failed: int | None = Field(
        None, description="Always null: the server keeps no such count"
    )


class ReadyObject(BaseModel):
    # An unknown field is refused: a misspelt ``size`` must not skip the check.
    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., max_length=1024, description="Object key inside the bucket")
    size: int | None = Field(
        None, ge=0, description="Size in bytes; checked against the store when given"
    )
    sha256: str | None = Field(
        None,
        pattern=r"^[0-9a-fA-F]{64}$",
        description="Accepted for later use; the server neither checks nor stores it",
    )


class BucketReadyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objects: list[ReadyObject]


class BucketReadyResponse(BaseModel):
    task_id: int
    bucket: str
    accepted: int = Field(..., description="Objects handed to the pipeline")
    sizes_checked: int = Field(
        ..., description="Of those, the ones whose size was checked in the store"
    )
    sha256_verified: bool = Field(
        False, description="Always false: the server does not read the objects here"
    )
    status: str


# The live pipeline (a ``HandlerContext``), set by the server process. None in
# tools and tests that build the same app with no pipeline behind it.
_pipeline_ctx: Any = None


def set_pipeline_context(ctx: Any) -> None:
    """Publish (or clear) the live pipeline to the bucket routes. *ctx* is a
    ``HandlerContext`` with ``control_mq=None``: HTTP code runs on its own
    threads and must never touch a ZeroMQ socket."""
    global _pipeline_ctx
    _pipeline_ctx = ctx


def _ensure_bucket(s3: Any, name: str) -> bool:
    """Create *name* unless it exists; an existing bucket is fine only when
    the ownership checks below already allowed the caller to claim it.

    Return whether this call created the bucket, so a failed pair request can
    compensate without deleting a bucket that predated it.
    """
    try:
        s3.head_bucket(Bucket=name)
        return False
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code not in ("404", "NoSuchBucket", "NotFound"):
            raise
    try:
        s3.create_bucket(Bucket=name)
        return True
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code != "BucketAlreadyOwnedByYou":
            raise
        return False


async def _rollback_created_buckets(s3: Any, names: list[str]) -> None:
    """Best-effort cleanup that never masks the provisioning failure."""
    for name in reversed(names):
        try:
            await asyncio.to_thread(s3.delete_bucket, Bucket=name)
        except Exception:  # noqa: BLE001 — preserve the original typed error
            logger.warning("personal bucket rollback failed for %s", name)


def _provisioned_owner(name: str) -> str | None:
    from umrs.server import step_staging

    registry = step_staging._bucket_registry
    if registry is None:
        return None
    return step_staging._registered_owner(registry, name)


def _refuse_taken(name: str, owner: str | None, caller: CallerIdentity) -> None:
    if owner is not None and owner != caller.user_id:
        raise_typed(
            PlatformError.files(
                "bucket_taken", f"Bucket {name!r} belongs to another user"
            )
        )


async def _create_pair(entry: UserBucket, caller: CallerIdentity) -> None:
    """The bucket and its ``-output`` pair, with the ownership row."""
    name = entry.bucket
    store = get_user_bucket_store()
    existing = await asyncio.to_thread(store.get, name)
    _refuse_taken(name, existing.owner_id if existing else None, caller)
    _refuse_taken(name, _provisioned_owner(name), caller)
    # ADR-115 D-3 / ADR-079 amendment: in a bound project the pair is made
    # on the bound store, where the runner and the files routes look for it.
    s3 = bucket_store(name, caller.project_id, get_s3_config()).get_client()
    created: list[str] = []
    try:
        if await asyncio.to_thread(_ensure_bucket, s3, name):
            created.append(name)
        if await asyncio.to_thread(_ensure_bucket, s3, entry.output_bucket):
            created.append(entry.output_bucket)
    except ClientError as exc:
        await _rollback_created_buckets(s3, created)
        logger.error("creating personal bucket %s failed: %s", name, exc)
        raise_typed(
            PlatformError.files("bucket_create_failed", f"Could not create {name!r}"),
            cause=exc,
        )
    if existing is None:
        try:
            await asyncio.to_thread(store.add, entry)
        except UserBucketError as exc:
            await _rollback_created_buckets(s3, created)
            raise_typed(
                PlatformError.files("bucket_registry_unavailable", str(exc)), cause=exc
            )


@router.post("", response_model=CreatedBucket, status_code=201)
async def create_bucket(
    body: CreateBucketRequest,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> CreatedBucket:
    """Create (or re-confirm) the caller's ``<user>.<project>.<alias>``. With
    ``modality``, also set its pipeline settings (PUT .../pipeline): what the
    server can refuse beforehand is refused before the bucket is made.
    # auth: verified
    """
    try:
        name = bucket_name(caller.user_id, body.project, body.alias)
    except UserBucketError as exc:
        raise_typed(PlatformError.files("bucket_name_invalid", str(exc)), cause=exc)
    # In a thread: a registered model is read from the database and its folder.
    settings = await asyncio.to_thread(_settings_of_create, body, caller)
    if settings is not None:
        await asyncio.to_thread(_refuse_no_pipeline, name, caller)
    entry = UserBucket(name, caller.user_id, body.project.strip(), body.alias.strip())
    await _create_pair(entry, caller)
    created = CreatedBucket(**entry.to_dict(), kind="personal")
    if settings is not None:
        created.pipeline = await asyncio.to_thread(
            _set_pipeline_of_new_bucket, name, settings, caller
        )
    return created


def _provisioned_rows(user_id: str, seen: set[str]) -> list[BucketInfo]:
    """Provisioned buckets of the caller's user config (site-provided)."""
    from umrs.server import step_staging

    registry = step_staging._bucket_registry
    if registry is None:
        return []
    rows: list[BucketInfo] = []
    for path, entry in list(registry.items()):
        if getattr(entry, "s3_username", None) != user_id or path in seen:
            continue
        if path.endswith("-output"):
            continue
        rows.append(
            BucketInfo(
                bucket=path,
                output_bucket=f"{path}-output",
                owner=user_id,
                alias=str(getattr(entry, "bucket_alias", "") or ""),
                kind="provisioned",
            )
        )
    return rows


@router.get("", response_model=BucketListResponse)
async def list_buckets(
    caller: CallerIdentity = Depends(get_verified_caller),
) -> BucketListResponse:
    """The caller's personal buckets plus provisioned ones from their config
    plus buckets whose ADR-080 access list admits them (``kind="shared"``).
    # auth: verified
    """
    store = get_user_bucket_store()
    personal = await asyncio.to_thread(store.list_for, caller.user_id)
    rows = [BucketInfo(**b.to_dict(), kind="personal") for b in personal]
    seen = {b.bucket for b in personal}
    rows.extend(_provisioned_rows(caller.user_id, seen))
    shared = await asyncio.to_thread(store.list_shared_with, caller.user_id)
    rows.extend(
        BucketInfo(**entry.to_dict(), kind="shared")
        for entry in shared
        if entry.bucket not in seen
    )
    return BucketListResponse(buckets=sorted(rows, key=lambda r: r.bucket))


@router.get("/{bucket}/access")
async def get_bucket_access(
    bucket: str,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> dict[str, Any]:
    """The bucket's ADR-080 object-access list (owner, admin, or a caller
    the list admits).
    # auth: verified
    """
    store = get_user_bucket_store()
    entry = await asyncio.to_thread(store.get, bucket)
    if entry is None:
        raise_typed(PlatformError.files("not_found", f"Bucket {bucket!r} not found"))
    allowed = (
        entry.owner_id == caller.user_id
        or caller.is_admin
        or await asyncio.to_thread(store.can_access, bucket, caller.user_id)
    )
    if not allowed:
        raise_typed(PlatformError.files("not_found", f"Bucket {bucket!r} not found"))
    return {
        "bucket": entry.bucket,
        "owner": entry.owner_id,
        "access": list(entry.access),
    }


async def _refuse_access_change(
    store: Any, bucket: str, caller: CallerIdentity
) -> None:
    """Refuse a non-owner, non-admin access change. A caller the list does not
    admit gets files.not_found, as for an unknown bucket (GET .../access
    hides both too); a 403 told it the guessable name exists (H-1,
    2026-10-18). A caller the list admits already sees the bucket: 403."""
    if not await asyncio.to_thread(store.can_access, bucket, caller.user_id):
        raise_typed(PlatformError.files("not_found", f"Bucket {bucket!r} not found"))
    raise_typed(
        PlatformError.files(
            "bucket_denied", f"Only the owner of {bucket!r} may change its access"
        )
    )


@router.put("/{bucket}/access", response_model=BucketInfo)
async def set_bucket_access(
    bucket: str,
    body: BucketAccessUpdate,
    request: Request,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> BucketInfo:
    """Replace the bucket's ADR-080 object-access list (owner or admin;
    audited). Governs OBJECT reads/writes; the bucket lifecycle stays
    owner-only; ``system`` entries are admin-only.
    # auth: verified
    """
    store = get_user_bucket_store()
    entry = await asyncio.to_thread(store.get, bucket)
    if entry is None:
        raise_typed(PlatformError.files("not_found", f"Bucket {bucket!r} not found"))
    if entry.owner_id != caller.user_id and not caller.is_admin:
        await _refuse_access_change(store, bucket, caller)
    guard = resource_caller(
        request,
        user_id=caller.user_id,
        project_id=caller.project_id or "",
        is_admin=caller.is_admin,
    )
    access = checked_access(
        body.access, guard, error=PlatformError.files, name="bucket_denied"
    )
    try:
        await asyncio.to_thread(store.set_access, bucket, access)
    except UserBucketError as exc:
        raise_typed(
            PlatformError.files("bucket_registry_unavailable", str(exc)), cause=exc
        )
    from .audit_events import emit_audit

    # Audited under the actor's verified project, never the bucket's project
    # segment: that segment is a free experiment label (ADR-079 D-2), so a
    # caller could otherwise file audit rows under any project (H-1, 2026-10-18).
    emit_audit(
        "bucket.access_changed",
        project_id=caller.project_id or "",
        details={
            "bucket": entry.bucket,
            "label": entry.project,
            "access": access,
            "by": caller.user_id,
        },
    )
    updated = await asyncio.to_thread(store.get, entry.bucket)
    assert updated is not None  # set_access would have failed otherwise
    return BucketInfo(**updated.to_dict(), kind="personal")


# -- object pipeline (parent ADR-128 D-1) --------------------------------------

#: Work statuses that are not final, the one to report first.
_ACTIVE_STATUSES = ("Running", "Pending", "Queued")
#: ``thread_id`` of the rows written at server start (not work done since).
_STARTUP_THREAD_ID = "snapshot"


def _dated_work(work: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    return {
        **work,
        "status": work.get("status") or entry.get("status"),
        "updated_at": work.get("updated_at") or entry.get("updated_at") or "",
    }


def _bucket_works(
    entries: list[dict[str, Any]], bucket: str, table: str | None
) -> list[dict[str, Any]]:
    """The works of *bucket* in the owner's PROCESS_OBJECTS status entries,
    each with its own status, else the one of its job. A work that wrote to
    another table than *table* ran with older settings and says nothing."""
    return [
        _dated_work(work, entry)
        for entry in entries
        if entry.get("thread_id") != _STARTUP_THREAD_ID
        for work in entry.get("work", [])
        if work.get("bucket") == bucket
        and table in (None, work.get("table_name", table))
    ]


def _current_work(works: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The work that gives the bucket its status: Running, else Pending, else
    Queued, else the one finished last (an old Error never hides a newer
    Done)."""
    for status in _ACTIVE_STATUSES:
        active = [w for w in works if w["status"] == status]
        if active:
            return max(active, key=lambda w: w["updated_at"])
    return max(works, key=lambda w: w["updated_at"], default=None)


def _total(works: list[dict[str, Any]], field: str) -> int:
    counts = (work.get(field) for work in works)
    return sum(count for count in counts if isinstance(count, int))


def pipeline_status(
    entries: list[dict[str, Any]],
    bucket: str,
    objects_indexed: int,
    table: str | None = None,
) -> dict[str, Any]:
    """Status and object counts of one bucket, from the status entries of its
    owner and the number of objects its table holds."""
    works = _bucket_works(entries, bucket, table)
    current = _current_work(works)
    if current is None:
        status, updated_at = ("Done" if objects_indexed > 0 else "Idle"), None
    else:
        status, updated_at = current["status"], current["updated_at"] or None
    unfinished = [w for w in works if w["status"] in _ACTIVE_STATUSES]
    not_started = [w for w in unfinished if w["status"] != "Running"]
    return {
        "status": status,
        "updated_at": updated_at,
        "status_source": "table_count" if current is None else "live",
        "objects_indexed": objects_indexed,
        "submitted": _total(unfinished, "nb_objects"),
        "already_indexed": _total(unfinished, "nb_skipped_indexed"),
        "waiting": _total(not_started, "nb_objects")
        - _total(not_started, "nb_skipped_indexed"),
    }


def _pipeline_or_refuse() -> Any:
    if _pipeline_ctx is None:
        raise_typed(
            PlatformError.files(
                "pipeline_unavailable",
                "The object pipeline does not run in this server",
            )
        )
    return _pipeline_ctx


def _entry_of(
    buckets_cfg: Any, bucket: str, *, with_reason: bool = False
) -> tuple[Any, str | None] | Any:
    """The pipeline entry of *bucket*, None without one. Saved settings that
    are not in use yet are loaded now; "no settings" would be wrong for them."""
    from umrs.server.bucket_pipeline import (
        StoredSettingsUnusable,
        live_entry,
        restore_bucket,
    )

    entry = live_entry(buckets_cfg, bucket)
    if entry is not None:
        return (entry, None) if with_reason else entry
    try:
        entry = restore_bucket(buckets_cfg, get_user_bucket_store(), bucket)
        return (entry, None) if with_reason else entry
    except StoredSettingsUnusable as exc:
        if with_reason and exc.reason is not None:
            return None, exc.reason
        raise_typed(
            PlatformError.files(
                "pipeline_unavailable",
                f"The pipeline settings saved for bucket {bucket!r} are not loaded"
                " in this server now. Try again in a minute; if it stays so, send"
                " PUT .../pipeline again",
            ),
            cause=exc,
        )


def _pipeline_for(bucket: str, caller: CallerIdentity) -> tuple[Any, Any]:
    """``(pipeline context, the bucket's settings)`` for a caller who may use
    *bucket*; no settings (None) when the pipeline does not index it. Another
    user's bucket reads like a missing one, so a name cannot be probed."""
    from umrs.server.processing import objects_are_processed
    from umrs.server.step_staging import bucket_owned_by

    if not bucket_owned_by(bucket, caller.user_id):
        raise_typed(PlatformError.files("not_found", f"Bucket {bucket!r} not found"))
    ctx = _pipeline_or_refuse()
    entry = _entry_of(ctx.buckets_cfg, bucket)
    if entry is None or not objects_are_processed(
        entry.store_embeddings_flag, entry.model
    ):
        return ctx, None
    return ctx, entry


def _recorded_entries(ctx: Any, owner: str) -> list[dict[str, Any]]:
    """PROCESS_OBJECTS status entries, kept per bucket owner."""
    from umrs.core.TaskCmdStatus import TaskCmd

    store = ctx.task_manager.active_threads.get_status_store()
    return store.get(owner, {}).get(TaskCmd.PROCESS_OBJECTS, {}).get("data", [])


# A plain ``def``: it runs in a worker thread, never on the event loop.
@router.get("/{bucket}/status", response_model=BucketStatus)
def get_bucket_status(
    bucket: str,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> BucketStatus:
    """Whether the object pipeline has indexed the bucket, with object counts
    (owner, or a caller its access list admits).
    # auth: verified
    """
    from umrs.server.processing import objects_are_processed
    from umrs.server.step_staging import bucket_owned_by

    if not bucket_owned_by(bucket, caller.user_id):
        raise_typed(PlatformError.files("not_found", f"Bucket {bucket!r} not found"))
    ctx = _pipeline_or_refuse()
    entry, reason = _entry_of(ctx.buckets_cfg, bucket, with_reason=True)
    if entry is not None and not objects_are_processed(
        entry.store_embeddings_flag, entry.model
    ):
        entry = None
    if entry is None:
        return BucketStatus(bucket=bucket, pipeline_configured=False, reason=reason)
    return BucketStatus(
        bucket=bucket,
        pipeline_configured=True,
        **_settings_view(entry),
        **pipeline_status(
            _recorded_entries(ctx, entry.s3_username),  # the caller may be another
            bucket,
            entry.num_objects,
            entry.table_name,
        ),
    )


def _settings_view(entry: Any) -> dict[str, Any]:
    """Where the settings of a pipeline entry come from, and what they are."""
    settings = entry.api_settings
    if settings:
        return {
            "settings_source": "api",
            "modality": entry.modality_name,
            **_model_view(settings),
        }
    return {
        "settings_source": "config_file" if settings is None else "api",
        "modality": entry.modality_name,
        "model": getattr(entry.model, "model_name", None),
    }


def _model_view(settings: dict[str, Any]) -> dict[str, Any]:
    """The model of API settings as answers name it: never its folder."""
    registered = settings.get("registered_model")
    if registered is None:
        return {"model": settings["model"]}
    name = {"id": registered["id"], "name": registered["name"]}
    return {"model": registered["name"], "registered_model": name}


#: Most objects of one request: each costs one HEAD, and the caller waits for
#: all of them.
MAX_READY_OBJECTS = 1000
#: Offending keys named in one refusal.
MAX_NAMED_MISMATCHES = 20


def _refuse_list(message: str) -> NoReturn:
    raise_typed(PlatformError.files("object_list_invalid", message))


def _ready_keys(objects: list[ReadyObject]) -> list[str]:
    """The keys of a well-formed list. A key the files routes would change
    (leading "/", surrounding spaces) is refused: the store may hold another
    object under the changed name."""
    if not 1 <= len(objects) <= MAX_READY_OBJECTS:
        _refuse_list(
            f"{len(objects)} objects: send 1 to {MAX_READY_OBJECTS} in one request"
        )
    keys = [obj.key for obj in objects]
    changed = next((key for key in keys if _raw_key(key) != key), None)
    if changed is not None:
        _refuse_list(f"Key {changed!r} starts with '/' or has spaces around it")
    if len(set(keys)) != len(keys):
        _refuse_list("The same key is in the list more than once")
    return keys


def _mismatch(obj: ReadyObject, head: dict[str, Any] | None) -> str | None:
    """Why the stored object is not the declared one, else None."""
    if head is None:
        return f"{obj.key!r} is missing"
    if obj.size is not None and head.get("ContentLength") != obj.size:
        return f"{obj.key!r} has {head.get('ContentLength')} bytes, not {obj.size}"
    return None


def _stored_heads(
    s3: Any, bucket: str, keys: list[str]
) -> dict[str, dict[str, Any] | None]:
    """The store's answer per key (None: no such object). One failed HEAD
    refuses the request: an unread object must not count as missing."""
    from umrs.server.indexed_prefilter import HeadPhaseAborted, head_objects

    try:
        return head_objects(s3, bucket, keys, max_failures=1)
    except HeadPhaseAborted as exc:
        logger.warning("ready: sizes in bucket %s not checked: %s", bucket, exc)
        raise_typed(
            PlatformError.files(
                "bucket_unreachable",
                f"The store did not answer for bucket {bucket!r}; nothing was started",
            ),
            cause=exc,
        )


def _check_stored(s3: Any, bucket: str, objects: list[ReadyObject]) -> None:
    """Every object is in the store, with its declared size if it has one. One
    that is not refuses the whole request."""
    heads = _stored_heads(s3, bucket, [obj.key for obj in objects])
    wrong = [text for obj in objects if (text := _mismatch(obj, heads[obj.key]))]
    if wrong:
        more = len(wrong) - MAX_NAMED_MISMATCHES
        raise_typed(
            PlatformError.files(
                "object_mismatch",
                f"{len(wrong)} of {len(objects)} objects differ from the store,"
                f" nothing was started: {'; '.join(wrong[:MAX_NAMED_MISMATCHES])}"
                + (f"; and {more} more" if more > 0 else ""),
            )
        )


def _refuse_other_store(endpoint_url: str, bucket: str, caller: CallerIdentity) -> None:
    """Refuse when the caller's project keeps its objects in another store
    (ADR-077 binding) than *endpoint_url*, the one the pipeline reads. The files routes write
    to the project's store (``bucket_store``): the pipeline would miss the
    object there, or index an older one of the same name."""
    default = get_s3_config()
    store = bucket_store(bucket, caller.project_id, default)
    if store is default or _same_endpoint(store.endpoint_url, endpoint_url):
        return
    raise_typed(
        PlatformError.files(
            "pipeline_not_configured",
            f"Project {caller.project_id!r} keeps bucket {bucket!r} in its own"
            " object store, which the pipeline does not read:"
            " its objects cannot be indexed",
        )
    )


def _same_endpoint(one: str, other: str) -> bool:
    return one.rstrip("/").lower() == other.rstrip("/").lower()


# A plain ``def``: the HEADs and the task INSERT may wait, so it runs in a
# worker thread, never on the event loop.
@router.post("/{bucket}/ready", response_model=BucketReadyResponse, status_code=202)
def mark_objects_ready(
    bucket: str,
    body: BucketReadyRequest,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> BucketReadyResponse:
    """Start indexing stored objects of the bucket: ``PROCESS_OBJECTS`` over
    HTTPS. Every object is looked up in the store before a task exists. The
    answer comes before the work; GET .../status shows its progress.
    # auth: verified
    """
    from umrs.core.TaskCmdStatus import TaskStatus
    from umrs.server.commands.process_objects import submit_object_list

    ctx, entry = _pipeline_for(bucket, caller)
    if entry is None:
        raise_typed(
            PlatformError.files(
                "pipeline_not_configured",
                f"The pipeline has no settings to index bucket {bucket!r}:"
                " its objects cannot be indexed",
            )
        )
    _refuse_other_store(entry.s3_connection.meta.endpoint_url, bucket, caller)
    keys = _ready_keys(body.objects)
    _check_stored(entry.s3_connection, bucket, body.objects)
    try:
        task_id = submit_object_list(ctx, caller.user_id, bucket, keys)
    except Exception as exc:
        logger.exception("ready: no task for bucket %s", bucket)
        raise_typed(
            PlatformError.files(
                "pipeline_unavailable",
                "The request could not be recorded; send it again",
            ),
            cause=exc,
        )
    return BucketReadyResponse(
        task_id=task_id,
        bucket=bucket,
        accepted=len(keys),
        sizes_checked=sum(obj.size is not None for obj in body.objects),
        status=TaskStatus.SUBMITTED,
    )


# -- pipeline settings (parent ADR-128, step A3) -------------------------------


def _refuse_settings(message: str) -> NoReturn:
    raise_typed(PlatformError.files("pipeline_settings_invalid", message))


def _model_store() -> ModelStore:
    store = get_optional_model_store()
    if store is None:
        raise_typed(
            PlatformError.files(
                "pipeline_unavailable", "This server has no model registry"
            )
        )
    return store


def _registered_entry(ref: str, caller: CallerIdentity) -> ModelEntry:
    """The registry entry *ref* names. One the caller may not read gets the
    answer of an unknown one. A name is looked up among system models only."""
    store = _model_store()
    ctx = AccessContext(
        user_id=caller.user_id,
        is_admin=caller.is_admin,
        project_memberships={caller.project_id} if caller.project_id else set(),
    )
    try:
        if is_model_id(ref):
            return store.get_model(ref, ctx)
        return store.get_model_by_name(ref, ModelScope.SYSTEM, ctx=ctx)
    except ModelNotFoundError:
        _refuse_settings(f"No system model {ref!r} in the registry")
    except DatabaseError as exc:
        raise_typed(
            PlatformError.files(
                "pipeline_unavailable",
                "The model registry could not be read. Send the request again",
            ),
            cause=exc,
        )


def _unusable_because(entry: ModelEntry) -> str | None:
    """Why the pipeline may not load *entry*, None when it may. The server's
    own process loads it, so only an administrator's model qualifies."""
    if entry.scope != ModelScope.SYSTEM:
        return "it is not a system model"
    if entry.model_type != ModelType.EMBEDDING or entry.script is not None:
        return "it is not an embedding model"
    if entry.status != ModelStatus.AVAILABLE:
        return f"its status is {entry.status.value}"
    if entry.model_ref is not None or not os.path.isabs(entry.storage_ref):
        return "it is not stored in a folder of this server"
    return None


def _vector_size(entry: ModelEntry) -> Any:
    """``hidden_size`` of the model's own ``config.json``, checked later."""
    try:
        text = Path(entry.storage_ref, "config.json").read_text(encoding="utf-8")
        return json.loads(text)["hidden_size"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("model %s: no usable config.json: %r", entry.model_id, exc)
        _refuse_settings(
            f"Model {entry.name!r} cannot be used: its config.json gives no hidden_size"
        )


def _resolved_model(ref: str, caller: CallerIdentity) -> dict[str, object]:
    """The registered-model part of the settings for the model *ref* names."""
    entry = _registered_entry(ref, caller)
    reason = _unusable_because(entry)
    if reason is not None:
        _refuse_settings(f"Model {ref!r} cannot be used: {reason}")
    return {
        "id": entry.model_id,
        "name": entry.name,
        "storage_ref": entry.storage_ref,
        "vector_size": _vector_size(entry),
    }


def _checked_settings(
    body: CreateBucketRequest | BucketPipelineRequest,
    caller: CallerIdentity,
    task: str | None = None,
) -> dict[str, Any]:
    from umrs.server.bucket_pipeline import SettingsError, checked_settings

    registered = None
    if body.registered_model is not None:
        if body.model is not None:
            _refuse_settings("Send either model or registered_model, not both")
        registered = _resolved_model(body.registered_model, caller)
    try:
        return checked_settings(body.modality, body.model, task, registered)
    except SettingsError as exc:
        raise_typed(
            PlatformError.files("pipeline_settings_invalid", str(exc)), cause=exc
        )


def _settings_of_create(
    body: CreateBucketRequest, caller: CallerIdentity
) -> dict[str, Any] | None:
    """The pipeline settings a create request asks for, None without any."""
    if body.modality is not None:
        return _checked_settings(body, caller)
    for field in ("model", "registered_model"):
        if getattr(body, field) is not None:
            _refuse_settings(f"{field} needs modality in the same request")
    return None


def _refuse_config_file(bucket: str) -> NoReturn:
    raise_typed(
        PlatformError.files(
            "pipeline_in_config_file",
            f"A user config file sets the pipeline of bucket {bucket!r}. It wins"
            " over settings sent here: nothing was changed. Change the file, or"
            " remove the bucket from it and reload",
        )
    )


def _refuse_not_owned(bucket: str, caller: CallerIdentity) -> None:
    """Only the owner of a personal bucket sets its pipeline. Anybody else
    gets the answer for a missing bucket, a caller it is shared with too."""
    entry = get_user_bucket_store().get(bucket)
    if entry is not None and entry.owner_id == caller.user_id:
        return
    if entry is None and _provisioned_owner(bucket) == caller.user_id:
        _refuse_config_file(bucket)
    raise_typed(PlatformError.files("not_found", f"Bucket {bucket!r} not found"))


def _refuse_no_pipeline(bucket: str, caller: CallerIdentity) -> None:
    """Refuse when no pipeline could index *bucket*, whatever its settings."""
    _pipeline_or_refuse()
    _refuse_other_store(get_s3_config().endpoint_url, bucket, caller)


def _reachable_client(bucket: str) -> Any:
    """The client of the server's store, once it answered for *bucket*."""
    s3 = get_s3_config().get_client()
    try:
        s3.head_bucket(Bucket=bucket)
    except (BotoCoreError, ClientError) as exc:
        logger.warning("pipeline settings: bucket %s not reachable: %s", bucket, exc)
        raise_typed(
            PlatformError.files(
                "bucket_unreachable",
                f"Bucket {bucket!r} could not be reached in the server's object"
                " store; its pipeline settings were not changed",
            ),
            cause=exc,
        )
    return s3


def _apply_settings(
    bucket: str, settings: dict[str, Any], caller: CallerIdentity
) -> Any:
    """``bucket_pipeline.apply_settings`` with its errors as typed answers."""
    from umrs.server import bucket_pipeline

    buckets_cfg = _pipeline_or_refuse().buckets_cfg
    s3 = _reachable_client(bucket)
    try:
        return bucket_pipeline.apply_settings(
            buckets_cfg, get_user_bucket_store(), bucket, caller.user_id, settings, s3
        )
    except bucket_pipeline.ConfigFileWins:
        _refuse_config_file(bucket)
    except UserBucketError as exc:
        raise_typed(
            PlatformError.files("bucket_registry_unavailable", str(exc)), cause=exc
        )
    except Exception as exc:
        logger.exception("pipeline settings of bucket %s not applied", bucket)
        raise_typed(
            PlatformError.files(
                "pipeline_unavailable",
                f"The pipeline of bucket {bucket!r} could not be set up;"
                " its settings were not changed. Send the request again",
            ),
            cause=exc,
        )


def _unfinished_before(bucket: str, entry: Any) -> int:
    """Objects of unfinished work that goes to another table than the one of
    *entry*. Read after *entry* is live: work that starts now uses it."""
    entries = _recorded_entries(_pipeline_or_refuse(), entry.s3_username)
    return _total(
        [
            work
            for work in _bucket_works(entries, bucket, None)
            if work["status"] in _ACTIVE_STATUSES
            and work.get("table_name") != entry.table_name
        ],
        "nb_objects",
    )


def _settings_message(applied: Any, unfinished: int) -> str:
    if not applied.changed:
        return "The pipeline used these settings already; nothing was changed."
    if applied.already_used:
        return (
            "This server used these settings already, but other ones were saved by"
            " another server. These are saved now: the other server uses them"
            " after its next reload."
        )
    earlier = []
    if applied.objects_set_aside:
        earlier.append(f"{applied.objects_set_aside} objects were indexed")
    if unfinished:
        earlier.append(f"{unfinished} objects are still being indexed")
    if not earlier:
        return "Objects sent to POST .../ready are indexed with these settings."
    return (
        f"{' and '.join(earlier)} with the settings before these ones. Their rows"
        " are kept, but not used: send the objects to POST .../ready to index"
        " them again."
    )


def _set_pipeline(
    bucket: str, settings: dict[str, Any], caller: CallerIdentity
) -> BucketPipeline:
    applied = _apply_settings(bucket, settings, caller)
    unfinished = _unfinished_before(bucket, applied.entry)
    chosen = {
        "modality": settings["modality"],
        "task": settings["task"],
        **_model_view(settings),
    }
    if applied.changed:
        from .audit_events import emit_audit

        emit_audit(
            "bucket.pipeline_changed",
            actor=caller.user_id,
            project_id=caller.project_id or "",
            details={"bucket": bucket, **chosen},
        )
    return BucketPipeline(
        bucket=bucket,
        **chosen,
        changed=applied.changed,
        objects_indexed=applied.entry.num_objects,
        objects_set_aside=applied.objects_set_aside,
        objects_unfinished=unfinished,
        message=_settings_message(applied, unfinished),
    )


def _set_pipeline_of_new_bucket(
    bucket: str, settings: dict[str, Any], caller: CallerIdentity
) -> BucketPipeline:
    """The second part of a create request: its errors say that the first
    part, the bucket, is done."""
    try:
        return _set_pipeline(bucket, settings, caller)
    except HTTPException as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=(
                f"Bucket {bucket!r} exists and can be used, but its pipeline"
                f" settings were not set: {exc.detail}. To set only them, use"
                f" PUT /umrs/buckets/{bucket}/pipeline"
            ),
            headers=exc.headers,
        ) from exc


# A plain ``def``: it may load a model, so it runs in a worker thread.
@router.put("/{bucket}/pipeline", response_model=BucketPipeline)
def set_bucket_pipeline(
    bucket: str,
    body: BucketPipelineRequest,
    caller: CallerIdentity = Depends(get_verified_caller),
) -> BucketPipeline:
    """Set how the object pipeline indexes a personal bucket: modality, and a
    model from the server's list or a registered system embedding model (owner
    only; audited). The settings survive a
    reload and a restart. Other settings start an empty index; the rows of the
    earlier one are kept.
    # auth: verified
    """
    _refuse_not_owned(bucket, caller)
    settings = _checked_settings(body, caller, body.task)
    _refuse_no_pipeline(bucket, caller)
    return _set_pipeline(bucket, settings, caller)
