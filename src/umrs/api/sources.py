"""External data sources: the record and its routes (ADR-131 D-1, wave S-4).

    POST   /umrs/sources               connect a source (seals its credential)
    GET    /umrs/sources               the sources the caller may use
    GET    /umrs/sources/{id}          one of them
    DELETE /umrs/sources/{id}          disconnect (tombstone; the credential is erased)
    POST   /umrs/sources/{id}/import   ask the server to import files from it

Rules:

* The owner is the verified caller, never a body field. A ``user`` source is
  its owner's alone. A ``project`` source belongs to the caller's verified
  project: its members see and use it, only the project's owner or an admin
  connects or disconnects it. A source the caller may not see answers 404,
  the same as one that does not exist.
* A credential crosses the wire once, on create, and is sealed to the
  transfer recipient before anything is stored (``security/source_seal``).
  This process holds no key that opens it. No route returns it, no log line
  or audit event carries it, and a refused create never echoes its body.
  With no transfer key on the server a credential is refused
  (``sources.sealing_unavailable``), never stored another way.
* The server lane needs the site's ``sources`` setting to list the kind and
  the exact host (``_source_rules``). A ``client`` source holds no credential:
  the researcher's machine fetches, and the credential stays there.
* This process never contacts a source. Browsing one (the ``tree`` read)
  and fetching from one are the transfer worker's; until that worker runs,
  an import that is valid and allowed is refused with
  ``sources.server_lane_unavailable`` and nothing is queued.
"""

from __future__ import annotations

import logging
from typing import Any, NoReturn

from fastapi import APIRouter, Depends, Request, status
from fastapi import Path as FPath
from pydantic import BaseModel, ConfigDict, Field, field_validator

from umrs.audit.security_events import emit_data
from umrs.knowledge.access_scope import CallerScope
from umrs.security.seal import SealedBlob, SealError
from umrs.security.source_seal import (
    SourceBinding,
    seal_source_credential,
    transfer_pubkey,
)
from umrs.sources.records import (
    LANE_CLIENT,
    MAX_SOURCES_PER_OWNER,
    SCOPE_PROJECT,
    PgSourceStore,
    SourceNameTaken,
    SourceRecord,
    new_source_id,
    visible_to,
)

from . import _source_rules as rules
from . import files as files_api
from ._intake_record import remote_path_problem
from ._scope_identity import get_caller_scope
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/umrs/sources",
    tags=["sources"],
    dependencies=[Depends(get_caller_scope)],
)

MAX_IMPORT_PATHS = 1000
SOURCE_ID_PATTERN = r"^src-[0-9a-f]{16}$"

#: Tests replace the store; a server builds it on the shared pool.
_store: Any = None


def _get_store(request: Request) -> Any:
    if _store is not None:
        return _store
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        raise_typed(
            PlatformError.sources(
                "unavailable", "the source store requires the shared umrs_db pool"
            )
        )
    return PgSourceStore(pool)


def _require_user(caller: CallerScope) -> str:
    if not caller.user_id:
        raise_typed(
            PlatformError.sources("unauthorized", "a verified user is required")
        )
    return caller.user_id


def project_owner(request: Request, project_id: str) -> str | None:
    """The owner of *project_id*, or None when it cannot be read."""
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        return None
    from .projects import ProjectStore

    conn = pool.getconn()
    try:
        row = ProjectStore(conn)._row(project_id)
    except Exception:
        logger.warning("project %s unreadable for a source", project_id, exc_info=True)
        return None
    finally:
        pool.putconn(conn)
    return str(row["owner_id"]) if row else None


def _may_manage_project(request: Request, caller: CallerScope) -> bool:
    """Only the project's owner or an admin connects or disconnects a
    project source."""
    if not caller.project_id:
        return False
    if caller.is_admin:
        return True
    return project_owner(request, caller.project_id) == caller.user_id


def _require_manage(request: Request, caller: CallerScope, scope: str) -> None:
    if scope == SCOPE_PROJECT and not _may_manage_project(request, caller):
        raise_typed(
            PlatformError.sources(
                "forbidden",
                "only the project's owner or an admin manages a project source",
            )
        )


def _visible(store: Any, source_id: str, caller: CallerScope) -> SourceRecord:
    """The caller's source, or 404 (also for one that is somebody else's)."""
    record = store.get(source_id)
    if record is None or not visible_to(record, caller.user_id, caller.project_id):
        raise_typed(PlatformError.sources("not_found", f"source {source_id} not found"))
    return record


def _host_name(host_key: str) -> str:
    return host_key.rsplit(":", 1)[0]


def _reason(error: PlatformError) -> str:
    return error.code.split(".", 1)[-1]


def _audit(event: str, caller: CallerScope, record: SourceRecord, **more: Any) -> None:
    emit_data(
        event,
        actor=caller.user_id,
        project_id=record.project_id,
        scope=record.scope,
        source_id=record.id,
        kind=record.kind,
        lane=record.lane,
        host=_host_name(record.host),
        **more,
    )


# -- create ----------------------------------------------------------------------


def _draft(body: rules.CreateSource, caller: CallerScope, owner: str) -> SourceRecord:
    """The record a create body describes, with its lane decided."""
    rules.require_known_kind(body.kind)
    where = rules.source_location(body.base_url, body.root_path)
    lane, refusal = rules.resolve_lane(body.lane, body.kind, where.host)
    if refusal is not None:
        emit_data(
            "data.source_refused",
            actor=owner,
            outcome="denied",
            scope=body.scope,
            reason=_reason(refusal),
            kind=body.kind,
            host=_host_name(where.host),
        )
        raise_typed(refusal)
    project = body.scope == SCOPE_PROJECT
    return SourceRecord(
        id=new_source_id(),
        kind=body.kind,
        scope=body.scope,
        owner=owner,
        project_id=caller.project_id if project else "",
        name=body.name,
        base_url=where.base_url,
        root_path=where.root_path,
        host=where.host,
        lane=lane,
    )


def _refuse_client_credential(body: rules.CreateSource, lane: str) -> None:
    if lane == LANE_CLIENT and body.credential is not None:
        raise_typed(
            PlatformError.sources(
                "bad_request",
                "a client-lane source holds no credential: it stays on the "
                "machine that fetches. Nothing was stored. (This source is "
                "client-lane because the lane was 'client', or because this "
                "site does not allow its server to reach the host.)",
            )
        )


def _require_room(store: Any, record: SourceRecord) -> None:
    live = store.count_live(record.scope, record.owner, record.project_id)
    if live >= MAX_SOURCES_PER_OWNER:
        raise_typed(
            PlatformError.sources(
                "conflict",
                f"at most {MAX_SOURCES_PER_OWNER} sources; disconnect one first",
            )
        )


def _seal(body: rules.CreateSource, record: SourceRecord) -> SealedBlob | None:
    """The sealed credential, or None for a source without one. 503 when the
    server cannot seal: a credential is never stored another way."""
    if body.credential is None:
        return None
    binding = SourceBinding(
        principal=record.principal,
        source_id=record.id,
        kind=record.kind,
        host=record.host,
        base_url=record.base_url,
        root_path=record.root_path,
    )
    try:
        return seal_source_credential(
            body.credential.fields(), pubkey_b64=transfer_pubkey(), binding=binding
        )
    except SealError as exc:
        logger.warning("source credential not sealed: %s", type(exc).__name__)
        raise_typed(
            PlatformError.sources(
                "sealing_unavailable",
                "this server cannot seal a source credential (no transfer "
                "recipient key); nothing was stored",
            )
        )


def _insert(
    store: Any, record: SourceRecord, sealed: SealedBlob | None
) -> SourceRecord:
    try:
        return store.insert(record, sealed)
    except SourceNameTaken:
        raise_typed(
            PlatformError.sources(
                "conflict", f"a source named {record.name!r} already exists"
            )
        )
    except Exception as exc:  # noqa: BLE001 - one answer; only the error's type is logged
        logger.error(
            "source write failed: id=%s kind=%s (%s)",
            record.id,
            record.kind,
            type(exc).__name__,
        )
        raise_typed(PlatformError.sources("failure", "the source was not stored"))


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_source(
    request: Request, caller: CallerScope = Depends(get_caller_scope)
) -> dict[str, Any]:
    """Connect a source. Body: ``name``, ``kind``, ``base_url``, and
    optionally ``scope`` (``user`` | ``project``), ``root_path``, ``lane``
    (``server`` | ``client``) and ``credential`` (``username`` + ``password``,
    or ``token``; server lane only).

    # auth: verified
    """
    owner = _require_user(caller)
    body = rules.parse_create(await request.body())
    _require_manage(request, caller, body.scope)
    draft = _draft(body, caller, owner)
    _refuse_client_credential(body, draft.lane)
    store = _get_store(request)
    _require_room(store, draft)
    record = _insert(store, draft, _seal(body, draft))
    _audit(
        "data.source_bound",
        caller,
        record,
        sealed=record.has_credential,
        seal_key_id=record.seal_key_id or "",
    )
    logger.info(
        "source connected: id=%s kind=%s lane=%s scope=%s sealed=%s",
        record.id,
        record.kind,
        record.lane,
        record.scope,
        record.has_credential,
    )
    return {"status": "ok", "source": record.to_dict()}


# -- read and delete ---------------------------------------------------------------


@router.get("")
def list_sources(
    request: Request, caller: CallerScope = Depends(get_caller_scope)
) -> dict[str, Any]:
    """The caller's own sources and their project's.

    # auth: verified
    """
    user = _require_user(caller)
    records = _get_store(request).list_visible(user, caller.project_id)
    return {"status": "ok", "sources": [record.to_dict() for record in records]}


@router.get("/{source_id}")
def get_source(
    request: Request,
    source_id: str = FPath(..., pattern=SOURCE_ID_PATTERN),
    caller: CallerScope = Depends(get_caller_scope),
) -> dict[str, Any]:
    """One source's metadata.

    # auth: verified
    """
    _require_user(caller)
    record = _visible(_get_store(request), source_id, caller)
    return {"status": "ok", "source": record.to_dict()}


@router.delete("/{source_id}")
def delete_source(
    request: Request,
    source_id: str = FPath(..., pattern=SOURCE_ID_PATTERN),
    caller: CallerScope = Depends(get_caller_scope),
) -> dict[str, Any]:
    """Disconnect a source: a tombstone, and its sealed credential is erased.

    # auth: verified
    """
    _require_user(caller)
    store = _get_store(request)
    record = _visible(store, source_id, caller)
    _require_manage(request, caller, record.scope)
    if not store.tombstone(record.id):
        raise_typed(PlatformError.sources("not_found", f"source {source_id} not found"))
    _audit("data.source_revoked", caller, record)
    return {"status": "ok", "id": record.id, "tombstoned": True}


# -- import ----------------------------------------------------------------------


class ImportRequest(BaseModel):
    """``POST /umrs/sources/{id}/import`` body: which files, into where."""

    model_config = ConfigDict(extra="forbid")

    paths: list[str] = Field(..., min_length=1, max_length=MAX_IMPORT_PATHS)
    bucket: str = Field(..., min_length=3, max_length=63)
    prefix: str = Field(default="", max_length=512)
    batch_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("paths")
    @classmethod
    def _remote_paths(cls, value: list[str]) -> list[str]:
        for path in value:
            problem = remote_path_problem(path) if 0 < len(path) <= 1024 else "length"
            if problem:
                raise ValueError(f"paths: {problem}")
        if len(set(value)) != len(value):
            raise ValueError("paths repeats a path")
        return value

    @field_validator("prefix")
    @classmethod
    def _a_prefix(cls, value: str) -> str:
        problem = remote_path_problem(value) if value else None
        if problem or value.startswith("/"):
            raise ValueError("prefix must be a relative key prefix")
        return value


def _refuse_import(
    caller: CallerScope, record: SourceRecord, body: ImportRequest, error: PlatformError
) -> NoReturn:
    """Record the refused request on the audit stream, then refuse."""
    _audit(
        "data.import_refused",
        caller,
        record,
        outcome="denied",
        reason=_reason(error),
        bucket=body.bucket,
        files=len(body.paths),
    )
    raise_typed(error)


def _no_worker(record: SourceRecord) -> PlatformError:
    return PlatformError.sources(
        "server_lane_unavailable",
        {
            "error": "server_lane_unavailable",
            "source_id": record.id,
            "message": "server lane not available: this server runs no "
            "transfer worker, so nothing was queued; a client can fetch "
            "the files itself and upload them",
        },
    )


def _client_lane(record: SourceRecord) -> PlatformError:
    return PlatformError.sources(
        "client_lane_source",
        {
            "error": "client_lane_source",
            "source_id": record.id,
            "message": "this is a client-lane source: the server holds no "
            "credential for it and does not fetch from it",
        },
    )


@router.post("/{source_id}/import")
def import_from_source(
    body: ImportRequest,
    request: Request,
    source_id: str = FPath(..., pattern=SOURCE_ID_PATTERN),
    caller: CallerScope = Depends(get_caller_scope),
) -> dict[str, Any]:
    """Ask the server to import files from a server-lane source into one of
    the caller's buckets. Checked in this order: the source is the caller's
    (404), the bucket is (403), the source is server-lane (409), the site
    still allows its kind and host (409), a transfer worker runs (503).

    # auth: verified
    """
    user = _require_user(caller)
    record = _visible(_get_store(request), source_id, caller)
    files_api._require_owned_bucket(body.bucket, user)
    if record.lane == LANE_CLIENT:
        _refuse_import(caller, record, body, _client_lane(record))
    refusal = rules.server_lane_refusal(record.kind, record.host)
    # No transfer worker exists yet (the SOURCE_IMPORT job is its wave):
    # a request that passed every check is refused by name, never queued.
    _refuse_import(caller, record, body, refusal or _no_worker(record))


__all__ = ["router"]
