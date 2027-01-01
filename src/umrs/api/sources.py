"""External data sources: the record and its routes (ADR-131 D-1, wave S-4).

    POST   /umrs/sources               connect a source (seals its credential)
    GET    /umrs/sources               the sources the caller may use
    GET    /umrs/sources/{id}          one of them
    DELETE /umrs/sources/{id}          disconnect (tombstone; the credential is erased)
    GET    /umrs/sources/{id}/tree     one directory of it (server lane)
    POST   /umrs/sources/{id}/import   queue files of it for import (server lane)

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
  and fetching from one are the transfer worker's (``umrs.transfer``), which
  checks the source, its owner and the site setting again by itself. On a
  server without a worker both answer ``sources.server_lane_unavailable``
  and nothing is queued.
* An import becomes one durable ``SOURCE_IMPORT`` job per file under one
  parent, so a file that failed retries alone. The bucket and every
  destination key are checked before anything is queued.
"""

from __future__ import annotations

import logging
from typing import Any, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi import Path as FPath
from pydantic import BaseModel, ConfigDict, Field, field_validator

from umrs.audit.security_events import emit_data
from umrs.jobs import source_import
from umrs.knowledge.access_scope import CallerScope, project_writable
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
from umrs.sources.slots import Slots, SlotsFull
from umrs.sources.worker_client import (
    BUSY,
    TransferWorkerClient,
    WorkerRefused,
    WorkerUnavailable,
    configured_client,
)

from . import _source_rules as rules
from . import files as files_api
from ._intake_record import remote_path_problem, validate_target
from ._scope_identity import get_caller_scope
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/umrs/sources",
    tags=["sources"],
    dependencies=[Depends(get_caller_scope)],
)

MAX_IMPORT_PATHS = 1000
MAX_KEY_CHARS = 1024
#: Tries of one file. A restart of the server uses one up.
IMPORT_ATTEMPTS = 5
#: Tree reads at once, in all and of one user: each waits on a remote in a
#: thread every route shares.
_TREE_SLOTS = Slots(8, 3)
SOURCE_ID_PATTERN = r"^src-[0-9a-f]{16}$"
#: Directory pages are bounded in the API; the worker still reads one whole
#: remote directory, so resume offsets apply to its path-sorted result.
TREE_PAGE_DEFAULT = 100
TREE_PAGE_MAX = 1000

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
    recursive: bool = False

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
            "message": "server lane not available: no transfer worker "
            "answers on this server, so nothing was queued; a client can "
            "fetch the files itself and upload them",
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


def _server_lane_error(record: SourceRecord) -> PlatformError | None:
    """Why the server may not fetch from *record*, else None."""
    if record.lane == LANE_CLIENT:
        return _client_lane(record)
    return rules.server_lane_refusal(record.kind, record.host)


def destination_key(record: SourceRecord, prefix: str, path: str) -> str:
    """Where one remote file lands: the remote layout under *prefix*, or
    under ``intake/<kind>/<source name>`` when the caller names none."""
    base = prefix.strip("/") or f"intake/{record.kind}/{record.name}"
    relative = "/".join(seg for seg in path.split("/") if seg)
    key = f"{base}/{relative}"
    if not relative or len(key) > MAX_KEY_CHARS:
        raise_typed(
            PlatformError.sources(
                "bad_request", f"a destination key is 1 to {MAX_KEY_CHARS} characters"
            )
        )
    return key


def _listing_path(path: Any, *, root: bool = False) -> str:
    """Normalize a worker path for containment and cycle checks only."""
    if not isinstance(path, str):
        raise TypeError("the worker returned a non-string recursive listing path")
    if not path or len(path) > 1024 or remote_path_problem(path):
        raise ValueError("the worker returned an invalid recursive listing path")
    normalized = "/".join(part for part in path.split("/") if part)
    if not normalized and not root:
        raise ValueError("the worker returned an empty recursive listing path")
    return normalized


def _listing_entry(entry: Any) -> tuple[Any, bool]:
    """Read the required fields, ignoring the worker's file metadata."""
    if not isinstance(entry, dict) or not {"path", "is_dir"} <= set(entry):
        raise TypeError("the worker returned an invalid recursive listing entry")
    if not isinstance(entry["is_dir"], bool):
        raise TypeError("the worker returned a non-boolean recursive entry kind")
    return entry["path"], entry["is_dir"]


def _child_path(directory: str, candidate: str) -> None:
    """Refuse an entry which is not an immediate child of *directory*."""
    prefix = f"{directory}/" if directory else ""
    if prefix and not candidate.startswith(prefix):
        raise ValueError("the worker returned an entry outside its listed directory")
    relative = candidate[len(prefix) :] if prefix else candidate
    if not relative or "/" in relative:
        raise ValueError("the worker returned a non-immediate recursive entry")


def _recursive_key_path(root: str, path: str) -> str:
    """Keep the root's basename and the file's path below that root."""
    relative = path[len(root) :].strip("/") if root else path
    root_name = root.rsplit("/", 1)[-1] if root else ""
    return "/".join(part for part in (root_name, relative) if part)


def _recursive_roots(paths: list[str]) -> list[tuple[str, str, str, int]]:
    """Build the initial stack, retaining each requested remote spelling."""
    pending = []
    for index, root in enumerate(paths):
        normalized = _listing_path(root, root=True)
        pending.append((root, normalized, normalized, index))
    return pending


def _recursive_entry(
    entry: Any,
    directory: str,
    root: str,
    root_index: int,
    pending: list[tuple[str, str, str, int]],
    visited: set[tuple[int, str]],
    files: list[tuple[str, str]],
) -> int:
    """Validate one entry; return how many new directories it discovered."""
    remote, is_dir = _listing_entry(entry)
    normalized = _listing_path(remote)
    _child_path(directory, normalized)
    if not is_dir:
        files.append((remote, _recursive_key_path(root, normalized)))
        if len(files) > MAX_IMPORT_PATHS:
            raise ValueError(f"recursive import exceeds {MAX_IMPORT_PATHS} files")
        return 0
    marker = (root_index, normalized)
    if marker in visited:
        raise ValueError("the worker returned a cyclic recursive listing")
    visited.add(marker)
    pending.append((remote, normalized, root, root_index))
    return 1


def _recursive_files(
    worker: TransferWorkerClient,
    record: SourceRecord,
    body: ImportRequest,
    user: str,
    project_id: str,
) -> list[tuple[str, str]]:
    """Expand directory roots into ``(remote path, destination path)`` pairs.

    Only the worker lists directories. Every entry is validated before the
    completed list is returned, so malformed, cyclic, failed, or over-cap
    listings cannot produce a partial expansion. The first path in each pair
    retains the worker's spelling for the eventual child job.
    """
    pending = _recursive_roots(body.paths)
    visited = {(index, directory) for _, directory, _, index in pending}
    if len(pending) > MAX_IMPORT_PATHS:
        raise ValueError(f"recursive import exceeds {MAX_IMPORT_PATHS} directories")

    files: list[tuple[str, str]] = []
    directories = len(pending)
    while pending:
        requested, directory, root, root_index = pending.pop()
        entries = worker.tree(record.id, user, project_id, requested)
        if not isinstance(entries, list):
            raise TypeError("the worker returned an invalid recursive listing")
        for entry in entries:
            directories += _recursive_entry(
                entry, directory, root, root_index, pending, visited, files
            )
            if directories > MAX_IMPORT_PATHS:
                raise ValueError(
                    f"recursive import exceeds {MAX_IMPORT_PATHS} directories"
                )
    return files


def _expanded_import_paths(
    caller: CallerScope,
    record: SourceRecord,
    body: ImportRequest,
    user: str,
    worker: TransferWorkerClient | None,
) -> list[tuple[str, str]] | None:
    """Expand an opt-in recursive import, translating listing failures."""
    if not body.recursive:
        return None
    if worker is None:  # the lane refusal above normally makes this unreachable
        _refuse_import(caller, record, body, _no_worker(record))
    try:
        with _TREE_SLOTS.hold(user):
            expanded = _recursive_files(worker, record, body, user, caller.project_id)
        if not expanded:
            raise ValueError("recursive import found no files")
        return expanded
    except SlotsFull:
        _refuse_import(caller, record, body, _too_many_listings())
    except WorkerUnavailable:
        _refuse_import(caller, record, body, _no_worker(record))
    except WorkerRefused as exc:
        _refuse_import(caller, record, body, _remote_failed(record, exc))
    except (TypeError, ValueError) as exc:
        _refuse_import(
            caller, record, body, PlatformError.sources("bad_request", str(exc))
        )


def _children(
    record: SourceRecord,
    body: ImportRequest,
    user: str,
    project_id: str,
    expanded: list[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """One ``SOURCE_IMPORT`` child per file, each with a key the caller may
    write; one key that is refused refuses the request."""
    default = files_api.get_s3_config()
    children = []
    paths = [(path, path) for path in body.paths] if expanded is None else expanded
    for path, key_path in paths:
        key = destination_key(record, body.prefix, key_path)
        spec = {
            "source_id": record.id,
            "path": path,
            "bucket": body.bucket,
            "key": validate_target(body.bucket, key, user, project_id, default),
        }
        if body.batch_id:
            spec["batch_id"] = body.batch_id
        children.append({"job_type": "source_import", "spec": spec})
    if len({child["spec"]["key"] for child in children}) != len(children):
        raise_typed(
            PlatformError.sources("bad_request", "two paths have one destination key")
        )
    return children


def _destination_refusal(
    bucket: str, key: str, user: str, project_id: str
) -> str | None:
    """Why *user* may not write *key* now: the account is disabled or no
    longer in the project (``standing_now``), or ``validate_target``'s own
    code. Raises when that cannot be told: a lookup or the server failed
    (5xx), or the bucket counts as denied only because its owner could not be
    looked up."""
    from umrs.admin.account_cascade import standing_now
    from umrs.server.step_staging import require_certain_denial
    from umrs.shared.pg import get_default_sync_pool

    lost = standing_now(user, project_id, pool=get_default_sync_pool())
    if lost:
        return lost
    try:
        validate_target(bucket, key, user, project_id, files_api.get_s3_config())
    except HTTPException as exc:
        if exc.status_code >= 500:
            raise
        code = str((exc.headers or {}).get("x-platform-error-code") or exc.status_code)
        if code == "files.bucket_denied":
            require_certain_denial(bucket, user)
        return code
    return None


source_import.set_destination_check(_destination_refusal)


def _queue(
    record: SourceRecord,
    body: ImportRequest,
    user: str,
    project_id: str,
    expanded: list[tuple[str, str]] | None = None,
) -> str:
    """The parent job's id, once every child is stored."""
    from umrs.jobs.models import JobType

    from .jobs import get_job_store

    children = _children(record, body, user, project_id, expanded)
    parent = {
        "source_id": record.id,
        "bucket": body.bucket,
        "batch_id": body.batch_id,
        "files": len(children),
    }
    return get_job_store().create_fan_out_graph(
        project_id=project_id,
        user_id=user,
        parent_job_type=JobType.SOURCE_IMPORT,
        parent_spec=parent,
        children=children,
        max_attempts=IMPORT_ATTEMPTS,
    )


@router.post("/{source_id}/import", status_code=status.HTTP_202_ACCEPTED)
def import_from_source(
    body: ImportRequest,
    request: Request,
    source_id: str = FPath(..., pattern=SOURCE_ID_PATTERN),
    caller: CallerScope = Depends(get_caller_scope),
) -> dict[str, Any]:
    """Queue files of a server-lane source for import into one of the
    caller's buckets; answers the parent job. Checked in this order: the
    source is the caller's (404), the bucket is (403), the caller may write
    in their project (403), the source is server-lane (409), the site still
    allows its kind and host (409), a transfer worker is set up (503), every
    destination key may be written.

    # auth: verified
    """
    user = _require_user(caller)
    record = _visible(_get_store(request), source_id, caller)
    files_api._require_owned_bucket(body.bucket, user)
    if not caller.project_id or not project_writable(caller.project_id, caller):
        raise_typed(
            PlatformError.sources(
                "forbidden", "an import needs a project you may write"
            )
        )
    refusal = _server_lane_error(record)
    worker = _worker() if refusal is None else None
    if refusal is None and worker is None:
        refusal = _no_worker(record)
    if refusal is not None:
        _refuse_import(caller, record, body, refusal)
    expanded = _expanded_import_paths(caller, record, body, user, worker)
    job_id = _queue(record, body, user, caller.project_id, expanded)
    files = len(body.paths) if expanded is None else len(expanded)
    _audit(
        "data.import_queued",
        caller,
        record,
        bucket=body.bucket,
        files=files,
        job_id=job_id,
    )
    return {"status": "queued", "job_id": job_id, "files": files}


# -- browse ----------------------------------------------------------------------


def _worker() -> TransferWorkerClient | None:
    """The site's transfer worker (tests replace it)."""
    return configured_client()


def _too_many_listings() -> PlatformError:
    return PlatformError.sources("unavailable", "too many listings now; try again")


def _remote_failed(record: SourceRecord, exc: WorkerRefused) -> PlatformError:
    """The worker's refusal; a source gone meanwhile is the usual 404."""
    if exc.code == BUSY:
        return _too_many_listings()
    if exc.code == "not_found":
        return PlatformError.sources("not_found", f"source {record.id} not found")
    return PlatformError.sources(
        "remote_failed",
        {"error": "remote_failed", "reason": exc.code, "message": exc.message},
    )


def _tree_page(
    entries: list[dict[str, Any]], limit: int, offset: int
) -> tuple[list[dict[str, Any]], int | None]:
    entries.sort(key=lambda entry: entry["path"])
    end = offset + limit
    next_offset = end if end < len(entries) else None
    return entries[offset:end], next_offset


@router.get("/{source_id}/tree")
def source_tree(
    request: Request,
    source_id: str = FPath(..., pattern=SOURCE_ID_PATTERN),
    path: str = Query("", max_length=1024),
    limit: int = Query(TREE_PAGE_DEFAULT, ge=1, le=TREE_PAGE_MAX),
    offset: int = Query(0, ge=0),
    caller: CallerScope = Depends(get_caller_scope),
) -> dict[str, Any]:
    """One bounded page of a server-lane directory, ordered by entry path.

    ``next_offset`` resumes the listing, or is null at its end. The transfer
    worker still reads the whole remote directory. A client-lane source is
    browsed by the client.

    # auth: verified
    """
    user = _require_user(caller)
    record = _visible(_get_store(request), source_id, caller)
    problem = remote_path_problem(path) if path else None
    if problem:
        raise_typed(PlatformError.sources("bad_request", problem))
    refusal = _server_lane_error(record)
    worker = _worker()
    if refusal is not None or worker is None:
        raise_typed(refusal or _no_worker(record))
    try:
        with _TREE_SLOTS.hold(user):
            entries = worker.tree(record.id, user, caller.project_id, path)
    except SlotsFull as exc:
        raise_typed(_too_many_listings(), cause=exc)
    except WorkerUnavailable as exc:
        raise_typed(_no_worker(record), cause=exc)
    except WorkerRefused as exc:
        raise_typed(_remote_failed(record, exc))
    page, next_offset = _tree_page(entries, limit, offset)
    return {
        "status": "ok",
        "source_id": record.id,
        "path": path,
        "entries": page,
        "next_offset": next_offset,
    }


__all__ = ["router"]
