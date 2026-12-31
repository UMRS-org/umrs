"""One file from a source into the intake (ADR-131 D-4).

:func:`import_file` runs one ``SOURCE_IMPORT`` child. It trusts nothing but
the job row: the source must still be visible to the job's owner, be a
server-lane one, and its kind and host still be listed by the site, and the
owner's web policy (ADR-099) must not rule the host out.

The bytes stream through this process into the intake's own S3 multipart
upload, one part at a time, hashed on the way:

1. ``stat`` on the source gives the size and the remote version. A file
   without a size is refused: the quota reservation needs it.
2. The same source, path, version and size already at the destination, or on
   its way there, is the result; nothing is copied.
3. An upload record is made with ``origin.lane = server`` and its bytes are
   reserved. It takes parts from this worker only (``_intake_parts``).
4. Parts are copied. A connection that drops is opened again at the same
   offset, after a check that the remote version is still the same. A time
   limit covers each part and the whole file.
5. A second ``stat`` must equal the first, then the SHA-256 of the whole
   file is set on the record and the intake's own completion runs: S3
   completion, provenance, ``OBJECT_VERIFY``. Ingest waits for that verdict.

Any failure aborts the record and gives its reservation back. Before each part
and each new connection the job and the source are read again: a cancelled or
superseded job stops there, and so does one whose source was disconnected or
is no longer allowed. The server cancels the jobs of an owner who lost the
account or the project (``AccountStandingSweep``).
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import logging
import posixpath
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import psycopg2
from fastapi import HTTPException
from psycopg2.pool import PoolError

from umrs.api import _intake_complete as complete
from umrs.api import _intake_parts as parts
from umrs.api import _intake_record as record
from umrs.api import _source_rules as rules
from umrs.api import files as files_api
from umrs.data_catalog.intake_uploads import (
    STATUS_UPLOADING,
    STATUS_VERIFIED,
    STATUS_VERIFYING,
    IntakeUploadManifest,
)
from umrs.data_catalog.provenance import (
    content_type_for,
    live_etag,
    lookup_many_best_effort,
)
from umrs.jobs.models import TERMINAL_JOB_STATUSES, Job, JobType
from umrs.jobs.source_import import validate_spec
from umrs.knowledge import ingest_web_policy as web_policy
from umrs.security.seal import SealError
from umrs.security.source_seal import SourceBinding, unseal_source_credential
from umrs.sources.base import SourceEntry, SourceError
from umrs.sources.egress import EgressRefused, GuardedSession
from umrs.sources.records import LANE_SERVER, SourceRecord, visible_to
from umrs.sources.webdav import WebDAVSource
from umrs.sources.worker_client import LISTING_SECONDS

logger = logging.getLogger(__name__)

#: Times in a row a connection may drop before it brought ``_PROGRESS`` bytes.
MAX_REOPENS = 5
_PROGRESS = 1 << 20
#: Times a step that only needs the server's own stores is tried.
STORE_TRIES = 4
_COMPLETABLE = (STATUS_UPLOADING, *complete.COMPLETED)
#: Longest remote version and checksum kept (the intake's own bounds).
MAX_REMOTE_TEXT = 256
_READ = 1 << 20
#: A part, and the whole file, may take this long plus one second per MiB: a
#: remote that sends a byte now and then does not hold a worker thread for
#: ever. The size is the remote's word, so the whole file has a cap too.
_BASE_SECONDS = 900.0
MAX_FILE_SECONDS = 172_800.0
_POLICY_AWAY = "web_policy_unavailable"


class ImportFailed(Exception):
    """This attempt cannot finish; ``reason`` is safe to show the owner."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class Worker:
    """What an import needs from its process."""

    pool: Any
    jobs: Any  # umrs.jobs.store.JobStore
    sources: Any  # umrs.transfer.store.TransferSourceStore
    uploads: Any  # the intake manifest store
    default_store: Any  # S3Config
    privkey: str
    site_name: str = ""
    clock: Callable[[], float] = time.monotonic
    pause: Callable[[float], None] = time.sleep


def _store_away(exc: Exception) -> bool:
    """*exc* is a database, job store or object store that did not answer."""
    if isinstance(exc, ImportFailed):
        return exc.code == _POLICY_AWAY
    if isinstance(exc, HTTPException):
        return exc.status_code >= 500
    return isinstance(
        exc, (psycopg2.OperationalError, psycopg2.InterfaceError, PoolError)
    )


def _patiently(worker: Worker, step: Callable[[], Any]) -> Any:
    """*step*, tried again while a store is away for a moment, so that this
    does not cost the whole copy. *step* must be safe to repeat."""
    for tries in range(1, STORE_TRIES):
        try:
            return step()
        except (HTTPException, psycopg2.Error, ImportFailed) as exc:
            if not _store_away(exc):
                raise
            worker.pause(float(4 * tries))
    return step()


# -- the source ------------------------------------------------------------------


def visible_source(
    worker: Worker, source_id: str, user: str, project: str
) -> SourceRecord:
    """The live source when *user* in *project* may use it, else a refusal
    that reads the same for a foreign and a missing one."""
    found = worker.sources.get(source_id)
    if found is None or not visible_to(found, user, project):
        raise ImportFailed("not_found", f"source {source_id} not found")
    return found


def _require_allowed(
    worker: Worker, source: SourceRecord, user: str, project: str
) -> None:
    """The site lists the host for this kind, and the caller's web policy
    does not rule it out. Both are read now, not at create."""
    if source.lane != LANE_SERVER:
        raise ImportFailed("client_lane_source", "the server does not fetch from it")
    refusal = rules.server_lane_refusal(source.kind, source.host)
    if refusal is not None:
        raise ImportFailed(refusal.code.split(".", 1)[-1], "the site does not allow it")
    host = source.host.rsplit(":", 1)[0].strip("[]")
    try:
        policy = web_policy.resolve_ingest_web_policy(
            venue=worker.site_name,
            requester=web_policy.IngestRequester(user, project),
        )
    except web_policy.IngestPolicyUnavailable as exc:
        raise ImportFailed(_POLICY_AWAY, str(exc)) from None
    refused = web_policy.ingest_refusal(policy, [host], host)
    if refused:
        raise ImportFailed("web_policy", refused)


def _credential(worker: Worker, source: SourceRecord) -> dict[str, str] | None:
    if not source.has_credential:
        return None
    blob = worker.sources.sealed(source.id)
    if blob is None:
        raise ImportFailed("not_found", f"source {source.id} not found")
    binding = SourceBinding(
        principal=source.principal,
        source_id=source.id,
        kind=source.kind,
        host=source.host,
        base_url=source.base_url,
        root_path=source.root_path,
    )
    return unseal_source_credential(blob, privkey_b64=worker.privkey, binding=binding)


def open_adapter(
    worker: Worker,
    source_id: str,
    user: str,
    project: str,
    seconds: float | None = None,
) -> tuple[SourceRecord, WebDAVSource]:
    """The source and its adapter on a guarded session, after every check;
    *seconds* bounds all that the session does."""
    source = visible_source(worker, source_id, user, project)
    _require_allowed(worker, source, user, project)
    session = GuardedSession(source.host, _credential(worker, source), seconds)
    # ``webdav`` is the only kind a record can have (``SOURCE_KINDS``).
    return source, WebDAVSource(source.base_url, source.root_path, session=session)


# -- what is there already --------------------------------------------------------


def _same_origin(origin: dict[str, Any] | None, wanted: dict[str, Any]) -> bool:
    """The same version of the same remote file, fetched by this lane (a
    client may claim any origin for its bytes). A remote that names no
    version is never the same: its file may have changed."""
    keys = ("lane", "source_id", "remote_path", "remote_version")
    if not origin or not wanted.get("remote_version"):
        return False
    return all(origin.get(key) == wanted.get(key) for key in keys)


def _summary(state: str, **found: Any) -> dict[str, Any]:
    return {"state": state, **found}


def _live_etag(worker: Worker, job: Job) -> str | None:
    """The version the destination holds now."""
    bucket, key = job.spec["bucket"], job.spec["key"]
    store = files_api.bucket_store(bucket, job.project_id, worker.default_store)
    return live_etag(store.get_client(), bucket, key)


def _already_verified(
    worker: Worker, job: Job, origin: dict[str, Any], size: int
) -> dict[str, Any] | None:
    ref = (job.spec["bucket"], job.spec["key"])
    row = lookup_many_best_effort(worker.pool, [(*ref, "")]).get(ref)
    if row is None or row.sha256_state != "verified" or row.size != size:
        return None
    if not _same_origin(row.source_ref, origin):
        return None
    if _live_etag(worker, job) != row.etag:  # deleted or overwritten since
        return None
    return _summary("already_present", etag=row.etag, sha256=row.sha256, size=size)


def _own_records(worker: Worker, job: Job, status: str) -> list[IntakeUploadManifest]:
    return [
        found
        for found in worker.uploads.list(
            owner=job.user_id,
            bucket=job.spec["bucket"],
            key_prefix=job.spec["key"],
            status=status,
            limit=50,
        )
        if found.target_key == job.spec["key"]
    ]


def _still_stored(worker: Worker, found: IntakeUploadManifest) -> bool:
    """The destination holds the object *found* made: not deleted, not
    replaced. A store that cannot say counts as no."""
    client = parts.store_client(found, worker.default_store)
    etag = complete.object_of_record(client, found)
    return etag is not None and etag == found.final_etag


def _already_here(
    worker: Worker, job: Job, origin: dict[str, Any], size: int
) -> dict[str, Any] | None:
    """The finished import of this file version, or one whose verify job is
    still open. One that ended without a verdict does not count: the new copy
    replaces it."""
    for found in _own_records(worker, job, STATUS_VERIFYING):
        same = _same_origin(found.origin, origin) and found.size_declared == size
        if same and _still_stored(worker, found) and complete.verify_is_open(found):
            return _summary(
                "verifying",
                manifest_id=found.manifest_id,
                etag=found.final_etag,
                sha256=found.sha256_declared,
                size=size,
            )
    return _already_verified(worker, job, origin, size)


def _abort(worker: Worker, manifest: IntakeUploadManifest) -> None:
    """Abort an open record and release its bytes; what this cannot finish
    the intake janitor expires. Never raises: the caller's own failure is the
    one to report."""
    try:
        current = worker.uploads.get(manifest.manifest_id)
        if current is None or current.status != STATUS_UPLOADING:
            return
        parts.abort_multipart(current, worker.default_store)
        record.abort(worker.uploads, worker.pool, current)
        # A completion that failed after S3 made the object left it behind.
        client = parts.store_client(current, worker.default_store)
        complete.drop_if_ours(client, current)
    except Exception:
        logger.warning("import %s: not aborted", manifest.manifest_id, exc_info=True)


def _drop_earlier_attempts(worker: Worker, job: Job) -> None:
    """Abort what a lost attempt of this same job left open."""
    for found in _own_records(worker, job, STATUS_UPLOADING):
        if (found.origin or {}).get("job_id") == job.job_id:
            _abort(worker, found)


# -- the copy --------------------------------------------------------------------


def _time_for(size: int) -> float:
    return _BASE_SECONDS + size / _READ


class _RemoteFile:
    """The remote bytes in order, opened again where a connection dropped."""

    def __init__(
        self,
        worker: Worker,
        adapter: WebDAVSource,
        entry: SourceEntry,
        path: str,
        require_wanted: Callable[[], None],
    ) -> None:
        self._worker = worker
        self._require_wanted = require_wanted
        self._adapter = adapter
        self._entry = entry
        self._path = path
        self._stream: Any = None
        self._offset = 0
        self._opened_at = 0
        self._reopens = 0
        whole = min(_time_for(entry.size or 0), MAX_FILE_SECONDS)
        self._file_end = self._end = worker.clock() + whole

    def allow(self, size: int) -> None:
        """Start the clock for the next *size* bytes, within the file's own."""
        self._end = min(self._worker.clock() + _time_for(size), self._file_end)
        if self._stream is not None:
            self._stream.limit(self._left())

    def _left(self) -> float:
        left = self._end - self._worker.clock()
        if left <= 0:
            raise ImportFailed("too_slow", "the source sends too slowly")
        return left

    def _open(self) -> None:
        if self._reopens:
            self._require_wanted()
        if self._offset:
            require_unchanged(self._adapter, self._path, self._entry)
        self._opened_at = self._offset
        self._stream = self._adapter.open(self._path, self._offset)
        self._stream.limit(self._left())

    def _once(self, size: int) -> bytes:
        try:
            if self._stream is None:
                self._open()
            return self._stream.read(size)
        except (OSError, http.client.HTTPException):
            return b""

    def _took(self, data: bytes) -> bytes:
        self._offset += len(data)
        if self._offset - self._opened_at >= _PROGRESS:
            self._reopens = 0
        return data

    def read(self, size: int) -> bytes:
        """Up to *size* bytes; ``b""`` never means "try again"."""
        while True:
            self._left()
            data = self._once(size)
            if data:
                return self._took(data)
            self.close()
            self._reopens += 1
            if self._reopens > MAX_REOPENS:
                raise ImportFailed("remote_dropped", "the source stopped sending")
            self._worker.pause(float(2**self._reopens))

    def at_end(self) -> bool:
        """No byte follows the size the source named."""
        try:
            return self._stream is None or not self._stream.read(1)
        except (OSError, http.client.HTTPException):
            return True

    def close(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(OSError):
                self._stream.close()
        self._stream = None


def require_unchanged(adapter: WebDAVSource, path: str, first: SourceEntry) -> None:
    now = adapter.stat(path)
    if (now.version, now.size) != (first.version, first.size):
        raise ImportFailed("remote_changed", "the file changed while it was copied")


class _Copy:
    """One file into one upload record."""

    def __init__(
        self,
        worker: Worker,
        job: Job,
        attempt_id: str,
        source: SourceRecord,
        manifest: Any,
    ) -> None:
        self._worker = worker
        self._source = source
        self._job = job
        self._attempt_id = attempt_id
        self._manifest = manifest
        self._digest = hashlib.sha256()

    def require_wanted(self) -> None:
        """Stop when the job or its source does not allow the copy any more."""
        _patiently(self._worker, self._require_running)
        _patiently(self._worker, self._require_source)

    def _require_source(self) -> None:
        """The source is there as it was opened, and still allowed."""
        user, project = self._job.user_id, self._job.project_id
        now = visible_source(self._worker, self._source.id, user, project)
        if now != self._source:
            raise ImportFailed("source_changed", "the source changed meanwhile")
        _require_allowed(self._worker, now, user, project)

    def _require_running(self) -> None:
        """The job was not cancelled, and no other attempt took over."""
        job = self._worker.jobs.get_job(self._job.job_id)
        if (
            job.status in TERMINAL_JOB_STATUSES
            or job.active_attempt_id != self._attempt_id
        ):
            raise ImportFailed("superseded", "the job was cancelled or taken over")

    def _fill(self, remote: _RemoteFile, spool: Any, size: int) -> str:
        """One part's bytes into *spool*; the part's SHA-256."""
        digest = hashlib.sha256()
        left = size
        remote.allow(size)
        while left:
            data = remote.read(min(_READ, left))
            spool.write(data)
            digest.update(data)
            self._digest.update(data)
            left -= len(data)
        return digest.hexdigest()

    def part(self, client: Any, remote: _RemoteFile, number: int) -> None:
        self.require_wanted()
        size = parts.part_target_size(self._manifest, number)
        store = self._worker.uploads
        with tempfile.SpooledTemporaryFile(max_size=parts._SPOOL_IN_MEMORY) as spool:
            sha256 = self._fill(remote, spool, size)
            upload_id = parts.multipart_upload_id(store, self._manifest, client)
            etag = parts._send_part(
                client, self._manifest, upload_id, number, spool, size
            )
        detail = {"etag": etag, "size_bytes": size, "sha256": sha256, "at": time.time()}
        if not store.record_part(self._manifest.manifest_id, number, detail):
            raise ImportFailed("aborted", "the upload was aborted")

    def run(self, remote: _RemoteFile) -> str:
        """Every part; the SHA-256 of the whole file."""
        client = parts.store_client(self._manifest, self._worker.default_store)
        for number in range(1, self._manifest.expected_parts + 1):
            self.part(client, remote, number)
        if not remote.at_end():
            raise ImportFailed("remote_changed", "the file is larger than it said")
        self.require_wanted()
        return self._digest.hexdigest()


# -- one import --------------------------------------------------------------------


def _origin(
    source: SourceRecord, job: Job, entry: SourceEntry, checksum: str | None
) -> dict:
    """ADR-131 D-4's origin; ``job_id`` stays on the record, out of the
    provenance row (``_intake_complete.ORIGIN_KEYS``)."""
    return {
        "kind": source.kind,
        "source_id": source.id,
        "lane": LANE_SERVER,
        "remote_path": job.spec["path"],
        "remote_version": entry.version,
        "remote_checksum": checksum,
        "job_id": job.job_id,
    }


def _new_record(
    job: Job, entry: SourceEntry, origin: dict[str, Any]
) -> IntakeUploadManifest:
    """The upload record, not stored yet. Its SHA-256 is known only once the
    file was read."""
    size = int(entry.size or 0)
    part_size, count = record.plan_parts(size, None)
    return IntakeUploadManifest(
        manifest_id=f"ul-{uuid.uuid4().hex[:12]}",
        project_id=job.project_id,
        owner=job.user_id,
        target_key=job.spec["key"],
        target_bucket=job.spec["bucket"],
        expected_parts=count,
        size_declared=size,
        part_size=part_size,
        content_type=(entry.content_type or content_type_for(job.spec["key"]))[:255],
        batch_id=job.spec.get("batch_id") or None,
        origin=origin,
        client_relpath=posixpath.normpath(job.spec["path"].lstrip("/")),
    )


def _complete(worker: Worker, manifest_id: str, sha256: str) -> dict[str, Any]:
    """The whole file's SHA-256 on the record, then the intake's completion.
    Safe to repeat, also after an answer that was lost."""
    worker.uploads.transition(manifest_id, STATUS_UPLOADING, sha256_declared=sha256)
    current = worker.uploads.get(manifest_id)
    if current is None or current.status not in _COMPLETABLE:
        raise ImportFailed("aborted", "the upload was aborted")
    return complete.complete_record(
        current,
        store=worker.uploads,
        pool=worker.pool,
        default=worker.default_store,
    )


def _finish(
    worker: Worker, manifest: IntakeUploadManifest, sha256: str
) -> dict[str, Any]:
    """Complete the upload; what the import answers."""
    answer = _patiently(worker, lambda: _complete(worker, manifest.manifest_id, sha256))
    state = answer["status"]
    if state not in (STATUS_VERIFYING, STATUS_VERIFIED):
        raise ImportFailed("not_completed", f"the upload is {state}")
    return _summary(
        state,
        manifest_id=manifest.manifest_id,
        etag=answer["etag"],
        sha256=sha256,
        size=manifest.size_declared,
    )


def _copy_file(
    worker: Worker, job: Job, attempt_id: str, adapter: WebDAVSource, made: tuple
) -> dict[str, Any]:
    source, entry, manifest = made
    record.reserve(worker.pool, manifest)
    record.store_reserved(worker.uploads, worker.pool, manifest)
    copy = _Copy(worker, job, attempt_id, source, manifest)
    remote = _RemoteFile(worker, adapter, entry, job.spec["path"], copy.require_wanted)
    try:
        sha256 = copy.run(remote)
        require_unchanged(adapter, job.spec["path"], entry)
        checksum = (manifest.origin or {}).get("remote_checksum")
        if checksum:
            algorithm, _, expected = checksum.partition(":")
            if (
                algorithm.strip().lower().replace("-", "") == "sha256"
                and expected.strip().lower() != sha256
            ):
                raise ImportFailed(
                    "checksum_mismatch", "the copied bytes do not match the remote SHA-256"
                )
        return _finish(worker, manifest, sha256)
    except BaseException:
        _abort(worker, manifest)
        raise
    finally:
        remote.close()


def _checksum(adapter: WebDAVSource, path: str) -> str | None:
    """The remote's own checksum, when it has one (kept for the record; the
    verdict is ``OBJECT_VERIFY``'s)."""
    try:
        found = adapter.checksum(path)
    except SourceError:
        return None
    return found if found and len(found) <= MAX_REMOTE_TEXT else None


def _run(worker: Worker, job: Job, attempt_id: str) -> dict[str, Any]:
    validate_spec(job.spec)
    source, adapter = open_adapter(
        worker, job.spec["source_id"], job.user_id, job.project_id
    )
    path = job.spec["path"]
    entry = adapter.stat(path)
    if entry.is_dir or entry.size is None:
        raise ImportFailed("not_a_file", "it is a directory, or it names no size")
    if len(entry.version or "") > MAX_REMOTE_TEXT:
        raise ImportFailed("remote_refused", "the remote version is too long")
    origin = _origin(source, job, entry, _checksum(adapter, path))
    found = _already_here(worker, job, origin, entry.size)
    if found is not None:
        return found
    _drop_earlier_attempts(worker, job)
    manifest = _new_record(job, entry, origin)
    return _copy_file(worker, job, attempt_id, adapter, (source, entry, manifest))


def _refusal_code(exc: HTTPException) -> str:
    return str((exc.headers or {}).get("x-platform-error-code") or exc.status_code)


def named(exc: Exception) -> ImportFailed:
    """*exc* as a reason its owner may read: this package's own sentences,
    a typed refusal's code, or only the kind of failure."""
    if isinstance(exc, ImportFailed):
        return exc
    if isinstance(exc, (SourceError, EgressRefused)):
        return ImportFailed("remote_refused", str(exc))
    if isinstance(exc, SealError):
        return ImportFailed(
            "credential_unreadable", "the stored credential did not open"
        )
    if isinstance(exc, HTTPException):
        return ImportFailed("intake_refused", _refusal_code(exc))
    if isinstance(exc, (OSError, http.client.HTTPException)):
        return ImportFailed("remote_unreachable", type(exc).__name__)
    logger.exception("source import failed")
    return ImportFailed("failure", type(exc).__name__)


def import_file(worker: Worker, job_id: str, attempt_id: str) -> dict[str, Any]:
    """Run one attempt of a ``SOURCE_IMPORT`` child; :class:`ImportFailed`
    names why it could not finish."""
    try:
        job = worker.jobs.get_job(job_id)
        ours = job.active_attempt_id == attempt_id
        if job.job_type != JobType.SOURCE_IMPORT or not ours:
            raise ImportFailed("superseded", "not the job's running attempt")
        if job.status in TERMINAL_JOB_STATUSES:
            raise ImportFailed("superseded", "the job has ended")
        return _run(worker, job, attempt_id)
    except Exception as exc:  # noqa: BLE001 - one named failure per attempt
        raise named(exc) from None


def list_tree(
    worker: Worker, source_id: str, user: str, project: str, path: str
) -> list[dict[str, Any]]:
    """One directory of a source the caller may see."""
    try:
        _source, adapter = open_adapter(
            worker, source_id, user, project, LISTING_SECONDS
        )
        entries = adapter.list(path)
    except Exception as exc:  # noqa: BLE001 - one named failure
        raise named(exc) from None
    return [
        {
            "name": entry.name,
            "path": entry.path,
            "is_dir": entry.is_dir,
            "size": entry.size,
            "remote_version": entry.version,
            "content_type": entry.content_type,
        }
        for entry in entries
    ]


__all__ = ["ImportFailed", "Worker", "import_file", "list_tree"]
