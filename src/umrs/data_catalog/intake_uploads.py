"""I3: Resumable upload-manifest store.

One ``IntakeUploadManifest`` row per chunked upload. Store factory
mirrors the connectors sync-state pattern: PG when resolvable,
in-memory fallback otherwise (``UMRS_INTAKE_UPLOAD_STORE_BACKEND`` =
``pg`` | ``memory`` | ``auto``, default auto).

Manifest lifecycle::

    uploading -> assembled   (successful complete)
             -> failed       (assembly error, error_note set)
             -> aborted      (owner DELETE; the quota reservation is released)

Wave I-1 (alpha plan 2026-12-20, ADR-115 D-5, ADR-128 D-2/A6): a manifest is
also *the upload record*: an owned bucket and raw key, the declared size and
SHA-256, the part size, an optional batch, the transfer mode, the bytes it
reserved in the disk ledger, and an optional origin (ADR-131 D-4). A manifest
made by the legacy ``target_key``/``expected_parts`` form has no declared
SHA-256 (:attr:`IntakeUploadManifest.is_record` is false).

Wave I-2 (2026-12-20): relay parts go into a native S3 multipart upload in the
record's bucket. ``s3_upload_id`` (migration 0158) names that upload; it is
set once (:meth:`claim_upload_id`). Each received part is added on its own
(:meth:`record_part`), so two parts sent at once never overwrite each other's
entry in ``parts_detail``.

Wave I-3 (2026-12-20): completion, verification and the TTL janitor
(``umrs.api._intake_complete``, ``_intake_verify``, ``_intake_janitor``) move
a record through the states migration 0157 already allows::

    uploading -> verifying   (complete: S3 multipart completed, OBJECT_VERIFY queued)
              -> expired     (TTL janitor: S3 upload aborted, reservation released)
    verifying -> verified    (the reservation settled, then ingest)
              -> mismatch    (the object deleted, the reservation released)

Every such move is a compare-and-set (:meth:`transition`): two processes, or a
restart in between, move a record once.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

STATUS_UPLOADING = "uploading"
STATUS_ASSEMBLED = "assembled"
STATUS_FAILED = "failed"
STATUS_ABORTED = "aborted"
STATUS_VERIFYING = "verifying"
STATUS_VERIFIED = "verified"
STATUS_MISMATCH = "mismatch"
STATUS_EXPIRED = "expired"

_STORE_BACKEND_ENV = "UMRS_INTAKE_UPLOAD_STORE_BACKEND"


@dataclass
class IntakeUploadManifest:
    """One chunked-upload manifest."""

    manifest_id: str
    project_id: str
    target_key: str
    expected_parts: int
    owner: str = ""
    target_bucket: str = ""
    received_parts: list[int] = field(default_factory=list)
    parts_detail: dict[str, Any] = field(default_factory=dict)
    status: str = STATUS_UPLOADING
    final_etag: str | None = None
    size_bytes: int | None = None
    error_note: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    assembled_at: float | None = None
    # -- the upload record (wave I-1, migration 0157) --
    size_declared: int | None = None
    sha256_declared: str = ""
    part_size: int | None = None
    content_type: str | None = None
    batch_id: str | None = None
    mode: str = "relay"
    origin: dict[str, Any] | None = None
    reserved_bytes: int = 0
    client_relpath: str | None = None
    root_label: str | None = None
    client_mtime: float | None = None
    # -- the S3 multipart upload of the relay parts (wave I-2, migration 0158) --
    s3_upload_id: str | None = None

    @property
    def is_record(self) -> bool:
        """An upload record (owner is a user, bytes reserved): made by the
        I-1 create form, or by the transfer worker, whose record gets its
        SHA-256 once the file was read."""
        return bool(self.sha256_declared) or self.is_server_lane

    @property
    def is_server_lane(self) -> bool:
        """The site's transfer worker fetches these bytes (ADR-131 D-6). No
        create body can say so (``_intake_record.require_origin_lane``)."""
        return (self.origin or {}).get("lane") == "server"

    def missing_parts(self) -> list[int]:
        have = set(self.received_parts)
        return [n for n in range(1, self.expected_parts + 1) if n not in have]

    def is_complete(self) -> bool:
        return not self.missing_parts()

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "project_id": self.project_id,
            "owner": self.owner,
            "target_key": self.target_key,
            "target_bucket": self.target_bucket,
            "expected_parts": self.expected_parts,
            "received_parts": list(self.received_parts),
            "missing_parts": self.missing_parts(),
            "parts_detail": dict(self.parts_detail),
            "status": self.status,
            "final_etag": self.final_etag,
            "size_bytes": self.size_bytes,
            "error_note": self.error_note,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "assembled_at": self.assembled_at,
            "state": self.status,
            "bucket": self.target_bucket,
            "key": self.target_key,
            "size": self.size_declared,
            "sha256_declared": self.sha256_declared or None,
            "part_size": self.part_size,
            "content_type": self.content_type,
            "batch_id": self.batch_id,
            "mode": self.mode,
            "origin": dict(self.origin) if self.origin else None,
            "reserved_bytes": self.reserved_bytes,
            "client_relpath": self.client_relpath,
            "root_label": self.root_label,
            "client_mtime": self.client_mtime,
        }


def new_manifest(
    *, project_id: str, target_key: str, expected_parts: int, owner: str
) -> IntakeUploadManifest:
    return IntakeUploadManifest(
        manifest_id=f"ul-{uuid.uuid4().hex[:12]}",
        project_id=project_id,
        owner=owner,
        target_key=target_key,
        expected_parts=expected_parts,
    )


# ── List filters ──────────────────────────────────────────────────────────────

#: list() filter -> manifest attribute (and table column).
_FILTER_COLUMNS = {
    "project_id": "project_id",
    "owner": "owner",
    "bucket": "target_bucket",
    "batch_id": "batch_id",
    "status": "status",
    "key_prefix": "key_prefix",  # a prefix match on target_key
}


def list_filters(**given: Any) -> dict[str, Any]:
    """The non-empty filters of one ``list()`` call, keyed by column; an
    unknown filter is a TypeError (column names never come from a caller)."""
    filters: dict[str, Any] = {}
    for name, value in given.items():
        if name not in _FILTER_COLUMNS:
            raise TypeError(f"unknown intake manifest filter {name!r}")
        if value not in (None, ""):
            filters[_FILTER_COLUMNS[name]] = value
    return filters


def _matches(manifest: IntakeUploadManifest, filters: dict[str, Any]) -> bool:
    for column, value in filters.items():
        if column == "key_prefix":
            if not manifest.target_key.startswith(value):
                return False
        elif getattr(manifest, column) != value:
            return False
    return True


def _where(filters: dict[str, Any]) -> tuple[str, list[Any]]:
    """WHERE clause and parameters; column names come from this module only."""
    clauses: list[str] = []
    params: list[Any] = []
    for column, value in filters.items():
        if column == "key_prefix":
            clauses.append("left(target_key, length(%s)) = %s")
            params.extend([value, value])
        else:
            clauses.append(f"{column} = %s")
            params.append(value)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), params


# ── In-memory store ───────────────────────────────────────────────────────────


class InMemoryIntakeUploadStore:
    """Process-local store (tests + degraded operation)."""

    def __init__(self) -> None:
        self._manifests: dict[str, IntakeUploadManifest] = {}
        self._lock = threading.Lock()

    def create(self, manifest: IntakeUploadManifest) -> str:
        self._manifests[manifest.manifest_id] = manifest
        return manifest.manifest_id

    def get(self, manifest_id: str) -> IntakeUploadManifest | None:
        return self._manifests.get(manifest_id)

    def save(self, manifest: IntakeUploadManifest) -> bool:
        if manifest.manifest_id not in self._manifests:
            return False
        manifest.updated_at = time.time()
        self._manifests[manifest.manifest_id] = manifest
        return True

    def list(
        self, *, project_id: str | None = None, limit: int = 50, **filters: Any
    ) -> list[IntakeUploadManifest]:
        """Newest first; filters: ``owner``, ``bucket``, ``batch_id``,
        ``status``, ``key_prefix`` (and ``project_id``)."""
        wanted = list_filters(project_id=project_id, **filters)
        manifests = [m for m in self._manifests.values() if _matches(m, wanted)]
        manifests.sort(key=lambda m: m.created_at, reverse=True)
        return manifests[:limit]

    def claim_upload_id(self, manifest_id: str, upload_id: str) -> str | None:
        """Set the S3 upload id once; the id the record holds afterwards
        (None when the record is gone or no longer uploading)."""
        with self._lock:
            manifest = self._manifests.get(manifest_id)
            if manifest is None or manifest.status != STATUS_UPLOADING:
                return None
            manifest.s3_upload_id = manifest.s3_upload_id or upload_id
            return manifest.s3_upload_id

    def record_part(
        self, manifest_id: str, part_no: int, detail: dict[str, Any]
    ) -> bool:
        """Add one received part; False when the part is already recorded or
        the record is gone or no longer uploading."""
        with self._lock:
            manifest = self._manifests.get(manifest_id)
            if manifest is None or manifest.status != STATUS_UPLOADING:
                return False
            if str(part_no) in manifest.parts_detail:
                return False
            manifest.parts_detail[str(part_no)] = dict(detail)
            manifest.received_parts = sorted({*manifest.received_parts, part_no})
            manifest.updated_at = time.time()
            return True

    def transition(self, manifest_id: str, from_status: str, **changes: Any) -> bool:
        """Apply *changes* only while the record is *from_status* (wave I-3)."""
        _transition_sets(changes)
        with self._lock:
            manifest = self._manifests.get(manifest_id)
            if manifest is None or manifest.status != from_status:
                return False
            for name, value in changes.items():
                setattr(manifest, name, value)
            manifest.updated_at = time.time()
            return True

    def stale(
        self, *, status: str, before: float, limit: int = 100, min_reserved: int = 0
    ) -> list[IntakeUploadManifest]:
        """Records in *status* untouched since *before* that hold at least
        *min_reserved* bytes, the longest untouched first."""
        found = [
            m
            for m in self._manifests.values()
            if m.status == status
            and m.updated_at < before
            and m.reserved_bytes >= min_reserved
        ]
        found.sort(key=lambda m: m.updated_at)
        return found[:limit]

    def drop_lost_reservations(self, before: float) -> int:
        """Always 0: these records are one process's, so a reservation without
        one here may belong to an upload another process holds."""
        return 0


# ── Postgres store ────────────────────────────────────────────────────────────

_COLUMNS = (
    "manifest_id",
    "project_id",
    "owner",
    "target_key",
    "target_bucket",
    "expected_parts",
    "received_parts",
    "parts_detail",
    "status",
    "final_etag",
    "size_bytes",
    "error_note",
    "created_at",
    "updated_at",
    "assembled_at",
    # 0157 (wave I-1): the upload record
    "size_declared",
    "sha256_declared",
    "part_size",
    "content_type",
    "batch_id",
    "mode",
    "origin",
    "reserved_bytes",
    "client_relpath",
    "root_label",
    "client_mtime",
    # 0158 (wave I-2): the S3 multipart upload of the relay parts
    "s3_upload_id",
)
_SELECT = f"SELECT {', '.join(_COLUMNS)} FROM intake_upload_manifests"
_INSERT = (
    "INSERT INTO intake_upload_manifests "
    "(manifest_id, project_id, owner, target_key, target_bucket, expected_parts, "
    "received_parts, parts_detail, status, created_at, updated_at, size_declared, "
    "sha256_declared, part_size, content_type, batch_id, mode, origin, "
    "reserved_bytes, client_relpath, root_label, client_mtime) "
    "VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, to_timestamp(%s), "
    "to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)"
)


def _insert_params(manifest: IntakeUploadManifest) -> tuple[Any, ...]:
    return (
        manifest.manifest_id,
        manifest.project_id,
        manifest.owner,
        manifest.target_key,
        manifest.target_bucket,
        manifest.expected_parts,
        json.dumps(manifest.received_parts),
        json.dumps(manifest.parts_detail),
        manifest.status,
        manifest.created_at,
        manifest.updated_at,
        manifest.size_declared,
        manifest.sha256_declared or None,
        manifest.part_size,
        manifest.content_type,
        manifest.batch_id,
        manifest.mode,
        json.dumps(manifest.origin) if manifest.origin is not None else None,
        manifest.reserved_bytes,
        manifest.client_relpath,
        manifest.root_label,
        manifest.client_mtime,
    )


class PgIntakeUploadStore:
    """Postgres-backed store (``intake_upload_manifests`` table)."""

    def __init__(self, db_pool: Any) -> None:
        self._pool = db_pool

    def create(self, manifest: IntakeUploadManifest) -> str:
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(_INSERT, _insert_params(manifest))
            conn.commit()
            return manifest.manifest_id
        finally:
            self._pool.putconn(conn)

    def get(self, manifest_id: str) -> IntakeUploadManifest | None:
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(f"{_SELECT} WHERE manifest_id = %s", (manifest_id,))
                row = cur.fetchone()
        finally:
            self._pool.putconn(conn)
        if row is None:
            return None
        return _manifest_from_row(row)

    def save(self, manifest: IntakeUploadManifest) -> bool:
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """UPDATE intake_upload_manifests
                       SET received_parts = %s::jsonb, parts_detail = %s::jsonb,
                           status = %s, final_etag = %s, size_bytes = %s,
                           error_note = %s, reserved_bytes = %s,
                           updated_at = to_timestamp(%s),
                           assembled_at = CASE WHEN %s IS NULL THEN NULL
                                               ELSE to_timestamp(%s) END
                       WHERE manifest_id = %s""",
                    (
                        json.dumps(manifest.received_parts),
                        json.dumps(manifest.parts_detail),
                        manifest.status,
                        manifest.final_etag,
                        manifest.size_bytes,
                        manifest.error_note,
                        manifest.reserved_bytes,
                        manifest.updated_at,
                        manifest.assembled_at,
                        manifest.assembled_at,
                        manifest.manifest_id,
                    ),
                )
                updated = cur.rowcount == 1
            conn.commit()
            return updated
        finally:
            self._pool.putconn(conn)

    def list(
        self, *, project_id: str | None = None, limit: int = 50, **filters: Any
    ) -> list[IntakeUploadManifest]:
        """Newest first; the same filters as the in-memory store."""
        where, params = _where(list_filters(project_id=project_id, **filters))
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"{_SELECT}{where} ORDER BY created_at DESC LIMIT %s",
                    (*params, limit),
                )
                rows = cur.fetchall()
        finally:
            self._pool.putconn(conn)
        return [_manifest_from_row(row) for row in rows]

    def claim_upload_id(self, manifest_id: str, upload_id: str) -> str | None:
        """Set the S3 upload id once (the row lock makes it one winner); the
        id the record holds afterwards, None when it is not uploading."""
        row = self._write_returning(_CLAIM_UPLOAD_ID, (upload_id, manifest_id))
        return None if row is None else row[0]

    def record_part(
        self, manifest_id: str, part_no: int, detail: dict[str, Any]
    ) -> bool:
        """Add one received part in a single UPDATE; False when the part is
        already recorded or the record is not uploading."""
        params = (str(part_no), json.dumps(detail), part_no, manifest_id, str(part_no))
        return self._write_returning(_RECORD_PART, params) is not None

    def transition(self, manifest_id: str, from_status: str, **changes: Any) -> bool:
        """Apply *changes* in one UPDATE guarded by ``status = from_status``
        (wave I-3); False when the record is gone or in another state."""
        sql = (
            "UPDATE intake_upload_manifests SET "
            f"{', '.join(_transition_sets(changes))}, updated_at = now() "
            "WHERE manifest_id = %s AND status = %s RETURNING manifest_id"
        )
        params = (*changes.values(), manifest_id, from_status)
        return self._write_returning(sql, params) is not None

    def stale(
        self, *, status: str, before: float, limit: int = 100, min_reserved: int = 0
    ) -> list[IntakeUploadManifest]:
        """Records in *status* untouched since *before* that hold at least
        *min_reserved* bytes, the longest untouched first."""
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(_STALE, (status, before, min_reserved, limit))
                rows = cur.fetchall()
        finally:
            self._pool.putconn(conn)
        return [_manifest_from_row(row) for row in rows]

    def drop_lost_reservations(self, before: float) -> int:
        """Delete the disk reservations made before *before* that have no
        record (the process stopped between the two writes); how many. It
        runs on this store's own database, where the records are."""
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(_DROP_LOST, (before,))
                dropped = cur.rowcount
            conn.commit()
            return dropped
        finally:
            self._pool.putconn(conn)

    def _write_returning(self, sql: str, params: tuple[Any, ...]) -> Any:
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
            conn.commit()
            return row
        finally:
            self._pool.putconn(conn)


_CLAIM_UPLOAD_ID = """UPDATE intake_upload_manifests
    SET s3_upload_id = COALESCE(s3_upload_id, %s), updated_at = now()
    WHERE manifest_id = %s AND status = 'uploading'
    RETURNING s3_upload_id"""

_RECORD_PART = """UPDATE intake_upload_manifests
    SET parts_detail = parts_detail || jsonb_build_object(%s::text, %s::jsonb),
        received_parts = (
            SELECT jsonb_agg(n ORDER BY n) FROM (
                SELECT DISTINCT value::int AS n
                FROM jsonb_array_elements_text(received_parts || to_jsonb(%s::int))
            ) AS parts
        ),
        updated_at = now()
    WHERE manifest_id = %s AND status = 'uploading' AND NOT (parts_detail ? %s)
    RETURNING manifest_id"""


_STALE = (
    f"{_SELECT} WHERE status = %s AND updated_at < to_timestamp(%s) "
    "AND reserved_bytes >= %s ORDER BY updated_at LIMIT %s"
)

_DROP_LOST = """DELETE FROM user_disk_reservations AS held
    WHERE held.created_at < to_timestamp(%s) AND NOT EXISTS (
        SELECT 1 FROM intake_upload_manifests
        WHERE manifest_id = held.reservation_id)"""

#: The columns a transition may set (column names never come from a caller).
_TRANSITION_COLUMNS = {
    "status": "status = %s",
    "final_etag": "final_etag = %s",
    "size_bytes": "size_bytes = %s",
    "reserved_bytes": "reserved_bytes = %s",
    "error_note": "error_note = %s",
    "sha256_declared": "sha256_declared = %s",
    "assembled_at": "assembled_at = to_timestamp(%s)",
}


def _transition_sets(changes: dict[str, Any]) -> list[str]:
    """The SET clauses of *changes*; an unknown column is a TypeError."""
    unknown = set(changes) - set(_TRANSITION_COLUMNS)
    if unknown or not changes:
        raise TypeError(f"bad intake transition columns {sorted(unknown)}")
    return [_TRANSITION_COLUMNS[name] for name in changes]


def _json_value(value: Any, empty: Any) -> Any:
    if value is None:
        return empty
    return json.loads(value) if isinstance(value, str) else value


def _optional_epoch(value: Any) -> float | None:
    return _ts_to_epoch(value) if value else None


def _manifest_from_row(row: Any) -> IntakeUploadManifest:
    values = dict(zip(_COLUMNS, row, strict=True))
    values["received_parts"] = list(_json_value(values["received_parts"], []))
    values["parts_detail"] = dict(_json_value(values["parts_detail"], {}))
    values["origin"] = _json_value(values["origin"], None)
    for text in ("owner", "target_bucket", "sha256_declared"):
        values[text] = values[text] or ""
    values["mode"] = values["mode"] or "relay"
    values["reserved_bytes"] = int(values["reserved_bytes"] or 0)
    values["created_at"] = _ts_to_epoch(values["created_at"])
    values["updated_at"] = _ts_to_epoch(values["updated_at"])
    values["assembled_at"] = _optional_epoch(values["assembled_at"])
    return IntakeUploadManifest(**values)


def _ts_to_epoch(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(value.timestamp())


# ── Factory ───────────────────────────────────────────────────────────────────


def build_default_store(db_pool: Any = None) -> Any:
    """Resolve the active store per env configuration."""
    backend = os.getenv(_STORE_BACKEND_ENV, "auto").lower()
    if backend == "memory":
        return InMemoryIntakeUploadStore()

    from ..shared.pg import resolve_satellite_pool

    pool = resolve_satellite_pool(backend, db_pool, "Intake upload manifests")
    if pool is not None:
        logger.info("Intake upload manifests: using Postgres store")
        return PgIntakeUploadStore(pool)

    if backend == "pg":
        raise RuntimeError("UMRS_INTAKE_UPLOAD_STORE_BACKEND=pg but no pool resolvable")
    logger.warning("Intake upload manifests: Postgres unavailable, in-memory fallback")
    return InMemoryIntakeUploadStore()


__all__ = [
    "STATUS_ABORTED",
    "STATUS_ASSEMBLED",
    "STATUS_EXPIRED",
    "STATUS_FAILED",
    "STATUS_MISMATCH",
    "STATUS_UPLOADING",
    "STATUS_VERIFIED",
    "STATUS_VERIFYING",
    "InMemoryIntakeUploadStore",
    "IntakeUploadManifest",
    "PgIntakeUploadStore",
    "build_default_store",
    "new_manifest",
]
