"""Durable KNOWLEDGE_INGEST / KNOWLEDGE_UNDERSTAND job backends.

No imports from ``umrs.api`` or ``umrs.server`` — only stdlib + knowledge/
modules.

Backends:
  - ``KnowledgeIngestBackend``   -> resolve sources → S3 artifacts
  - ``KnowledgeUnderstandBackend`` -> parse artifacts → KnowledgeIR → graph
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from umrs.knowledge.artifact_storage import ArtifactStorage
    from umrs.knowledge.embedding_spaces import EmbeddingSpace

import boto3

# Re-export KnowledgeExportResult for consumers that need it.
from ..knowledge import canonical_identity
from ..knowledge.bundle_export import KnowledgeExportResult
from ..knowledge.text_embedder import TEXT_EMBEDDER_ENV, configured_text_embedder
from . import knowledge_media_chain as media_chain
from . import knowledge_ocr_chain as ocr_chain
from .models import Job, JobAttempt, JobType
from .scheduler import OrchestratorBackend

logger = logging.getLogger(__name__)

# 2.0.0 (ADR-116 D-2): whole-document windowed extraction. The
# already-understood probe compares this version, so a bump re-extracts.
_KNOWLEDGE_EXTRACTOR_VERSION = "2.0.0"


# ── Events ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class KnowledgeEvent:
    """Audit-logged event for knowledge operations."""

    event_type: str  # create | ingest | verify | skip | fail
    job_id: str
    attempt_id: str
    artifact_id: str | None = None
    ir_id: str | None = None
    source_ref: str | None = None
    details: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            object.__setattr__(
                self, "timestamp", datetime.now(timezone.utc).isoformat()
            )

    def emit(self) -> KnowledgeEvent:
        """Log and return self for chaining; also feed the SSE project feed."""
        payload = {"event": self.event_type, "job_id": self.job_id}
        if self.artifact_id:
            payload["artifact_id"] = self.artifact_id
        if self.ir_id:
            payload["ir_id"] = self.ir_id
        if self.source_ref:
            payload["source_ref"] = self.source_ref
        if self.details:
            payload["details"] = self.details
        logger.info("KnowledgeEvent [%s]: %s", self.event_type, payload)
        # SSE producer (was unwired — audit follow-up): project-scoped fan-out
        # when the embedding backend set its project context; skips silently
        # otherwise (fail closed). events_sse imports this module at top
        # level, so the import here must stay runtime-local.
        try:
            from umrs.knowledge import events_sse

            events_sse.emit(self)
        except Exception:  # noqa: BLE001, S110 — SSE must never break a job
            pass
        return self


# ── Result DTOs ──────────────────────────────────────────────────────────────


@dataclass
class KnowledgeIngestResult:
    """Result of a KNOWLEDGE_INGEST job attempt."""

    artifact_ids: list[str] = field(default_factory=list)
    failed_items: list[dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    degraded_reason: str = ""
    # S-W5b: what OCR did not read, each with its reason (knowledge_ocr_chain).
    skipped_stages: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class KnowledgeUnderstandResult:
    """Result of a KNOWLEDGE_UNDERSTAND job attempt."""

    ir_ids: list[str] = field(default_factory=list)
    nodes_created: int = 0
    edges_created: int = 0
    already_ir: int = 0  # Skipped (idempotent)
    # Rows minted without bytes (rag://, loop:): nothing to understand.
    no_object: int = 0
    failed_items: list[dict[str, Any]] = field(default_factory=list)
    # V-09/D-35: skills compiled from the understood IRs as pending_review
    # proposals (never auto-approved; registered disabled in the registry).
    compiled_skill_count: int = 0
    degraded: bool = False
    degraded_reason: str = ""
    # Texts past READ_CAP understood from their first MiB, each named
    # ({artifact_id, reason}): per artifact, never a degraded run (memfix #5).
    partial_reads: list[dict[str, Any]] = field(default_factory=list)
    # ADR-116: notes that name what the run used without degrading it (the
    # vocabulary fallback, the entity-resolution leg).
    extract_notes: list[str] = field(default_factory=list)
    # ADR-116 D-7: proposed same_as edges written at the end of the run.
    same_as_proposed: int = 0
    # ADR-118 D-7: established rows an agent's job left as they were. A
    # document it left whole counts as one, and kept_documents says why.
    established_kept: int = 0
    kept_documents: list[dict[str, Any]] = field(default_factory=list)
    # S-W5b: scanned PDFs, not read ({artifact_id, reason, ...}) or sent to an
    # OCR job of their own ({artifact_id, job_id}); neither is a failed item.
    skipped_stages: list[dict[str, Any]] = field(default_factory=list)
    ocr_jobs: list[dict[str, Any]] = field(default_factory=list)
    # Media the embed job encodes: nothing to understand (knowledge_media_chain).
    media: int = 0


@dataclass
class KnowledgeEmbedResult:
    """Result of a KNOWLEDGE_EMBED job attempt."""

    nodes_embedded: int = 0
    # Artifacts with no decodable text, or whose established chunks an agent's
    # job left alone (ADR-118 D-7).
    skipped: int = 0
    failed_items: list[dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    degraded_reason: str = ""
    # ADR-093 D-11: chunks a re-chunk left behind and deleted (with their
    # vectors), and artifacts the per-artifact chunk cap truncated.
    chunks_removed: int = 0
    chunks_truncated: int = 0
    # Vectors of rewritten chunks that another model name held in the same
    # space, or that recorded the text the chunk had before (integrator).
    vectors_removed: int = 0
    # ADR-118 D-7: established chunks the store kept, vector included.
    established_kept: int = 0
    # Artifacts whose text was read only up to _embed_read_bytes (cycle-3 P1):
    # their last chunks may end at the cut, so they are not written.
    cut_texts: set[str] = field(default_factory=set)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_project(job: Job) -> str:
    """The project a knowledge job acts on: its own row's, verified at
    submit. A ``spec.project_id`` naming another project is ignored (and
    logged): every backend read it first, so a caller verified for A ran
    ingest, understand, embed, verify, export and benchmark jobs in B's
    graph (cycle-3 memfix N7). POST /umrs/jobs refuses such a spec; this
    is the run-time half. A job with no project of its own fails by name."""
    own = str(getattr(job, "project_id", "") or "").strip()
    named = str((getattr(job, "spec", None) or {}).get("project_id") or "").strip()
    if named and named != own:
        logger.warning(
            "job %s: spec.project_id %r ignored; it runs in its own project %r",
            getattr(job, "job_id", "?"),
            named,
            own,
        )
    if not own:
        raise ValueError(
            "a knowledge job runs in its own project and this job has none"
        )
    return own


def _fire_coroutine(coro: Any, label: str = "") -> None:
    """Run a coroutine from sync code, respecting the ambient loop.

    In a plain sync context, runs via asyncio.run(). Inside a running loop
    (e.g. the JobService engine thread), schedules as a fire-and-forget task
    instead of calling asyncio.run(), which would raise
    "asyncio.run() cannot be called from a running event loop".
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return

    async def _swallow() -> None:
        try:
            await coro
        except Exception:
            logger.warning("background task %s failed", label, exc_info=True)

    asyncio.get_running_loop().create_task(_swallow())


def _run_coroutine_sync(coro: Any, label: str = "") -> Any:
    """Run a coroutine from sync code and return its result.

    Without a running loop, uses ``asyncio.run`` (unchanged behaviour).
    With a running loop (e.g. when the post-completion hook fires from the
    JobService engine), executes the coroutine on a dedicated helper thread
    with its own event loop — calling ``asyncio.run`` in the engine thread
    would raise "asyncio.run() cannot be called from a running event loop".
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    outcome: dict[str, Any] = {}

    def _runner() -> None:
        try:
            outcome["value"] = asyncio.run(coro)
        except Exception as exc:  # noqa: BLE001 — re-raised below
            outcome["error"] = exc

    worker = threading.Thread(target=_runner, name=f"krc-{label}"[:20], daemon=True)
    worker.start()
    worker.join(timeout=120)
    if worker.is_alive():
        raise RuntimeError(f"coroutine {label!r} timed out")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _resolve_knowledge_dsn() -> str:
    """Resolve the knowledge PG DSN with durable-jobs-pool parity.

    Precedence: UMRS_DATA_CATALOG_DB / DATABASE_URL (full DSN), otherwise the
    component vars the jobs pool uses (DB_HOST/DB_PORT/UMRS_JOBS_DB/
    POSTGRES_*/DB_SUPERUSER*).  Mirrors api._asyncpg_pool._resolve_knowledge_dsn;
    duplicated locally because this module must not import from umrs.api.

    Returns "" when no database configuration is present at all: the
    component-var fallback requires at least one component env var, so
    unconfigured environments keep the previous "no pool" degradation
    semantics instead of fabricating a localhost DSN.
    """
    for var in ("UMRS_DATA_CATALOG_DB", "DATABASE_URL"):
        dsn = os.getenv(var, "")
        if dsn:
            return dsn
    component_vars = (
        "DB_HOST",
        "DB_PORT",
        "UMRS_JOBS_DB",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "DB_SUPERUSER",
        "DB_SUPERUSER_PASSWORD",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
    )
    if not any(os.getenv(var) for var in component_vars):
        return ""
    host = os.getenv("DB_HOST", "127.0.0.1")
    port = os.getenv("DB_PORT", os.getenv("POSTGRES_PORT", "5432"))
    name = os.getenv("UMRS_JOBS_DB", os.getenv("POSTGRES_DB", "umrs_db"))
    user = os.getenv("DB_SUPERUSER", os.getenv("POSTGRES_USER", "postgres"))
    password = os.getenv(
        "DB_SUPERUSER_PASSWORD", os.getenv("POSTGRES_PASSWORD", "postgres")
    )
    return f"postgresql://{user}:{password}@{host}:{port}/{name}"


def _resolve_bucket(job_spec: dict[str, Any] | None = None) -> str:
    """Resolve the data bucket: job spec > UMRS_DATA_S3_BUCKET > S3_BUCKET > default."""
    if job_spec and job_spec.get("bucket"):
        return str(job_spec["bucket"])
    return os.getenv("UMRS_DATA_S3_BUCKET") or os.getenv("S3_BUCKET") or "umrs-data"


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_summary(parsed: dict[str, Any]) -> str:
    """Build a short summary string from a parsed code result."""
    parts: list[str] = []
    if parsed.get("modules"):
        parts.append(f"{len(parsed['modules'])} module(s)")
    if parsed.get("classes"):
        parts.append(f"{len(parsed['classes'])} class(es)")
    if parsed.get("functions"):
        parts.append(f"{len(parsed['functions'])} function(s)")
    if parsed.get("algorithms"):
        parts.append(f"{len(parsed['algorithms'])} algorithm(s)")
    if parsed.get("kernels"):
        parts.append(f"{len(parsed['kernels'])} kernel(s)")
    return " | ".join(parts) if parts else "no structure extracted"


async def _created_pool() -> Any:
    """An INITIALIZED asyncpg pool for the knowledge database, or None (no
    DSN, or the pool could not be created). The removed sync ``_get_pool()``
    returned an un-awaited ``create_pool`` that was never initialized: KNOWLEDGE_EXPORT,
    KNOWLEDGE_VERIFY and the domain benchmark failed every attempt on it, and
    their ``finally`` then raised ``'Pool' object has no attribute
    'wait_closed'`` over the real error (found 2026-10-12, ADR-093 S8)."""
    dsn = _resolve_knowledge_dsn()
    if not dsn:
        return None
    try:
        import asyncpg

        from umrs.shared.pg_settings import asyncpg_pool_kwargs

        return await asyncpg.create_pool(
            dsn=dsn,
            **asyncpg_pool_kwargs("knowledge-adapters", init=_init_json_codecs),
        )
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning("Knowledge asyncpg pool unavailable: %s", exc)
        return None


async def _close_pool(pool: Any) -> None:
    """Close a pool from ``_created_pool``; a failed close never masks the
    caller's own result or error."""
    if pool is None:
        return
    try:
        closing = pool.close()
        if inspect.isawaitable(closing):
            await closing
    except Exception:  # noqa: BLE001, S110 — closing is best-effort
        pass


@asynccontextmanager
async def _open_pool() -> Any:
    """Yield an initialized asyncpg pool bound to the caller's event loop.

    asyncpg pools must be created — and fully consumed and closed — inside ONE
    event loop: a pool built by a sync ``create_pool`` call is never initialized,
    so every fetch raises InterfaceError('pool is not initialized') (silently
    swallowed by the collectors' guards).  All async consumers use this helper
    and keep every DB operation inside its body.

    The pool is codec-aware: without codecs, asyncpg hands jsonb values out as
    ``str`` and REJECTS dict parameters for jsonb columns (DataError),
    which silently killed provenance/graph writes.
    """
    pool = None
    dsn = _resolve_knowledge_dsn()
    if dsn:
        try:
            import asyncpg

            from umrs.shared.pg_settings import asyncpg_pool_kwargs

            pool = await asyncpg.create_pool(
                dsn=dsn,
                **asyncpg_pool_kwargs("knowledge-adapters", init=_init_json_codecs),
            )
        except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
            logger.warning("Knowledge asyncpg pool unavailable: %s", exc)
            pool = None
    try:
        yield pool
    finally:
        if pool is not None:
            try:
                await pool.close()
            except Exception:  # noqa: BLE001, S110
                pass
            try:
                await pool.wait_closed()
            except Exception:  # noqa: BLE001, S110
                pass


async def _init_json_codecs(conn: Any) -> None:
    """Register symmetric JSON/JSONB codecs on an ad-hoc pool connection.

    ``dict`` values encode to JSON on write; jsonb values decode back to dict
    on read. ``_parse_metrics_jsonb`` deliberately stays in place: it remains
    the defensive fallback for pools/paths outside this helper.
    """
    for typename in ("json", "jsonb"):
        await conn.set_type_codec(
            typename,
            encoder=json.dumps,
            decoder=json.loads,
            schema="pg_catalog",
        )


def _resolve_s3_credentials() -> tuple[str, str]:
    """Resolve S3 credentials: env first, then the platform admin s3cfg.

    Deployed umrs-front containers carry only S3_SECRET_KEY (+ the mounted
    admin s3cfg at ``UMRS_ADMIN_S3_CONFIGURATION_FILE``); S3_ACCESS_KEY is
    absent, so job-side S3 clients must not fail to resolve.
    Returns ``(access_key, secret_key)`` — empty strings when unresolvable.
    """
    access = os.getenv("S3_ACCESS_KEY", "")
    secret = os.getenv("S3_SECRET_KEY", "")
    if access and secret:
        return access, secret
    cfg_file = os.getenv("UMRS_ADMIN_S3_CONFIGURATION_FILE", "/etc/umrs/s3cfg")
    try:
        import configparser

        p = configparser.ConfigParser()
        p.read(cfg_file)
        access = access or p.get("default", "access_key", fallback="")
        secret = secret or p.get("default", "secret_key", fallback="")
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning("s3cfg credential resolution failed: %s", exc)
    return access, secret


def _build_s3_client(job_spec: dict[str, Any]) -> tuple[Any, str]:
    """Build the job's S3 client, honoring an ADR-077 project binding.

    Returns ``(client_or_None, bucket)`` — None client means S3 unavailable
    and callers must fail the item explicitly (never fall back silently).
    """
    project_id = str((job_spec or {}).get("project_id") or "").strip()
    if project_id:
        from umrs.shared.storage.project_storage import project_s3_config

        # Do not catch ProjectStorageUnavailable here: a project whose
        # binding cannot be read must never fall through to the default store.
        bound = project_s3_config(project_id)
        if bound is not None:
            return bound.get_client(), bound.bucket

    from botocore.config import Config as BotoConfig

    bucket = _resolve_bucket(job_spec)
    access_key, secret_key = _resolve_s3_credentials()
    try:
        client = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://localhost:9000"),
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=os.getenv("S3_REGION", "us-east-1"),
            config=BotoConfig(
                signature_version="s3v4", s3={"addressing_style": "path"}
            ),
            use_ssl=os.getenv("S3_USE_SSL", "false").lower() == "true",
        )
        client.list_buckets()
        return client, bucket
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning("S3 unavailable for understand fetch: %s", exc)
        return None, bucket


def _object_ref(bucket: str, source_ref: str) -> tuple[str, str]:
    """``(bucket, key)`` a source_ref names.

    The upload facade records ``s3://<bucket>/<key>`` (api/knowledge_upload.py)
    while other producers record a bare key. Passing the URI as the key made
    every `r4 knowledge upload` fail with NoSuchKey: understand produced
    nothing and embed requeued forever (measured 2026-10-09).
    """
    if source_ref.startswith("s3://"):
        named, _, key = source_ref[len("s3://") :].partition("/")
        return named, key
    return bucket, source_ref


def _readable_ref(s3_client: Any, source_ref: str) -> bool:
    return (
        s3_client is not None and bool(source_ref) and not names_no_object(source_ref)
    )


def _log_fetch_failure(key: str, exc: Exception) -> None:
    if _missing_object_error(exc):
        # Typed by the caller ("document content missing"); not a store fault.
        logger.info("document content missing for %s: the stored object is gone", key)
    else:
        logger.warning("S3 fetch failed for %s: %s", key, exc)


def _fetch_artifact_bytes(s3_client: Any, bucket: str, source_ref: str) -> bytes | None:
    """Download real artifact bytes from S3 by source_ref key, WHOLE.

    Returns None when unreadable — callers record the failure explicitly;
    we never substitute the content_hash hex string for content. The
    knowledge chain reads through :func:`_stream_artifact` (ingest) and
    :func:`_read_bounded` (understand, embed, retrieval) instead: a whole
    read of a 400 MiB upload took UMRS peak RSS past 3 GB (cycle-3 P1).
    """
    if not _readable_ref(s3_client, source_ref):
        return None
    bucket, key = _object_ref(bucket, source_ref)
    try:
        return s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        _log_fetch_failure(key, exc)
        return None


def _fetch_artifact_prefix(
    s3_client: Any, bucket: str, source_ref: str, limit: int
) -> tuple[bytes, int] | None:
    """``(the object's first *limit* bytes, the object's size)`` by a ranged
    GET, or None when unreadable. A store that ignores the range answers the
    whole object: only *limit* + 1 bytes of it are read."""
    if not _readable_ref(s3_client, source_ref):
        return None
    bucket, key = _object_ref(bucket, source_ref)
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{limit - 1}")
        data = obj["Body"].read(limit + 1)
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        if _error_code(exc) == "InvalidRange":  # a range over an empty object
            return b"", 0
        _log_fetch_failure(key, exc)
        return None
    return data[:limit], max(_object_size(obj), len(data))


def _object_size(obj: dict[str, Any]) -> int:
    """The whole object's size: a ranged answer names it in ``ContentRange``
    (``bytes 0-9/42``), a whole one in ``ContentLength``."""
    total = str(obj.get("ContentRange") or "").rpartition("/")[2]
    return int(total) if total.isdigit() else int(obj.get("ContentLength") or 0)


def _error_code(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    error = response.get("Error", {}) if isinstance(response, dict) else {}
    return str(error.get("Code", ""))


# The understand job reads an artifact whole up to canonical_identity.READ_CAP
# (64 MiB: code parses and graph-JSON imports need all of it); past that, a
# text is understood from its first MiB (the excerpt and the LLM extraction
# read 9000 characters at most) and the run says so (cycle-3 P1).
_UNDERSTAND_PREFIX_BYTES = 1 << 20


@dataclass(frozen=True)
class _Bounded:
    """What a bounded read kept of an artifact: ``content`` (None: refused,
    ``refused`` says why), the object's ``size``, and whether a text was
    ``cut`` short of it."""

    content: bytes | None
    size: int
    cut: bool = False
    refused: str = ""


def _read_bounded(
    s3_client: Any,
    bucket: str,
    source_ref: str,
    name: str,
    *,
    limit: int,
    whole_text_max: int,
) -> _Bounded | None:
    """An artifact's bytes, never more than the reader uses: its first
    *limit* bytes; the whole object when it is a text of at most
    *whole_text_max* bytes, or a binary document (PDF, PPTX: extraction
    needs every byte) within READ_CAP. A larger binary document is streamed
    to a file on disk and its extracted text is the content
    (:func:`_extract_spooled`). None when unreadable. ``name`` is the
    artifact's source name; without one, any zip may be a PPTX."""
    from umrs.knowledge.extract import _is_binary_document_bytes

    got = _fetch_artifact_prefix(s3_client, bucket, source_ref, limit)
    if got is None:
        return None
    head, size = got
    if size <= len(head):
        return _Bounded(head, size)
    binary = _is_binary_document_bytes(name, head) or (
        not name and head.startswith(b"PK\x03\x04")
    )
    if size <= (canonical_identity.READ_CAP if binary else whole_text_max):
        whole = _fetch_artifact_bytes(s3_client, bucket, source_ref)
        return None if whole is None else _Bounded(whole, len(whole))
    if binary:
        return _extract_spooled(s3_client, bucket, source_ref, head, size, name)
    return _Bounded(_whole_utf8(head), size, cut=True)


_NO_EXTRACTABLE_TEXT = (
    "document with no extractable text (a scanned PDF? its OCR text, when the "
    "site serves OCR, is a document of its own)"
)
# A binary document past READ_CAP is extracted from a file on disk up to
# this size (the knowledge upload cap is 512 MiB); past it, it fails by name.
_DOCUMENT_SPOOL_MAX = 1 << 30
_SPOOL_DIR_ENV = "UMRS_KNOWLEDGE_SPOOL_DIR"  # unset: the system temp dir


def _spooled_document_kind(head: bytes, name: str) -> str:
    if head.startswith(b"%PDF"):
        return "pdf"
    if name.lower().endswith(".docx"):
        return "docx"
    if name.lower().endswith(".xlsx"):
        return "xlsx"
    return "pptx"


def _extract_spooled(
    s3_client: Any,
    bucket: str,
    source_ref: str,
    head: bytes,
    size: int,
    name: str = "",
) -> _Bounded | None:
    """A PDF or Office document past READ_CAP, streamed to a temporary file
    in parts and its text extracted from there, so its bytes stay on disk: an
    80 MiB thesis that understand and embed used to read whole was refused by
    name after cycle-3 P1, though the upload takes 512 MiB (cycle-3 memfix #2).
    The content is the extracted text (bounded by the extractor's page and
    character caps); none is a named refusal; None when unreadable."""
    if size > _DOCUMENT_SPOOL_MAX:
        return _Bounded(None, size, refused=_too_large_to_extract(size))
    from umrs.knowledge.office_extract import extract_office_file

    spool_dir = os.environ.get(_SPOOL_DIR_ENV) or None
    name = name or source_ref
    kind = _spooled_document_kind(head, name)
    try:
        with tempfile.TemporaryFile(dir=spool_dir) as spool:
            if not _spool_object(s3_client, bucket, source_ref, spool):
                return None
            spool.seek(0)
            if kind in {"docx", "xlsx"}:
                text, _tags = extract_office_file(kind, spool)
            else:
                from umrs.data_catalog.extract import extract_document_file

                text, _tags = extract_document_file(kind, spool, spool_dir=spool_dir)
    except OSError as exc:  # the spool disk, not the store: retried, not refused
        _log_spool_failure(spool_dir, source_ref, exc)
        return None
    if not text.strip():
        return _Bounded(None, size, refused=_NO_EXTRACTABLE_TEXT)
    return _Bounded(text.encode("utf-8"), size)


class _SpoolWriteError(OSError):
    """A write to the spool file failed (a full or read-only spool disk)."""


def _spool_object(s3_client: Any, bucket: str, source_ref: str, spool: Any) -> bool:
    """Copy a stored object into *spool* in parts; False when unreadable.
    A failed write raises :class:`_SpoolWriteError`: it is the spool disk,
    not the store (it was logged as "S3 fetch failed")."""
    bucket, key = _object_ref(bucket, source_ref)
    try:
        body = s3_client.get_object(Bucket=bucket, Key=key)["Body"]
        for part in iter(lambda: body.read(_STREAM_PART_BYTES), b""):
            _write_spool(spool, part)
    except _SpoolWriteError:
        raise
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        _log_fetch_failure(key, exc)
        return False
    return True


def _write_spool(spool: Any, part: bytes) -> None:
    try:
        spool.write(part)
    except OSError as exc:
        raise _SpoolWriteError(exc.errno, exc.strerror or str(exc)) from exc


def _log_spool_failure(spool_dir: str | None, source_ref: str, exc: OSError) -> None:
    """A spool dir that is missing, unwritable or full fails only the
    document being extracted, transiently (fixverify memfix-r3: it raised
    out of the bounded read and failed the whole understand or embed run)."""
    logger.warning(
        "knowledge document spool failed for %s in %s (%s): %s",
        source_ref,
        spool_dir or tempfile.gettempdir(),
        _SPOOL_DIR_ENV,
        exc,
    )


def _mib(size: int) -> str:
    return f"{size / (1 << 20):.1f} MiB"


def _too_large_to_extract(size: int) -> str:
    return (
        f"document too large to extract its text ({_mib(size)}; documents are "
        f"extracted up to {_mib(_DOCUMENT_SPOOL_MAX)})"
    )


def _whole_utf8(data: bytes) -> bytes:
    """*data* without the multi-byte character a cut split (a ranged read
    ends anywhere; strict decoders would refuse the whole text over it)."""
    for back in range(1, min(4, len(data)) + 1):
        byte = data[-back]
        if byte < 0x80:
            return data
        if byte >= 0xC0:  # the lead byte of the last character
            width = 2 if byte < 0xE0 else 3 if byte < 0xF0 else 4
            return data if back >= width else data[:-back]
    return data


def _source_name(src: dict[str, Any]) -> str:
    return str((src.get("metadata") or {}).get("source_name") or "")


# Ingest reads a staged object once, in parts of this size: it hashes the
# bytes, stamps their canonical identity and keeps the head that decides the
# kind; the copy itself is server side (ArtifactStorage.copy_artifact).
_STREAM_PART_BYTES = 1 << 20
_HEAD_BYTES = 8192  # _modality reads 8 KiB at most


@dataclass(frozen=True)
class _StreamedObject:
    """One pass over a stored object: where it is and what ingest keeps."""

    bucket: str
    key: str
    etag: str
    content_hash: str
    md5: str
    size: int
    head: bytes
    identity: canonical_identity.CanonicalIdentity


def _stream_artifact(
    s3_client: Any, bucket: str, source_ref: str
) -> _StreamedObject | None:
    """Read an object once in parts, never whole; None when unreadable."""
    if not _readable_ref(s3_client, source_ref):
        return None
    bucket, key = _object_ref(bucket, source_ref)
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        return _digest_body(obj, bucket, key)
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        _log_fetch_failure(key, exc)
        return None


def _digest_body(obj: dict[str, Any], bucket: str, key: str) -> _StreamedObject:
    body = obj["Body"]
    digest = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    identity = canonical_identity.IdentityStream()
    head, size = b"", 0
    for part in iter(lambda: body.read(_STREAM_PART_BYTES), b""):
        digest.update(part)
        md5.update(part)
        identity.feed(part)
        size += len(part)
        head += part[: max(_HEAD_BYTES - len(head), 0)]
    return _StreamedObject(
        bucket=bucket,
        key=key,
        etag=str(obj.get("ETag") or ""),
        content_hash=digest.hexdigest(),
        md5=md5.hexdigest(),
        size=size,
        head=head,
        identity=identity.identity(),
    )


# Rows minted without bytes name no object in artifact storage: RAG corpus
# rows (``rag://<document_id>``; the RAG service holds their text) and loop
# findings (``loop:<loop>#iteration-<n>``). A GET for them is a guaranteed
# NoSuchKey: on umrs-server-octopus every understand pass over a project
# with a legacy RAG corpus logged one "S3 fetch failed" warning per row
# (ops-watch #522/#523, 2026-10-21: 211 in one window) and failed the rows.
_NO_OBJECT_PREFIXES = ("rag://", "loop:")


def names_no_object(source_ref: str) -> bool:
    """Whether ``source_ref`` is a reference minted without bytes (rag://,
    loop:), so there is nothing to fetch. An empty reference is not one:
    that row is broken, and its read fails by name."""
    return source_ref.startswith(_NO_OBJECT_PREFIXES)


def _missing_object_error(exc: Exception) -> bool:
    """Whether an object-store error says the object does not exist."""
    return _error_code(exc) in _MISSING_OBJECT_CODES


# Object-store answers that mean the object is gone, not that the store is
# unreachable (ADR-093 D-11, 2026-10-11: a permanent embed failure).
_MISSING_OBJECT_CODES = frozenset({"NoSuchKey", "NoSuchBucket", "404", "NotFound"})


def _object_gone(s3_client: Any, bucket: str, source_ref: str) -> bool:
    """After a failed fetch: whether the object is gone for good (an empty
    reference, or the store answers that the key does not exist). Any other
    answer — unreachable, denied, a probe that raises otherwise — is
    transient, so the artifact is retried."""
    if not source_ref or names_no_object(source_ref):
        return True
    if s3_client is None:
        return False
    if source_ref.startswith("s3://"):
        bucket, _, source_ref = source_ref[len("s3://") :].partition("/")
    try:
        s3_client.head_object(Bucket=bucket, Key=source_ref)
    except Exception as exc:  # noqa: BLE001 — classified, never raised
        return _missing_object_error(exc)
    return False


def _content_missing(source_ref: str) -> str:
    """The typed "document content missing" reason for a row whose bytes are
    not in artifact storage, permanently (ops-watch #522/#523)."""
    if not source_ref:
        return "document content missing: the row names no source_ref"
    if names_no_object(source_ref):
        return (
            f"document content missing: {source_ref} names no stored object "
            "(RAG corpus and loop-finding rows carry no bytes)"
        )
    return f"document content missing: the stored object {source_ref} is gone"


# ── The graph a run names for its outputs (plan slice K5) ───────────────────

#: Spec key of a job in the ingest chain of a run that names its graph: the
#: job checks again, before it writes, that the run's owner may write it.
_RUN_GRAPH_KEY = "run_graph"
#: Spec key of the ingest job of such a run: the attempt, workflow and step
#: that made the outputs, which the job records once it may write the graph.
_PRODUCED_BY_KEY = "produced_by"


def _graph_fields(job: Any) -> dict[str, Any]:
    """The target graph a chained job inherits (0069; '' = the project's
    default graph), and whether a run named it."""
    spec = job.spec
    named = {_RUN_GRAPH_KEY: True} if spec.get(_RUN_GRAPH_KEY) else {}
    return {"graph_id": spec.get("graph_id", ""), **named}


def _check_run_graph(job: Any) -> None:
    """Raise when *job*'s owner may no longer write its ``spec.graph_id``.
    The outputs then go to no graph: the default graph has other readers."""
    from umrs.knowledge.run_graph import RunGraphRefused, writable_run_graph

    from .service import get_job_service

    graph_id = str(job.spec["graph_id"])
    try:
        writable_run_graph(
            get_job_service().db_pool,
            graph_id,
            user_id=str(job.user_id),
            project_id=job_project(job),
        )
    except RunGraphRefused as refused:
        raise RunGraphRefused(
            refused.code.split(".", 1)[1],
            f"{refused.code}: {refused}; nothing more is added to it or to another "
            "graph. The run keeps its outputs; an admin can retry this job",
        ) from refused


async def _require_run_graph(job: Any) -> None:
    """:func:`_check_run_graph` for a job of a run that named its graph."""
    if job.spec.get(_RUN_GRAPH_KEY):
        await asyncio.to_thread(_check_run_graph, job)


# ── Backend Protocol ─────────────────────────────────────────────────────────

from .monitor import AttemptCheckResult, BackendStatusChecker

# ── KnowledgeIngestBackend ──────────────────────────────────────────────────


class KnowledgeIngestBackend(OrchestratorBackend):
    """Resolve sources → S3 artifacts. Tracks partial failures."""

    def __init__(self) -> None:
        self._s3_client: Any = None
        self._bucket: str = ""

    @property
    def backend_name(self) -> str:
        return "knowledge_ingest"

    def _init_s3(self, job_spec: dict[str, Any]) -> None:
        """Resolve the store for every job so binding changes fail closed."""
        self._s3_client, self._bucket = _build_s3_client(job_spec)

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        source_refs: list[dict[str, Any]] = job.spec.get("sources", [])
        if not source_refs:
            raise ValueError("knowledge_ingest requires spec.sources")

        project_id = job_project(job)
        self._init_s3({**job.spec, "project_id": project_id})
        await _require_run_graph(job)
        allow_domains = job.spec.get("allow_domains")
        _sse_token = None
        try:  # SSE project attribution for every event in this attempt
            from umrs.knowledge import events_sse

            _sse_token = events_sse.set_project_ctx(project_id)
        except Exception:  # noqa: BLE001, S110 — SSE context is best-effort
            pass
        try:
            return await self._submit_ingest(
                job, attempt, source_refs, project_id, allow_domains
            )
        finally:
            if _sse_token is not None:
                from umrs.knowledge import events_sse

                events_sse.reset_project_ctx(_sse_token)

    async def _submit_ingest(
        self,
        job: Job,
        attempt: JobAttempt,
        source_refs: list[dict[str, Any]],
        project_id: str,
        allow_domains: list[str] | None,
    ) -> str:

        KnowledgeEvent(
            event_type="create",
            job_id=job.job_id,
            attempt_id=attempt.attempt_id,
            source_ref=job.spec.get("source_ref", ""),
            details=f"project={project_id} sources={len(source_refs)}",
        ).emit()

        if self._s3_client is None:
            result = KnowledgeIngestResult(
                failed_items=[
                    {"source": s.get("kind", "unknown"), "error": "S3 unavailable"}
                    for s in source_refs
                ],
                degraded=True,
                degraded_reason="S3 client initialization failed",
            )
            _write_result(attempt, result)
            # The counts let the status checker's B7 rule fail it: without them
            # an ingest that stored nothing was reported as a success.
            return (
                f"knowledge_ingest|mode=degraded|project={project_id}"
                f"|artifacts=0|failed={len(source_refs)}"
            )

        ingest_args = (
            job,
            attempt,
            self._s3_client,
            self._bucket,
            source_refs,
            project_id,
            allow_domains,
        )
        if ocr_chain.has_scans(source_refs):  # minutes of model calls: off the loop
            ingested = await asyncio.to_thread(_run_ingest_sync, *ingest_args)
        else:
            ingested = _run_ingest_sync(*ingest_args)
        result_str, success_descs = ingested
        await _record_producer(job, success_descs)
        # Where provenance reads a job's outputs (jobs/provenance.py); the
        # scheduler persists attempt.metrics after submit.
        attempt.metrics["artifacts"] = [
            {k: d[k] for k in ("artifact_id", "content_hash", "kind", "source_ref") if k in d}
            for d in success_descs
        ]

        # Chain KNOWLEDGE_UNDERSTAND so API-triggered ingests become queryable
        # without a manual understand call (mirrors the auto-ingest hook).
        # The child job inherits spec.graph_id — named-graph targets stay named.
        # CRITICAL: pass the acquisition descriptors explicitly. The artifact-
        # row insert is fire-and-forget; re-listing right here raced ahead of
        # the commit in production and produced understand jobs with stale,
        # empty source lists (verified live: ir_ids=0 on every chained job).
        # Best-effort: a chain failure must never fail the acquisition attempt.
        try:
            _enqueue_understand_job(
                project_id,
                getattr(job, "user_id", "") or "",
                job,
                sources=success_descs,
            )
        except Exception as exc:  # defensive — chain must never break ingest  # noqa: BLE001 — best-effort adapter path, reported not raised
            logger.warning("KNOWLEDGE_UNDERSTAND chain enqueue failed: %s", exc)

        return result_str


# ── KnowledgeUnderstandBackend ───────────────────────────────────────────────


class KnowledgeUnderstandBackend(OrchestratorBackend):
    """Parse artifacts lacking current-version IR → KnowledgeIR + graph."""

    @property
    def backend_name(self) -> str:
        return "knowledge_understand"

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        # The job's own project, every time: these backends are process
        # singletons, and caching the first job's project ran every later
        # job under it (cycle-3 N7, 2026-10-22); never spec.project_id
        # (``job_project``).
        project_id = job_project(job)
        await _require_run_graph(job)
        _sse_token = None
        try:  # SSE project attribution for every event in this attempt
            from umrs.knowledge import events_sse

            _sse_token = events_sse.set_project_ctx(project_id)
        except Exception:  # noqa: BLE001, S110 — SSE context is best-effort
            pass
        try:
            return await self._submit_understand(job, attempt, project_id)
        finally:
            if _sse_token is not None:
                from umrs.knowledge import events_sse

                events_sse.reset_project_ctx(_sse_token)

    async def _submit_understand(
        self,
        job: Job,
        attempt: JobAttempt,
        project_id: str,
    ) -> str:
        sources: list[dict[str, Any]] = job.spec.get("sources", [])
        KnowledgeEvent(
            event_type="create",
            job_id=job.job_id,
            attempt_id=attempt.attempt_id,
            source_ref=job.spec.get("source_ref", ""),
            details=f"project={project_id}",
        ).emit()

        s3_client, s3_bucket = _build_s3_client({**job.spec, "project_id": project_id})
        degraded = False
        degraded_reason = ""

        async with _open_pool() as pool:
            if pool is None:
                degraded_reason = "Postgres pool unavailable"
                degraded = True
                logger.warning("KnowledgeUnderstand degraded: %s", degraded_reason)

            result = await _run_understand(
                job,
                attempt,
                project_id,
                sources,
                pool,
                s3_client,
                s3_bucket,
            )

        if degraded:
            result.degraded = True
            result.degraded_reason = degraded_reason

        _write_result(attempt, result)

        # Chain the embedding stage (audit B3): graph nodes alone are blind to
        # the vector plane. Best-effort — the embed job degrades cleanly when
        # no site embedder is configured. An artifact this stage failed by
        # name has no file node to hang chunks on: it is not sent on, where it
        # would only fail its three embed attempts (ADR-093 D-11, wave F).
        # Nor is a document this stage left whole (ADR-118 D-7).
        embed_sources = [
            src
            for src in _not_failed(
                sources,
                [
                    *result.failed_items,
                    *result.kept_documents,
                    *result.skipped_stages,
                    *result.ocr_jobs,
                ],
            )
            if not names_no_object(str(src.get("source_ref") or ""))
        ]
        if embed_sources:
            try:
                _enqueue_embed_job(project_id, job.user_id or "", job, embed_sources)
            except Exception:
                logger.warning(
                    "KNOWLEDGE_EMBED enqueue failed for job=%s",
                    job.job_id,
                    exc_info=True,
                )

        return (
            f"knowledge_understand|project={project_id}|"
            f"ir_ids={len(result.ir_ids)}|already={result.already_ir}|fail={len(result.failed_items)}"
            f"|no_object={result.no_object}|partial={len(result.partial_reads)}"
            f"|media={result.media}"
            f"|same_as={result.same_as_proposed}|kept={result.established_kept}"
        )


def _not_failed(
    sources: list[dict[str, Any]], failed_items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The sources no failed item names."""
    failed = {str(item.get("artifact_id") or "") for item in failed_items} - {""}
    return [src for src in sources if str(src.get("artifact_id") or "") not in failed]


# ── Internal: Ingest Runner (sync) ──────────────────────────────────────────


def _run_ingest_sync(
    job: Job,
    attempt: JobAttempt,
    s3_client: Any,
    bucket: str,
    source_refs: list[dict[str, Any]],
    project_id: str,
    allow_domains: list[str] | None,
) -> tuple[str, list[dict[str, Any]]]:

    result = KnowledgeIngestResult()
    success_ids: list[str] = []
    success_descs: list[dict[str, Any]] = []

    from umrs.knowledge.client_provenance import attach_provenance, attach_scope_path
    from umrs.knowledge.redaction import discard_refused

    for src_spec in source_refs:
        start = len(success_descs)
        _ingest_source(
            job,
            attempt,
            s3_client,
            bucket,
            project_id,
            allow_domains,
            src_spec,
            result,
            success_ids,
            success_descs,
        )
        # ADR-108 D-6: where the file came from on the workstation.
        attach_provenance(success_descs[start:], src_spec)
    _stamp_producer(success_descs, job)
    # ADR-108 D-3: the work level the ingest ran for.
    attach_scope_path(success_descs, (job.spec or {}).get("scope_path"))

    # Store artifact metadata in Postgres. Full descriptors (content_hash +
    # source_ref S3 key + kind) are required by the chained
    # KNOWLEDGE_UNDERSTAND job — bare artifact_ids are skipped at parse time.
    # A descriptor whose row was not written leaves the chain by name.
    stored = _store_artifacts_in_db_sync(
        project_id, success_descs, contributor=_ingest_contributor(job, project_id)
    )
    discard_refused(s3_client, bucket, project_id, success_descs, stored.failed)
    _drop_rowless(stored, result, success_ids, success_descs)

    KnowledgeEvent(
        event_type="ingest" if not result.failed_items else "fail",
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        details=f"{len(success_ids)} artifacts | {len(result.failed_items)} failed",
    ).emit()

    _write_result(attempt, result)

    result_str = (
        f"knowledge_ingest|project={project_id}|"
        f"artifacts={len(success_ids)}|failed={len(result.failed_items)}"
    )
    return result_str, success_descs


def _ingest_source(
    job: Job,
    attempt: JobAttempt,
    s3_client: Any,
    bucket: str,
    project_id: str,
    allow_domains: list[str] | None,
    src_spec: dict[str, Any],
    result: KnowledgeIngestResult,
    success_ids: list[str],
    success_descs: list[dict[str, Any]],
) -> None:
    """One ingest source: inline text stored directly, any other kind
    resolved and stored; a failure is reported in ``result``, not raised."""
    from umrs.knowledge.artifact_storage import ArtifactStorage

    source_kind = src_spec.get("kind", "local_file")
    uri = src_spec.get("uri", src_spec.get("path", ""))
    if not uri:
        result.failed_items.append({"source": source_kind, "error": "no uri/path"})
        return
    if source_kind == ocr_chain.SOURCE_KIND:
        read = ocr_chain.text_source(job, (s3_client, bucket), src_spec, result)
        if read is None:
            return
        src_spec = read
    # inline_text: content travels in the spec — fixes client-local files
    # for remote gateways (the job runs server-side; local paths fail).
    # session_turns (K1.6 /save): verbatim chat text, built by the route.
    if source_kind in _INLINE_KINDS:
        _put_inline_text_sync(
            job.job_id,
            attempt.attempt_id,
            ArtifactStorage(s3_client, bucket),
            project_id,
            src_spec,
            f"art-{uuid.uuid4().hex[:12]}",
            result,
            success_ids,
            success_descs,
        )
        return
    try:
        _ingest_one_source(
            job,
            attempt,
            s3_client,
            bucket,
            project_id,
            source_kind,
            uri,
            allow_domains,
            result,
            success_ids,
            success_descs,
        )
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning(
            "knowledge_ingest source failed: kind=%s uri=%s error=%s",
            source_kind,
            uri,
            exc,
        )
        result.failed_items.append({"source": source_kind, "uri": uri, "error": str(exc)})


def _ingest_one_source(
    job: Job,
    attempt: JobAttempt,
    s3_client: Any,
    bucket: str,
    project_id: str,
    source_kind: str,
    uri: str,
    allow_domains: list[str] | None,
    result: KnowledgeIngestResult,
    success_ids: list[str],
    success_descs: list[dict[str, Any]],
) -> None:
    """Resolve + store one non-inline ingest source (per-source extract)."""
    from umrs.data_catalog.provenance import provenance_pool
    from umrs.knowledge.artifact_storage import ArtifactStorage
    from umrs.knowledge.sources import SourceResolver

    resolver = SourceResolver(
        site_config=_ingest_site_config(), requester=_ingest_requester(job, project_id)
    )
    resolved = resolver.resolve(source_kind, uri, allow_domains=allow_domains)
    if not resolved.resolved:
        result.failed_items.append(
            {"source": source_kind, "uri": uri, "error": "resolution failed"}
        )
        return

    if resolved.kind == "s3_uri":
        storage = ArtifactStorage(
            s3_client,
            bucket,
            provenance_pool=provenance_pool(),
            origin={
                "staged_uri": uri,
                "job_id": job.job_id,
                "attempt_id": attempt.attempt_id,
            },
        )
    else:
        storage = ArtifactStorage(s3_client, bucket)
    artifact_id = f"art-{uuid.uuid4().hex[:12]}"

    if resolved.kind == "local_file":
        _put_file_sync(
            job.job_id,
            attempt.attempt_id,
            storage,
            project_id,
            resolved.path or "",
            artifact_id,
            result,
            success_ids,
            success_descs,
        )
    elif resolved.kind == "local_dir":
        for rf in resolved.files:
            aid = f"{artifact_id}-{hashlib.md5(rf.absolute_path.encode()).hexdigest()[:8]}"
            _put_file_sync(
                job.job_id,
                attempt.attempt_id,
                storage,
                project_id,
                rf.absolute_path,
                aid,
                result,
                success_ids,
                success_descs,
            )
    elif resolved.kind == "s3_uri":
        _copy_s3_reference(
            job.job_id,
            attempt.attempt_id,
            s3_client,
            bucket,
            storage,
            project_id,
            uri,
            artifact_id,
            result,
            success_ids,
            success_descs,
        )
    elif resolved.kind in ("http_url", "git_repo"):
        _fetch_and_store_remote(
            job.job_id,
            attempt.attempt_id,
            storage,
            project_id,
            resolved,
            artifact_id,
            result,
            success_ids,
            success_descs,
        )
    else:
        result.failed_items.append(
            {"source": source_kind, "error": f"unsupported kind: {source_kind}"}
        )


_INLINE_TEXT_MAX_BYTES = 2 * 1024 * 1024
_INLINE_KINDS = frozenset({"inline_text", "session_turns", ocr_chain.SOURCE_KIND})


def _saved_metadata(src_spec: dict[str, Any]) -> dict[str, Any]:
    """Metadata safe to carry from a source into its artifact descriptor.

    Session metadata is built by the ingest route, an OCR text's by
    ``knowledge_ocr_chain.text_source``. Connector inline text
    carries only its display name and connector identity; arbitrary inline
    metadata must not replace the canonical identity stamp.
    """
    meta = src_spec.get("metadata")
    if not isinstance(meta, dict):
        return {}
    if src_spec.get("kind") in ("session_turns", ocr_chain.SOURCE_KIND):
        return dict(meta)
    if src_spec.get("kind") != "inline_text":
        return {}
    return {
        key: value
        for key, value in meta.items()
        if key == "source_name" or key.startswith("connector_")
    }


def _put_inline_text_sync(
    job_id: str,
    attempt_id: str,
    storage: ArtifactStorage,
    project_id: str,
    src_spec: dict[str, Any],
    artifact_id: str,
    result: KnowledgeIngestResult,
    success_ids: list[str],
    success_descs: list[dict[str, Any]],
) -> None:
    """Store client-supplied inline text as an artifact (no file I/O)."""
    uri = str(src_spec.get("uri") or "inline.txt")
    text = src_spec.get("content")
    if not isinstance(text, str) or not text.strip():
        result.failed_items.append(
            {"source": "inline_text", "uri": uri, "error": "no content"}
        )
        return
    content = text.encode("utf-8")
    if len(content) > _INLINE_TEXT_MAX_BYTES:
        result.failed_items.append(
            {"source": "inline_text", "uri": uri, "error": "content exceeds 2 MiB"}
        )
        return
    content_hash, size_bytes, _ = storage.put_artifact(project_id, content)
    success_ids.append(artifact_id)
    success_descs.append(
        {
            "artifact_id": artifact_id,
            "content_hash": content_hash,
            "kind": _artifact_kind(uri, content),
            "source_ref": storage.key(project_id, content_hash),
            "metadata": {
                **_stamp(content, content_hash, Path(uri).name),
                **_saved_metadata(src_spec),
            },
        }
    )
    result.artifact_ids.append(artifact_id)
    _bridge_a2l_ref(artifact_id, content_hash, project_id)
    KnowledgeEvent(
        event_type="create",
        job_id=job_id,
        attempt_id=attempt_id,
        artifact_id=artifact_id,
        source_ref=uri,
        details=f"inline hash={content_hash[:16]}... size={size_bytes}",
    ).emit()


def _stamp(content: bytes, content_hash: str, source_name: str) -> dict[str, Any]:
    """Artifact metadata: the canonical identity, plus the name the scientist
    gave the source — the artifact row has no other place for it, so answers
    and listings could only say ``art-…`` (2026-10-09)."""
    return {**canonical_identity.stamp(content, content_hash), "source_name": source_name}


def _put_file_sync(
    job_id: str,
    attempt_id: str,
    storage: ArtifactStorage,
    project_id: str,
    file_path: str,
    artifact_id: str,
    result: KnowledgeIngestResult,
    success_ids: list[str],
    success_descs: list[dict[str, Any]],
) -> None:
    """Read file and put to S3."""
    try:
        with open(file_path, "rb") as f:
            content = f.read()
    except OSError as exc:
        result.failed_items.append({"file": file_path, "error": str(exc)})
        return

    content_hash, size_bytes, _ = storage.put_artifact(project_id, content)
    success_ids.append(artifact_id)
    success_descs.append(
        {
            "artifact_id": artifact_id,
            "content_hash": content_hash,
            "kind": _artifact_kind(file_path, content),
            # source_ref must be the S3 key: knowledge_understand fetches
            # bytes via ArtifactStorage.key-style lookups by source_ref.
            "source_ref": storage.key(project_id, content_hash),
            "metadata": _stamp(content, content_hash, Path(file_path).name),
        }
    )
    result.artifact_ids.append(artifact_id)

    # Best-effort: bridge to A2L identity space (ADR-017)
    _bridge_a2l_ref(artifact_id, content_hash, project_id)

    KnowledgeEvent(
        event_type="create",
        job_id=job_id,
        attempt_id=attempt_id,
        artifact_id=artifact_id,
        source_ref=file_path,
        details=f"hash={content_hash[:16]}... size={size_bytes}",
    ).emit()


def _copy_s3_reference(
    job_id: str,
    attempt_id: str,
    s3_client: Any,
    bucket: str,
    storage: ArtifactStorage,
    project_id: str,
    uri: str,
    artifact_id: str,
    result: KnowledgeIngestResult,
    success_ids: list[str],
    success_descs: list[dict[str, Any]],
) -> None:
    """Read an s3_uri source once and store it content-addressed.

    `r4 knowledge upload` stages bytes at ``s3://<bucket>/knowledge-uploads/...``
    and submits that URI. Registering it "without copy" (content_hash "",
    kind "s3_uri") meant understand had nothing to parse, nothing was embedded,
    and a bundle could not carry it — raw objects are read only from the
    content-addressed key (canonical_identity.stored_object). Measured on the
    stand-alone stack 2026-10-09. The staged object is left in place: the
    upload response hands its key to the caller.

    The object is read once in parts (hash, identity, head) and copied server
    side: reading it whole took UMRS peak RSS past 3 GB for a 400 MiB upload
    (cycle-3 P1, 2026-10-22). The copy is conditional on the ETag that was
    hashed, so an object replaced in between is never stored under the
    other bytes' hash.
    """
    streamed = _stream_artifact(s3_client, bucket, uri)
    if streamed is None:
        result.failed_items.append(
            {"source": "s3_uri", "uri": uri, "error": "s3 object unreadable"}
        )
        return
    content_hash, size_bytes = _copy_streamed(
        storage, project_id, streamed, uri, result
    )
    if not content_hash:
        return
    success_ids.append(artifact_id)
    success_descs.append(
        {
            "artifact_id": artifact_id,
            "content_hash": content_hash,
            # The staged key ends in the uploaded basename.
            "kind": _artifact_kind(uri, streamed.head),
            "source_ref": storage.key(project_id, content_hash),
            "metadata": {
                **canonical_identity.stamp_identity(streamed.identity),
                "source_name": Path(uri).name,
                "staged_from": uri,
            },
        }
    )
    result.artifact_ids.append(artifact_id)
    _bridge_a2l_ref(artifact_id, content_hash, project_id)
    KnowledgeEvent(
        event_type="create",
        job_id=job_id,
        attempt_id=attempt_id,
        artifact_id=artifact_id,
        source_ref=uri,
        details=f"s3 copy hash={content_hash[:16]}... size={size_bytes}",
    ).emit()


def _copy_streamed(
    storage: ArtifactStorage,
    project_id: str,
    streamed: _StreamedObject,
    uri: str,
    result: KnowledgeIngestResult,
) -> tuple[str, int]:
    """Store a streamed object under its hash: ``(content_hash, size)``, or
    ``("", 0)`` with the failure on *result* when the object changed after it
    was read (the conditional copy's 412)."""
    try:
        return storage.copy_artifact(
            project_id,
            streamed.content_hash,
            source_bucket=streamed.bucket,
            source_key=streamed.key,
            size=streamed.size,
            etag=streamed.etag,
            md5=streamed.md5,
        )
    except Exception as exc:
        if _error_code(exc) not in ("PreconditionFailed", "412"):
            raise
    result.failed_items.append(
        {
            "source": "s3_uri",
            "uri": uri,
            "error": "the staged object changed while it was ingested: upload it again",
        }
    )
    return "", 0


def _ingest_site_config() -> Any:
    """The site config whose ``knowledge_ingest.allowed_domains`` bounds every
    remote source (K1.1: the job used a config-less resolver, so the site list
    was never consulted and the caller's list was the only list). ``None``
    when no config loads: the resolver then admits nothing (fail-closed)."""
    try:
        from umrs.orchestrator.site_config import get_site_config

        return get_site_config()
    except Exception:  # no config → empty site list → egress refused
        logger.warning("site config unavailable: remote ingest stays disabled", exc_info=True)
        return None


def _ingest_requester(job: Job, project_id: str) -> Any:
    """Whose ADR-099 web policy binds the job's remote sources: its owner in
    its project (wave 79, 2026-10-25; before, the front list alone did)."""
    from umrs.knowledge.ingest_web_policy import IngestRequester

    return IngestRequester(
        user_id=str(getattr(job, "user_id", "") or ""), project_id=project_id
    )


def _fetch_and_store_remote(
    job_id: str,
    attempt_id: str,
    storage: ArtifactStorage,
    project_id: str,
    resolved: Any,
    artifact_id: str,
    result: KnowledgeIngestResult,
    success_ids: list[str],
    success_descs: list[dict[str, Any]],
) -> None:
    """Fetch remote content (http_url / git_repo), scan, store to S3."""
    from umrs.knowledge.egress_fetch import fetch_url

    url = resolved.uri or ""
    uri = url
    if not url:
        result.failed_items.append(
            {
                "source": resolved.kind,
                "uri": uri,
                "error": "no uri",
            }
        )
        return

    allow_domains = resolved.allow_domains if resolved.allow_domains else []
    # 2026-10-25: the site's denied_networks bound every hop too (its own
    # intranet is public address space, which the global check admits).
    fetch = fetch_url(
        url,
        allow_domains=allow_domains,
        deny_networks=list(getattr(resolved, "deny_networks", None) or []),
    )

    if not fetch.content:
        result.failed_items.append(
            {
                "source": resolved.kind,
                "uri": uri,
                "error": fetch.error,
            }
        )
        return

    content_hash, size_bytes, _ = storage.put_artifact(project_id, fetch.content)
    success_ids.append(artifact_id)
    success_descs.append(
        {
            "artifact_id": artifact_id,
            "content_hash": content_hash,
            # Remote-scraped research content is mostly prose; an image URL is not.
            "kind": _artifact_kind(url, fetch.content),
            "source_ref": storage.key(project_id, content_hash),
            "metadata": _stamp(fetch.content, content_hash, url),
        }
    )
    result.artifact_ids.append(artifact_id)

    # Best-effort: bridge to A2L identity space (ADR-017)
    _bridge_a2l_ref(artifact_id, content_hash, project_id)

    KnowledgeEvent(
        event_type="create",
        job_id=job_id,
        attempt_id=attempt_id,
        artifact_id=artifact_id,
        source_ref=uri,
        details=f"remote={resolved.kind} domain={fetch.url} hash={content_hash[:16]}... size={size_bytes}",
    ).emit()


_ARTIFACT_KIND_BY_SUFFIX = {
    ".py": "code",
    ".pyi": "code",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".h": "cpp",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".json": "schema",
    ".yaml": "schema",
    ".yml": "schema",
}


def _artifact_kind_for_path(path: str) -> str:
    """Heuristic artifact kind for parser extension selection (default: document)."""
    return _ARTIFACT_KIND_BY_SUFFIX.get(Path(path).suffix.lower(), "document")


# Modalities with no understanding parser and no embedder on this site: they
# fail by name in both stages instead of being read as UTF-8 noise.
_NON_TEXT_KINDS = frozenset({"image", "video", "audio", "binary"})


def _modality(name: str, content: bytes) -> str:
    """detect_modality, except that text in a legacy encoding stays text: its
    strict UTF-8 check calls a latin-1 note "binary"; only NUL bytes do here."""
    from umrs.data_catalog.modality import detect_modality

    modality = detect_modality(name, content)
    if modality == "binary" and b"\x00" not in content[:8192]:
        return "text"
    return modality


def _artifact_kind(path: str, content: bytes) -> str:
    """The parser kind by suffix; otherwise the content decides, so an image,
    video, audio or binary file is never filed as a text document (2026-10-09:
    every upload was, and its bytes were embedded as text)."""
    kind = _ARTIFACT_KIND_BY_SUFFIX.get(Path(path).suffix.lower())
    if kind:
        return kind
    modality = _modality(path, content)
    if modality in _NON_TEXT_KINDS:
        return modality
    return "code" if modality == "code" else "document"


def _text_content(src: dict[str, Any], content: bytes) -> tuple[bytes | None, str]:
    """The artifact as text bytes, or ``(None, what it is instead)``.

    PDF and PPTX go through the catalog's text extractor (pypdf /
    python-pptx). Rows written before kinds followed the modality are
    re-checked by content.
    """
    from umrs.knowledge.extract import (
        _is_binary_document_bytes,
        resolve_extraction_content,
    )

    name = str((src.get("metadata") or {}).get("source_name") or "")
    kind = str(src.get("kind") or "")
    modality = kind if kind in _NON_TEXT_KINDS else _modality(name, content)
    if modality in _NON_TEXT_KINDS:
        return None, modality
    if not _is_binary_document_bytes(name, content):
        return content, ""
    text = resolve_extraction_content(name, content)
    if _is_binary_document_bytes(name, text):
        return None, _NO_EXTRACTABLE_TEXT
    return text, ""


@dataclass
class _StoredArtifacts:
    """What :func:`_store_artifacts_in_db_sync` wrote: ``deduped`` maps a
    fresh id to the stored id that holds its bytes; ``failed`` names the
    descriptors whose row was not written (``{artifact_id, error}``)."""

    deduped: dict[str, str] = field(default_factory=dict)
    failed: list[dict[str, Any]] = field(default_factory=list)


def _ingest_contributor(job: Job, project_id: str) -> Any:
    """The contribution template an ingest job's artifacts record (K1.2):
    its target graph (else the project default), its owner and its actor. The
    outputs of a run are recorded as ``workflow``, titled by it."""
    from umrs.knowledge.contributions import Contribution, origin_for
    from umrs.knowledge.graph_registry import default_graph_id
    from umrs.knowledge.session_turns import recorded_origin

    user_id = str(getattr(job, "user_id", "") or "")
    run = _producer(job)
    return Contribution(
        artifact_id="",
        title=f"{run.workflow}/{run.step}" if run else "",
        graph_id=str(job.spec.get("graph_id") or "") or default_graph_id(project_id),
        project_id=project_id,
        user_id=user_id,
        # K1.6: a /save records whether the person kept or vouched for an answer.
        origin_actor="workflow"
        if run
        else recorded_origin(job.spec) or origin_for(job.spec.get("origin_actor"), user_id),
    )


async def _record_ingest_contribution(
    pool: Any, desc: dict[str, Any], contributor: Any, fresh: str
) -> None:
    """One contribution for the artifact a descriptor now names — the stored
    id when its bytes were deduplicated, so a second uploader is recorded.
    ``fresh`` is the id this ingest made up: still named, it is a new row."""
    import dataclasses

    from umrs.knowledge.contributions import record_with_pool, title_for

    await record_with_pool(
        pool,
        dataclasses.replace(
            contributor,
            artifact_id=desc["artifact_id"],
            minted=desc["artifact_id"] == fresh,
            title=contributor.title
            or title_for(desc.get("metadata"), str(desc.get("source_ref") or "")),
        ),
    )


def _store_artifacts_in_db_sync(
    project_id: str,
    artifact_descs: list[dict[str, Any]],
    *,
    contributor: Any = None,
) -> _StoredArtifacts:
    """Persist artifact metadata to Postgres (synchronous).

    Descriptors must carry content_hash + source_ref (S3 key) + kind — the
    chained KNOWLEDGE_UNDERSTAND job fetches and parses bytes via these.

    MUST be synchronous: knowledge_ir.artifact_id has an FK to
    knowledge_artifacts. A fire-and-forget insert raced the chained
    understand job in production — FK violation, swallowed as a "likely
    duplicate" IR insert, and content never became graph nodes.

    Identical bytes are one artifact per project: a descriptor whose bytes
    the project already holds is repointed at the stored artifact, and
    ``deduped`` (new id → stored id) lets the caller do the same. Before,
    a re-upload went down the chain under a fresh id with no row — understand
    "completed" with every node failing its FK, and embed failed (SL-CONF T2,
    2026-10-09).

    Honest writes (ADR-093 D-11, wave F): a descriptor whose row was not
    written — the insert failed, the pool is unreachable, the run raised —
    is listed in ``failed`` by name, never sent down the chain under an id
    with no row. Without a configured database (no DSN) nothing is written
    and nothing fails: the chain runs without rows, as before.
    """
    stored = _StoredArtifacts()
    if not _resolve_knowledge_dsn():
        return stored
    written: set[int] = set()
    errors: dict[int, str] = {}

    async def _do() -> None:
        from umrs.knowledge.store import KnowledgeStore

        async with _open_pool() as pool:
            if pool is None:
                raise RuntimeError("knowledge pool unavailable")
            store = KnowledgeStore(pool)
            for index, desc in enumerate(artifact_descs):
                fresh = desc.get("artifact_id", "")
                try:
                    await _store_one_artifact(store, desc, project_id, stored.deduped)
                    if desc.get("artifact_id", "") != fresh:
                        await _widen_stored(store, desc, project_id, contributor)
                    written.add(index)
                except Exception as exc:  # noqa: BLE001 — per-artifact, named below
                    errors[index] = str(exc) or type(exc).__name__
                    continue
                if contributor is not None:
                    await _record_ingest_contribution(pool, desc, contributor, fresh)

    try:
        _run_coroutine_sync(_do(), "persist_artifact_meta")
    except Exception as exc:  # noqa: BLE001 — every unwritten row is named below
        errors.setdefault(-1, str(exc) or type(exc).__name__)
    stored.failed = _unwritten(artifact_descs, written, errors)
    return stored


def _unwritten(
    descs: list[dict[str, Any]], written: set[int], errors: dict[int, str]
) -> list[dict[str, Any]]:
    """``{artifact_id, error}`` for every descriptor whose row was not
    written; ``errors[-1]`` is the whole run's failure."""
    run_error = errors.get(-1, "not reached")
    return [
        {
            "artifact_id": desc.get("artifact_id", ""),
            "error": f"artifact row not written: {errors.get(index, run_error)}",
        }
        for index, desc in enumerate(descs)
        if index not in written
    ]


def _scope_kwargs(desc: dict[str, Any]) -> dict[str, str]:
    """``{"scope_path": ...}`` for a descriptor ``attach_scope_path`` tagged
    (ADR-108 D-4, S-W3a): the row lands proposed and tagged. A root
    descriptor passes nothing, so its insert is exactly as before."""
    from umrs.knowledge.scope_overlay import SCOPE_KEY

    path = desc.get(SCOPE_KEY)
    return {SCOPE_KEY: str(path)} if path else {}


def _job_scope_kwargs(job: Any) -> dict[str, str]:
    """``{"scope_path": ...}`` for a scoped job's own artifact writes, else
    ``{}`` (ADR-108 D-4; a malformed path raises ``ScopeOverlayError``)."""
    from umrs.knowledge.scope_overlay import SCOPE_KEY, scoped_spec_path

    return _scope_kwargs({SCOPE_KEY: scoped_spec_path(getattr(job, "spec", None))})


async def _store_one_artifact(
    store: Any, desc: dict[str, Any], project_id: str, deduped: dict[str, str]
) -> None:
    """Write one descriptor's row, or repoint it at the stored id that
    holds its bytes; raises when no row holds it."""
    if await _repoint_to_stored(store, desc, project_id, deduped):
        return
    fresh = desc["artifact_id"]
    held_by = await store.insert_artifact(
        artifact_id=fresh,
        content_hash=desc.get("content_hash", ""),
        kind=desc.get("kind", "document"),
        project_id=project_id,
        source_ref=desc.get("source_ref", ""),
        metadata=desc.get("metadata"),
        **_scope_kwargs(desc),
    )
    if held_by and held_by != fresh:  # a concurrent upload stored the bytes
        deduped[fresh] = held_by
        desc["artifact_id"] = held_by


async def _widen_stored(
    store: Any, desc: dict[str, Any], project_id: str, contributor: Any
) -> None:
    """S-W3b: the project held these bytes already. A proposal another work
    level made of them is shown to this ingest's caller too; else the upload
    succeeds and its own document is missing from every answer."""
    graph_id = str(getattr(contributor, "graph_id", "") or "")
    await store.widen_document(
        desc["artifact_id"], project_id, graph_id, **_scope_kwargs(desc)
    )


def _drop_rowless(
    stored: _StoredArtifacts,
    result: KnowledgeIngestResult,
    success_ids: list[str],
    success_descs: list[dict[str, Any]],
) -> None:
    """Repoint the result at stored ids and take every descriptor whose row
    was not written out of the chain, into ``failed_items`` by name."""
    deduped = stored.deduped
    result.artifact_ids = [deduped.get(aid, aid) for aid in result.artifact_ids]
    success_ids[:] = [deduped.get(aid, aid) for aid in success_ids]
    if stored.failed:
        _drop_failed(stored.failed, result, success_ids, success_descs)


def _drop_failed(
    failed: list[dict[str, Any]],
    result: KnowledgeIngestResult,
    success_ids: list[str],
    success_descs: list[dict[str, Any]],
) -> None:
    gone = {item["artifact_id"] for item in failed}
    success_descs[:] = [d for d in success_descs if d.get("artifact_id") not in gone]
    success_ids[:] = [aid for aid in success_ids if aid not in gone]
    result.artifact_ids = [aid for aid in result.artifact_ids if aid not in gone]
    result.failed_items.extend(failed)


async def _repoint_to_stored(
    store: Any, desc: dict[str, Any], project_id: str, deduped: dict[str, str]
) -> bool:
    """Repoint ``desc`` at the project's stored artifact for its bytes, if any."""
    content_hash = desc.get("content_hash", "")
    stored = await store.active_artifact_for(content_hash, project_id) if content_hash else None
    if not stored or stored == desc["artifact_id"]:
        return False
    deduped[desc["artifact_id"]] = stored
    desc["artifact_id"] = stored
    return True


# ── A2L Derive Helper ─────────────────────────────────────────────────────


def _derive_a2l_link(
    knowledge_artifact_id: str,
    a2l_artifact_id: str,
    job_id: str = "",
    attempt_id: str = "",
    edge_kind: str = "derived",
) -> None:
    """Best-effort: derive A2L link for a knowledge artifact.

    Logs a KnowledgeEvent warning on failure; never raises.
    """
    try:
        from umrs.knowledge.store import get_store

        store = get_store()
        pool = store._pool
        if pool:

            async def _persist() -> None:
                await store.insert_knowledge_a2l_link(
                    knowledge_artifact_id,
                    a2l_artifact_id,
                    job_id,
                    attempt_id,
                    edge_kind,
                )

            asyncio.run(_persist())
    except Exception:  # noqa: BLE001 — best-effort adapter path, reported not raised
        # Best-effort: silently degrade — A2L unavailable
        try:
            KnowledgeEvent(
                event_type="a2l_link_skipped",
                artifact_id=knowledge_artifact_id,
                job_id=job_id,
                attempt_id=attempt_id,
                details=f"a2l_artifact={a2l_artifact_id} edge={edge_kind} skipped",
            ).emit()
        except Exception:  # noqa: BLE001, S110 — best-effort, must not raise
            pass


# ── Internal: Understand Runner (async) ────────────────────────────────────


async def _artifacts_to_process(
    sources: list[dict[str, Any]] | None,
    store: Any,
    project_id: str,
) -> list[dict[str, Any]]:
    """Explicit sources, else the project's active artifacts (best-effort)."""
    if sources:
        return sources
    try:
        artifacts, _ = await store.list_artifacts(project_id)
        return [
            {
                "artifact_id": art.artifact_id,
                "content_hash": art.content_hash,
                "kind": art.kind,
                "source_ref": art.source_ref,
            }
            for art in artifacts
        ]
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.error("Failed to list artifacts: %s", exc)
        return []


@dataclass
class _UnderstandContext:
    """What one understand job resolves once and every artifact shares
    (ADR-116): the extraction vocabulary, the extract mode, the
    ``node-sem-*`` ids the job wrote (entity resolution reads them), and the
    ``time.monotonic()`` deadline of the job's extraction budget.

    The budget (``UMRS_KNOWLEDGE_EXTRACT_JOB_BUDGET_S``, default 300 s) is
    per job, not per document: the scheduler awaits ``submit_job`` inline,
    so an understand job over N documents would otherwise hold it for N
    per-document budgets. Documents that start after it is spent read one
    window each (lite; ``llm_extract._within_job_budget``).
    """

    vocab: Any = None
    mode: str = "full"
    sem_node_ids: list[str] = field(default_factory=list)
    deadline: float | None = None


async def _understand_context(
    job: Job, project_id: str, graph_id: str, result: KnowledgeUnderstandResult
) -> _UnderstandContext:
    """The job's extract mode (``spec.extract_mode``, default ``full``) and
    its graph's vocabulary, resolved once, off the event loop (D-6)."""
    from umrs.knowledge.llm_extract import normalize_mode, resolve_vocabulary

    spec = getattr(job, "spec", None) or {}
    mode = normalize_mode(spec.get("extract_mode"))
    if mode == "off":
        return _UnderstandContext(mode=mode)
    from umrs.knowledge.llm_extract import ExtractSettings

    deadline = time.monotonic() + ExtractSettings.from_env().job_budget_s
    vocab, notes = await asyncio.to_thread(resolve_vocabulary, project_id, graph_id)
    result.extract_notes.extend(notes)
    return _UnderstandContext(vocab=vocab, mode=mode, deadline=deadline)


async def _share_understood(
    store: Any, job: Job, artifact_id: str, result: KnowledgeUnderstandResult
) -> None:
    """S-W3b: whatever this pass wrote or found, the document's rows are now
    visible to its caller: a loop that ingested the same bytes later may have
    written them first, under its own tag."""
    graph_id = str(job.spec.get("graph_id") or "")
    try:
        await store.share_document(
            artifact_id, job_project(job), graph_id, **_job_scope_kwargs(job)
        )
    except Exception as exc:  # noqa: BLE001 — fails this artifact alone, by name
        logger.error("Document %s not shared with its caller: %s", artifact_id, exc)
        result.failed_items.append({"artifact_id": artifact_id, "error": f"scope: {exc}"})


async def _run_understand(
    job: Job,
    attempt: JobAttempt,
    project_id: str,
    sources: list[dict[str, Any]],
    pool: Any,
    s3_client: Any,
    bucket: str,
) -> KnowledgeUnderstandResult:
    """Core understand loop: iterate artifacts, parse, build IR, upsert graph."""
    if pool is None:
        return KnowledgeUnderstandResult(degraded=True, degraded_reason="no pool")

    from umrs.knowledge.store import KnowledgeStore

    store = KnowledgeStore(pool)
    artifacts_to_process = await _artifacts_to_process(sources, store, project_id)

    result = KnowledgeUnderstandResult()
    target_graph_id = str(job.spec.get("graph_id") or "")
    # D-35 producer leg: agent-originated extractions land their graph
    # rows as 'proposed' (humans promote via the establish seam; 0106).
    # Any recorded actor but a person's is an agent (review of K1.1).
    from umrs.knowledge.actors import normalize_actor

    origin_actor = normalize_actor(job.spec.get("origin_actor"))
    ctx = await _understand_context(job, project_id, target_graph_id, result)

    for src in artifacts_to_process:
        artifact_id = src.get("artifact_id", "")
        if not artifact_id or not src.get("content_hash"):
            # Never a silent skip (this module's own contract). An `s3_uri`
            # source — what `r4 knowledge upload` submits — is registered
            # "without copy" with content_hash "" and was dropped here, so the
            # upload produced nothing while the job reported a clean run.
            result.failed_items.append(
                {
                    "artifact_id": artifact_id,
                    "error": (
                        "no content_hash: source registered without hashing "
                        f"(kind={src.get('kind', '?')}); not understood"
                    ),
                }
            )
            continue
        if media_chain.passes_understand(src):
            result.media += 1
            continue
        await _understand_one_artifact(
            job,
            attempt,
            src,
            project_id,
            target_graph_id,
            store,
            s3_client,
            bucket,
            result,
            origin_actor=origin_actor,
            ctx=ctx,
        )
        await _share_understood(store, job, artifact_id, result)

    await ocr_chain.after_understand(
        job, project_id, artifacts_to_process, result, (s3_client, bucket)
    )
    if not result.degraded:
        await _propose_skills(store, project_id, result)
    await _propose_same_as(store, job, project_id, target_graph_id, ctx, result)
    return result


def _first_vector(reply: dict[str, Any]) -> list[float]:
    vectors = reply.get("vectors") or []
    return [float(v) for v in vectors[0]] if vectors else []


def _label_embedder() -> tuple[Any, str]:
    """``(embed_labels, embedder name)`` from the site's chunk embedder (the
    sandbox lane when the site opted in), or ``(None, "")`` when it has none.
    A short label is one chunk, so its first vector is the label's vector.
    ``(None, "")`` too when the embedding method is off (the default), so the
    embedder is not loaded for nothing."""
    from umrs.knowledge.entity_resolution import embedding_enabled

    if not embedding_enabled():
        return None, ""
    try:
        lane, _reason = _chunk_embedder_for_site()
    except Exception as exc:  # noqa: BLE001 — label vectors are optional
        logger.warning("entity resolution without label vectors: %s", exc)
        return None, ""
    if lane is None:
        return None, ""

    def embed_labels(labels: list[str]) -> list[list[float]]:
        return [_first_vector(reply) for reply in lane.chunk_and_embed(list(labels))]

    return embed_labels, configured_text_embedder()


def _resolution_notes(outcome: Any) -> list[str]:
    proposed = int(getattr(outcome, "proposed", 0) or 0)
    candidates = int(getattr(outcome, "candidates", 0) or 0)
    extra = [str(note) for note in getattr(outcome, "notes", None) or []]
    return [f"same_as:proposed={proposed},candidates={candidates}", *extra]


async def _propose_same_as(
    store: Any,
    job: Job,
    project_id: str,
    graph_id: str,
    ctx: _UnderstandContext,
    result: KnowledgeUnderstandResult,
) -> None:
    """ADR-116 D-7 leg: ``same_as`` proposals for the semantic nodes this
    job wrote. Best-effort, never fails the job; nodes are never merged."""
    node_ids = list(dict.fromkeys(ctx.sem_node_ids))
    if not node_ids:
        return
    try:
        from umrs.knowledge.entity_resolution import propose_same_as
    except ImportError:
        result.extract_notes.append("entity_resolution_unavailable:module_missing")
        return
    embed_labels, embedder_name = await asyncio.to_thread(_label_embedder)
    try:
        outcome = await propose_same_as(
            store,
            project_id=project_id,
            graph_id=graph_id,
            node_ids=node_ids,
            job_id=str(job.job_id),
            embed_labels=embed_labels,
            embedder_name=embedder_name,
        )
    except Exception as exc:  # noqa: BLE001 — the contract says never raises; guard anyway
        result.extract_notes.append(f"entity_resolution_failed:{type(exc).__name__}")
        return
    result.same_as_proposed = int(getattr(outcome, "proposed", 0) or 0)
    result.extract_notes.extend(_resolution_notes(outcome))


async def _propose_skills(
    store: Any, project_id: str, result: KnowledgeUnderstandResult
) -> None:
    """V-09/D-35 leg: promote-to-skill proposals from the freshly understood
    IRs. Best-effort, never fails the job; gated off a degraded run. A text
    understood from its prefix only leaves its own IR out (memfix #5)."""
    try:
        result.compiled_skill_count = await _compile_skill_proposals(
            store,
            project_id,
            exclude={str(item["artifact_id"]) for item in result.partial_reads},
        )
    except Exception as exc:  # noqa: BLE001 — proposal leg is best-effort
        logger.warning("compiled-skill proposal leg failed for %s: %s", project_id, exc)


def _current_irs(rows: list[Any], exclude: set[str] | frozenset[str]) -> list[Any]:
    """The KnowledgeIRs of the project's current IR rows, but the ``exclude``
    artifacts'."""
    from umrs.knowledge.ir import KnowledgeIR

    return [
        KnowledgeIR(
            ir_id=str(r["ir_id"]),
            artifact_id=str(r["artifact_id"]),
            project_id=str(r["project_id"]),
            artifact_type=str(r["ir_type"] or ""),
            content_hash=str(r["content_hash"] or ""),
            extractor_version="",
            extracted=r["content"] if isinstance(r["content"], dict) else {},
        )
        for r in rows
        if str(r["artifact_id"]) not in exclude
    ]


async def _compile_skill_proposals(
    store: Any, project_id: str, exclude: set[str] | frozenset[str] = frozenset()
) -> int:
    """Compile pending_review skills from the project's current IRs and
    register them DISABLED in the skills registry (V-09/D-35).

    The understand chain already minted the canonical IRs; the compiler
    (`umrs.knowledge.compiled_skill`) was implemented and tested but had no
    caller. Registered rows carry `manifest._compiled_skill` +
    `status: pending_review` and stay disabled — a human review promotes
    them; the platform never auto-approves learned knowledge. Registrations
    are idempotent (skill id hashes the source IR lineage; ON CONFLICT of
    the registry row is a no-op). The conflict key carries the project
    (``project_key``, migration 0123): keyed on (scope, owner_id, name), a
    proposal was dropped whenever another project already held one of the
    same title (H-10.1 follow-up, 2026-10-18). The IRs of the ``exclude``
    artifacts (this run's prefix-only reads) are left out, and so are those of
    a work level's proposals (ADR-108): the whole project lists the skills.
    """
    from umrs.knowledge.compiled_skill import compile_skills_from_irs
    from umrs.scopes.visibility import shared_sql

    rows = await store._pool.fetch(  # type: ignore[union-attr]
        "SELECT ir.ir_id, ir.artifact_id, ir.content, ir.content_hash, ir.ir_type,"
        " ka.project_id FROM knowledge_ir ir"
        " JOIN knowledge_artifacts ka ON ka.artifact_id = ir.artifact_id"
        " WHERE ka.project_id = $1 AND ir.status = 'current'"
        f" AND {shared_sql('ka', tier='tier')}",
        project_id,
    )
    if not rows:
        return 0
    irs = _current_irs(rows, exclude)
    skills = compile_skills_from_irs(irs)
    registered = 0
    for skill in skills:
        inserted = await store._pool.fetchval(  # type: ignore[union-attr]
            "INSERT INTO skills (skill_id, name, version, scope, owner_id,"
            " project_id, skill_md, manifest, review_state, enabled,"
            " registered_at, updated_at)"
            " VALUES ($1, $2, $3, 'project', 'compile-knowledge-skills', $4,"
            " $5, $6::jsonb, $7::jsonb, false, NOW(), NOW())"
            " ON CONFLICT (scope, owner_id, project_key, name) DO NOTHING"
            " RETURNING skill_id",
            skill.skill_id,
            skill.title[:200],
            "1.0.0",
            project_id,
            _skill_md_text(skill),
            json.dumps(_compiled_manifest(skill)),
            json.dumps(_proposal_review_state(skill)),
        )
        if inserted:
            registered += 1
    if registered:
        logger.info(
            "compiled %d pending_review skill proposals for project %s",
            registered,
            project_id,
        )
    return registered


def _skill_md_text(skill: Any) -> str:
    """SKILL.md body for a compiled skill (objective + procedure steps)."""
    lines = [f"# {skill.title}", ""]
    if skill.objective:
        lines += ["## Objective", skill.objective, ""]
    if skill.procedure:
        lines.append("## Procedure")
        lines += [f"- {step}" for step in skill.procedure]
    return "\n".join(lines)


def _compiled_manifest(skill: Any) -> dict[str, Any]:
    """Registry manifest carrying the review status + lineage (write-once)."""
    return {
        "_compiled_skill": True,
        "status": "pending_review",
        "name": skill.title,
        "source_ir_ids": list(skill.source_ir_ids),
        "source_artifact_ids": list(skill.source_artifact_ids),
        "algorithms": list(skill.algorithms),
        "apis": list(skill.apis),
        "created_at": skill.created_at,
    }


def _proposal_review_state(skill: Any) -> dict[str, Any]:
    """D-27 edit plane: the pending proposal block on the review column.

    The review seam (skills review routes) reads/merges this block; the
    human decision (approve = merge, gated on a green test receipt) appends
    to it. Lineage lives here so the review plane never depends on the
    typed manifest's extra keys.
    """
    from datetime import datetime, timezone

    return {
        "status": "pending_review",
        "source_ir_ids": list(skill.source_ir_ids),
        "source_artifact_ids": list(skill.source_artifact_ids),
        "proposed_at": skill.created_at or datetime.now(timezone.utc).isoformat(),
    }


_CURRENT_IR_SQL = (
    "SELECT ir_id FROM knowledge_ir WHERE artifact_id = $1 AND status = 'current' "
    "AND content->>'extractor_version' = $2 LIMIT 1"
)
_NEXT_IR_VERSION_SQL = (
    "SELECT COALESCE(MAX(version), 0) + 1 FROM knowledge_ir WHERE artifact_id = $1"
)
_IR_STATUS_SQL = "SELECT status FROM knowledge_ir WHERE ir_id = $1"
_RETIRE_OLDER_IRS_SQL = (
    "UPDATE knowledge_ir "
    "SET status = CASE WHEN ir_id = $2 THEN 'current' ELSE 'superseded' END "
    "WHERE artifact_id = $1 AND ((ir_id <> $2 AND status = 'current') "
    "OR (ir_id = $2 AND status = 'superseded'))"
)


async def _existing_current_ir(store: Any, artifact_id: str) -> str | None:
    """Current IR id written by THIS extractor version, or None (fail-open).

    An IR from an older extractor does not count, so a version bump
    re-extracts the artifact (ADR-116 D-2; it matched any current IR before).
    """
    try:
        return await store._pool.fetchval(  # type: ignore[union-attr]
            _CURRENT_IR_SQL, artifact_id, _KNOWLEDGE_EXTRACTOR_VERSION
        )
    except Exception:  # noqa: BLE001 — best-effort adapter path, reported not raised
        return None


async def _next_ir_version(store: Any, artifact_id: str) -> int:
    """The artifact's next IR row version (``UNIQUE (artifact_id, version)``):
    a new extractor's IR is a new row beside the older one. 1 when the probe
    fails (the insert then behaves as before)."""
    try:
        value = await store._pool.fetchval(  # type: ignore[union-attr]
            _NEXT_IR_VERSION_SQL, artifact_id
        )
    except Exception:  # noqa: BLE001 — fail-open, like the IR probe
        return 1
    return int(value) if isinstance(value, int) and value > 0 else 1


async def _retire_older_irs(store: Any, artifact_id: str, ir_id: str) -> None:
    """Make this IR the artifact's one current IR: the others are marked
    superseded. Best-effort, logged."""
    try:
        await store._pool.execute(  # type: ignore[union-attr]
            _RETIRE_OLDER_IRS_SQL, artifact_id, ir_id
        )
    except Exception as exc:  # noqa: BLE001 — a stale 'current' row is harmless
        logger.warning("older IRs of %s not retired: %s", artifact_id, exc)


_FILE_NODE_SQL = "SELECT 1 FROM knowledge_nodes WHERE node_id = $1"
_FILE_NODE_OF_IR_SQL = (
    "SELECT 1 FROM knowledge_nodes WHERE node_id = $1 AND source_ir = $2"
)


async def _graph_written(
    store: Any, job: Job, artifact_id: str, ir_id: str = ""
) -> bool:
    """Whether the artifact's file node exists (written from ``ir_id`` when
    given). An IR without it means an earlier attempt died between the IR
    insert and the node writes (Postgres restarted mid-understand,
    2026-10-09): skipping on "already has IR" then left the artifact out of
    the graph for good and failed every embed on the missing file node.

    The IR check matters for a re-extraction (ADR-116 extractor bump): the
    file node is already there from the older IR, so an attempt that died
    after the new IR's insert would otherwise be skipped for good. Probe
    errors answer True — never a rebuild loop."""
    project_id = job_project(job)
    scope = _node_id_scope(project_id, str(job.spec.get("graph_id") or ""))
    node_id = f"node-file-{scope}{artifact_id}"
    args = (
        (_FILE_NODE_OF_IR_SQL, node_id, ir_id) if ir_id else (_FILE_NODE_SQL, node_id)
    )
    try:
        found = await store._pool.fetchval(*args)  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001 — fail-open, like the IR probe
        return True
    return bool(found)


_ARTIFACT_ROW_SQL = (
    "SELECT 1 FROM knowledge_artifacts WHERE artifact_id = $1 "
    "AND project_id = $2 AND status = 'active' "
    "AND NOT coalesce(metadata, '{}'::jsonb) ? 'redacted'"
)


async def _contribution_removed(conn: Any, artifact_id: str, graphs: list[str]) -> str:
    """Why nothing more is derived for the artifact in *graphs*, or ``""``: a
    contributor removed it there (ADR-118 D-4) while this job was queued, and
    its rows would come back with nobody left who may remove them."""
    from umrs.knowledge.contributions import STILL_CONTRIBUTED_SQL

    if await conn.fetchval(STILL_CONTRIBUTED_SQL, artifact_id, graphs) is not False:
        return ""
    return (
        f"contribution removed: {artifact_id} was removed from graph "
        f"{graphs[-1]}; nothing is written there (re-ingest it to add it again)"
    )


async def _artifact_row_absent(store: Any, job: Job, artifact_id: str) -> str:
    """Why the artifact's active row cannot be confirmed in the job's
    project, or why the job's graph takes no more rows of it, or ``""``. A
    probe error answers absent: fail closed, by name."""
    from umrs.knowledge.redaction import derivation_refusal

    project_id = job_project(job)
    graphs = _graph_family(project_id, str(job.spec.get("graph_id") or ""))
    try:
        found = await store._pool.fetchval(  # type: ignore[union-attr]
            _ARTIFACT_ROW_SQL, artifact_id, project_id
        )
        if found:
            return await _contribution_removed(store._pool, artifact_id, graphs)
        redacted = await derivation_refusal(store._pool, artifact_id)
    except Exception as exc:  # noqa: BLE001 — fail closed, named
        return f"artifact row unreadable: {exc}"
    return redacted or (
        f"artifact row absent: {artifact_id} has no active row in project "
        f"{project_id} (re-ingest it)"
    )


async def _already_understood(
    store: Any, job: Job, artifact_id: str, inserted: bool, ir_id: str = ""
) -> bool:
    """The IR was there already and so is its graph (else rebuild the nodes)."""
    return not inserted and await _graph_written(store, job, artifact_id, ir_id)


# ADR-118 D-7: how an agent's IR ($3) of artifact $2 stands to what is there.
# "Pending": an IR of this extractor ($5) without a file node, which a job
# stores before it extracts. "Held": a current IR no proposed document alone
# stands on.
_AGENT_IR_SQL = """
WITH files AS (
    SELECT status, source_ir, graph_id FROM knowledge_nodes
     WHERE project_id = $1 AND node_type = 'file' AND content->>'artifact_id' = $2),
others AS (
    SELECT i.content->>'extractor_version' = $5 AS this_extractor,
           (SELECT bool_and(f.status = 'proposed') FROM files f
             WHERE f.source_ir = i.ir_id) AS all_proposed
      FROM knowledge_ir i
     WHERE i.artifact_id = $2 AND i.ir_id <> $3 AND i.status = 'current')
SELECT EXISTS (SELECT 1 FROM files WHERE status = 'established'
                AND graph_id = ANY($4::text[]) AND source_ir IS DISTINCT FROM $3),
       EXISTS (SELECT 1 FROM others WHERE this_extractor AND all_proposed IS NULL),
       EXISTS (SELECT 1 FROM others WHERE all_proposed IS NOT TRUE)
"""


async def _agent_ir_plan(
    store: Any, job: Job, artifact_id: str, ir_id: str
) -> tuple[str, bool]:
    """``(why the job leaves the document whole or "", whether its IR may
    become the artifact's current one)`` (ADR-118 D-7). An agent never reads
    an established document of the target graph another way (other bytes, or
    another extractor), and never retires an IR that is not an agent's: the
    bundle export and the dashboard read the current one."""
    if not _caused_by_agent(job):
        return "", True
    project_id = job_project(job)
    graphs = _graph_family(project_id, str(job.spec.get("graph_id") or ""))
    args = (project_id, artifact_id, ir_id, graphs, _KNOWLEDGE_EXTRACTOR_VERSION)
    established, pending, held = await store._pool.fetchrow(_AGENT_IR_SQL, *args)
    if established:
        return "the graph holds an established document read otherwise", False
    if pending:
        return "another job has read the document otherwise and not written it yet", False
    return "", not held


# Two understand jobs of one artifact decide on its IR one after the other.
_ARTIFACT_IR_LOCK_SQL = (
    "SELECT 1 FROM knowledge_artifacts WHERE artifact_id = $1 FOR NO KEY UPDATE"
)


@asynccontextmanager
async def _artifact_ir_lock(store: Any, artifact_id: str) -> Any:
    async with store._pool.acquire() as conn, conn.transaction():
        await conn.execute(_ARTIFACT_IR_LOCK_SQL, artifact_id)
        yield


def _understand_bytes(
    s3_client: Any, bucket: str, src: dict[str, Any], result: KnowledgeUnderstandResult
) -> bytes | None:
    """The artifact's real bytes — never the hash string parsed — or None
    with the reason on *result*: a row minted without bytes (rag://, loop:)
    is counted as ``no_object``, not failed (ops-watch #522/#523); a gone
    object is a typed "document content missing" failure. A text past
    READ_CAP is understood from its first MiB, and ``partial_reads`` names
    it (the run is not degraded for it: cycle-3 memfix #5); a binary
    document past it is extracted from a file on disk (memfix #2)."""
    source_ref = str(src.get("source_ref") or "")
    if names_no_object(source_ref):
        result.no_object += 1
        return None
    read = _read_bounded(
        s3_client,
        bucket,
        source_ref,
        _source_name(src),
        limit=_UNDERSTAND_PREFIX_BYTES,
        whole_text_max=canonical_identity.READ_CAP,
    )
    if read is None:
        result.failed_items.append(
            _unreadable(src["artifact_id"], s3_client, bucket, source_ref)
        )
        return None
    if read.content is None:
        result.failed_items.append(
            {"artifact_id": src["artifact_id"], "error": read.refused}
        )
    elif read.cut:
        result.partial_reads.append(
            {
                "artifact_id": src["artifact_id"],
                "reason": _understood_from_prefix(src, read),
            }
        )
    return read.content


def _understood_from_prefix(src: dict[str, Any], read: _Bounded) -> str:
    return (
        f"{src['artifact_id']} understood from its first "
        f"{_mib(len(read.content or b''))} of {_mib(read.size)} (texts are read "
        f"whole up to {_mib(canonical_identity.READ_CAP)})"
    )


async def _understand_input(
    job: Job,
    attempt: JobAttempt,
    store: Any,
    s3_client: Any,
    bucket: str,
    src: dict[str, Any],
    result: KnowledgeUnderstandResult,
    raw_sink: dict[str, bytes] | None = None,
) -> tuple[str, str, Any, Any] | None:
    """Artifact preamble for one understand extract, or None (reason recorded).

    Returns ``(artifact_id, kind, content, parsed)``; every early exit
    records its reason on *result* — never a silent skip. ``raw_sink``
    receives the artifact's bytes before text extraction (``"raw"``), for
    the ADR-116 document parser.
    """
    artifact_id = src["artifact_id"]
    kind = src.get("kind", "document")

    # Honest writes (ADR-093 D-11, wave F): no IR and no node is built for an
    # artifact whose row does not exist — its IR insert would fail the FK and
    # its nodes would hang on nothing.
    absent = await _artifact_row_absent(store, job, artifact_id)
    if absent:
        result.failed_items.append({"artifact_id": artifact_id, "error": absent})
        return None

    # Check for existing current-version IR (write-once idempotent); an IR
    # whose graph was never written is rebuilt, not skipped.
    existing = await _existing_current_ir(store, artifact_id)
    if existing and await _graph_written(store, job, artifact_id, existing):
        result.already_ir += 1
        KnowledgeEvent(
            event_type="verify",
            job_id=job.job_id,
            attempt_id=attempt.attempt_id,
            artifact_id=artifact_id,
            details=f"already has IR: {existing}",
        ).emit()
        return None

    content = _understand_bytes(s3_client, bucket, src, result)
    if content is None:
        return None
    _keep_raw(raw_sink, content)

    content, other = _text_content(src, content)
    if content is None:
        result.failed_items.append(
            {
                "artifact_id": artifact_id,
                "error": (
                    f"no understanding for {other} content: only text, code and "
                    "documents are understood"
                    if other in _NON_TEXT_KINDS
                    else other
                ),
            }
        )
        return None

    # Parse artifact
    parsed = _parse_for_understand(artifact_id, content, kind)
    if parsed is None:
        result.failed_items.append(
            {"artifact_id": artifact_id, "error": "parse returned None"}
        )
        return None
    return artifact_id, kind, content, parsed


async def _store_ir(
    store: Any,
    ir: Any,
    artifact_id: str,
    kind: str,
    result: KnowledgeUnderstandResult,
    current: bool = True,
) -> bool | None:
    """Insert the IR write-once under the artifact's next row version and
    retire the older ones; with ``current`` False it is stored as superseded
    and retires none. True = inserted, False = there already, None = failed
    (recorded on *result*).

    A kind with no IR type is refused, not stored as a document: a run output
    is first sent here as "s3_uri", and that write-once IR would block the
    correctly typed pass its ingest chains."""
    from umrs.knowledge.store import ir_type_for

    ir_type = ir_type_for(kind)
    if ir_type is None:
        error = f"no IR for artifact kind {kind!r}; not understood"
        result.failed_items.append({"artifact_id": artifact_id, "error": error})
        return None
    version = await _next_ir_version(store, artifact_id)
    try:
        inserted = await store.insert_ir(
            ir_id=ir.ir_id,
            artifact_id=artifact_id,
            ir_type=ir_type,
            content=ir.to_dict(),
            content_hash=ir.content_hash,
            version=version,
            **({} if current else {"status": "superseded"}),
        )
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.error("IR insert failed: %s: %s", artifact_id, exc)
        result.failed_items.append({"artifact_id": artifact_id, "error": str(exc)})
        return None
    if current and (inserted or await _is_superseded(store, ir.ir_id)):
        await _retire_older_irs(store, artifact_id, ir.ir_id)
    return bool(inserted)


async def _is_superseded(store: Any, ir_id: str) -> bool:
    return await store._pool.fetchval(_IR_STATUS_SQL, ir_id) == "superseded"


async def _decide_ir(
    store: Any,
    job: Job,
    ir: Any,
    artifact_id: str,
    kind: str,
    result: KnowledgeUnderstandResult,
) -> bool | None:
    """:func:`_store_ir` as :func:`_agent_ir_plan` allows it, under the
    artifact's lock. None also for a document the job leaves whole."""
    async with _artifact_ir_lock(store, artifact_id):
        kept, current = await _agent_ir_plan(store, job, artifact_id, ir.ir_id)
        if kept:
            result.kept_documents.append({"artifact_id": artifact_id, "reason": kept})
            _note_kept(result, artifact_id, 1)
            return None
        return await _store_ir(store, ir, artifact_id, kind, result, current)


async def _ir_to_graph(
    store: Any,
    job: Job,
    ir: Any,
    artifact_id: str,
    kind: str,
    result: KnowledgeUnderstandResult,
) -> bool:
    """Store the IR; whether its graph rows are still to be written. Every
    other outcome is recorded on *result*."""
    try:
        inserted = await _decide_ir(store, job, ir, artifact_id, kind, result)
    except Exception as exc:  # noqa: BLE001 — fails this artifact alone, by name
        logger.error("IR of %s not stored: %s", artifact_id, exc)
        result.failed_items.append({"artifact_id": artifact_id, "error": f"IR: {exc}"})
        return False
    if inserted is None:
        return False
    if await _already_understood(store, job, artifact_id, inserted, ir.ir_id):
        result.already_ir += 1
        return False
    return True


_DEGRADING_NOTE = "semantic extraction unavailable"


def _note_degraded(result: KnowledgeUnderstandResult, notes: list[str]) -> None:
    """An ingest that produced only structural nodes is not a clean run (it
    gates only the best-effort skill-proposal leg). Notes from a run that
    still extracted (parser fallback, pre-tagging off, windows capped or
    failed) go to ``extract_notes`` and do not degrade it."""
    degrading = [n for n in notes if n.startswith(_DEGRADING_NOTE)]
    for note in notes:
        if note not in degrading and note not in result.extract_notes:
            result.extract_notes.append(note)
    if degrading:
        result.degraded = True
        result.degraded_reason = "; ".join(
            filter(None, [result.degraded_reason, *dict.fromkeys(degrading)])
        )


async def _write_rows(
    store: Any,
    nodes: list,
    edges: list,
    artifact_id: str,
    result: KnowledgeUnderstandResult,
    scope: tuple[str, str] | None = None,
) -> bool:
    """Upsert the rows; ``scope`` = ``(project_id, scope_path)`` of a scoped
    job (ADR-108 D-4) writes and tags them in one transaction."""
    try:
        if scope is not None:
            kept = await _write_scoped_rows(store, nodes, edges, scope, artifact_id)
        else:
            kept = await _upsert_rows(store, nodes, edges)
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.error("Node/edge upsert failed: %s: %s", artifact_id, exc)
        result.failed_items.append(
            {"artifact_id": artifact_id, "error": f"graph: {exc}"}
        )
        return False
    result.nodes_created += len(nodes) - kept[0]
    result.edges_created += len(edges) - kept[1]
    _note_kept(result, artifact_id, sum(kept))
    return True


def _note_kept(result: KnowledgeUnderstandResult, artifact_id: str, kept: int) -> None:
    if kept:
        result.established_kept += kept
        logger.info("understand: %s: %d established rows kept", artifact_id, kept)


async def _upsert_rows(
    store: Any, nodes: list, edges: list, **conn: Any
) -> tuple[int, int]:
    """Upsert the rows; how many nodes and edges the store left as they were
    (an agent's write over an established row, ADR-118 D-7)."""
    kept_nodes = [await store.upsert_node(node, **conn) is False for node in nodes]
    kept_edges = [await store.upsert_edge(edge, **conn) is False for edge in edges]
    return sum(kept_nodes), sum(kept_edges)


async def _write_scoped_rows(
    store: Any,
    nodes: list,
    edges: list,
    scope: tuple[str, str],
    artifact_id: str = "",
) -> tuple[int, int]:
    """ADR-108 D-4 (S-W3a): a scoped pass's upserts and their ``scope_path``
    tags on one connection in one transaction, so no proposed row is
    committed untagged (it would read as a root proposal). The rows are
    already proposed (``_tiered_rows``); only rows this pass adds are tagged.
    ``artifact_id``: the document they belong to, which another caller may
    have ingested too since (``document_scope``). Returns
    :func:`_upsert_rows`' counts."""
    from umrs.knowledge.scope_tagging import document_scope, missing_rows

    project_id, path = scope
    async with store._pool.acquire() as conn, conn.transaction():
        tag = await document_scope(conn, project_id, artifact_id, path) if artifact_id else path
        new = await missing_rows(
            conn, [n.node_id for n in nodes], [e.edge_id for e in edges]
        )
        kept = await _upsert_rows(store, nodes, edges, conn=conn)
        await _tag_new_rows(conn, project_id, new, tag)
    return kept


async def _tag_new_rows(
    conn: Any, project_id: str, new: tuple[list[str], list[str]], tag: str | None
) -> None:
    """Tag the added ``(node ids, edge ids)``; nothing without a tag."""
    from umrs.knowledge.scope_tagging import tag_graph_rows

    if tag:
        await tag_graph_rows(conn, project_id, *new, tag)


# A re-extraction (ADR-116 extractor bump) writes new semantic rows beside
# the ones the superseded IR wrote; upserts only overwrite ids that recur.
# These statements drop the older extraction's rows that nobody reviewed:
# proposed, no ``review`` key, no established or reviewed edge attached.
_SUPERSEDED_SQL = (
    "SELECT ir_id FROM knowledge_ir WHERE artifact_id = $3 AND status = 'superseded'"
)
_DROP_STALE_SEM_NODES_SQL = f"""DELETE FROM knowledge_nodes n
 WHERE n.project_id = $1 AND n.graph_id = $2 AND n.content->>'artifact_id' = $3
   AND n.node_id LIKE 'node-sem-%' AND n.status = 'proposed'
   AND NOT (coalesce(n.content, '{{}}'::jsonb) ? 'review')
   AND n.source_ir IS DISTINCT FROM $4 AND n.source_ir IN ({_SUPERSEDED_SQL})
   AND NOT EXISTS (
       SELECT 1 FROM knowledge_edges e
        WHERE (e.source_id = n.node_id OR e.target_id = n.node_id)
          AND (e.status = 'established'
               OR coalesce(e.content, '{{}}'::jsonb) ? 'review'))"""
_DROP_STALE_SEM_EDGES_SQL = f"""DELETE FROM knowledge_edges e
 WHERE e.project_id = $1 AND e.graph_id = $2 AND e.content->>'artifact_id' = $3
   AND (e.edge_id LIKE 'edge-sem-%' OR e.edge_id LIKE 'edge-merge-%')
   AND e.status = 'proposed'
   AND NOT (coalesce(e.content, '{{}}'::jsonb) ? 'review')
   AND NOT (e.edge_id = ANY($4::text[]))
   AND EXISTS ({_SUPERSEDED_SQL})
   AND NOT EXISTS (
       SELECT 1 FROM knowledge_nodes k
        WHERE k.node_id IN (e.source_id, e.target_id) AND k.node_id LIKE 'node-sem-%'
          AND (k.status = 'established'
               OR coalesce(k.content, '{{}}'::jsonb) ? 'review'))"""


async def _drop_superseded_rows(
    store: Any, where: tuple[str, str, str, str], edges: list
) -> None:
    """Remove the unreviewed semantic rows an older IR of the artifact wrote
    and this extraction did not write again, in one transaction. ``where`` is
    ``(project_id, graph_id, artifact_id, ir_id)``. Established or reviewed
    rows, and nodes with such an edge, are never touched. The artifact is
    locked first, as in a widening, which updates the same rows. Best-effort:
    a failure is logged and rolled back, and the stale rows stay as before."""
    from umrs.knowledge.scope_tagging import lock_document

    pool = getattr(store, "_pool", None)
    if pool is None:
        return
    project_id, graph_id, artifact_id, ir_id = where
    edge_ids = [e.edge_id for e in edges]
    try:
        async with pool.acquire() as conn, conn.transaction():
            await lock_document(conn, project_id, artifact_id)
            await conn.execute(
                _DROP_STALE_SEM_EDGES_SQL, project_id, graph_id, artifact_id, edge_ids
            )
            await conn.execute(
                _DROP_STALE_SEM_NODES_SQL, project_id, graph_id, artifact_id, ir_id
            )
    except Exception as exc:  # noqa: BLE001 — stale rows are what was there before
        logger.warning("stale semantic rows of %s not dropped: %s", artifact_id, exc)


def _keep_raw(raw_sink: dict[str, bytes] | None, content: bytes) -> None:
    if raw_sink is not None:
        raw_sink["raw"] = content


async def _understand_one_artifact(
    job: Job,
    attempt: JobAttempt,
    src: dict[str, Any],
    project_id: str,
    target_graph_id: str,
    store: Any,
    s3_client: Any,
    bucket: str,
    result: KnowledgeUnderstandResult,
    *,
    origin_actor: str = "",
    ctx: _UnderstandContext | None = None,
) -> None:
    """Parse → IR → graph for one artifact (per-artifact extract).

    ``origin_actor`` (D-35): 'agent' origins land nodes/edges as
    ``proposed`` — machine-authored content is never auto-established —
    and each row records that origin and this job, so the review inbox
    names who wrote it and can establish the job's rows as one run.
    ``ctx`` (ADR-116) carries the job's vocabulary and extract mode; the
    parser and the model calls run in a worker thread, never on the loop.
    """
    from umrs.knowledge.ir import build_knowledge_ir

    ctx = ctx if ctx is not None else _UnderstandContext()
    raw_sink: dict[str, bytes] = {}
    prepared = await _understand_input(
        job, attempt, store, s3_client, bucket, src, result, raw_sink=raw_sink
    )
    if prepared is None:
        return
    artifact_id, kind, content, parsed = prepared

    ir = build_knowledge_ir(
        project_id=project_id,
        artifact_id=artifact_id,
        artifact_type=kind,
        content=content,
        extracted=parsed,
        extractor_version=_KNOWLEDGE_EXTRACTOR_VERSION,
    )
    if not await _ir_to_graph(store, job, ir, artifact_id, kind, result):
        return

    # Inserted now, or present from an attempt that died before its nodes.
    result.ir_ids.append(ir.ir_id)

    # Graph rows go into the target graph: the requesting named graph when
    # the ingest ran with graph_id in spec, otherwise the project's default
    # graph. Prose artifacts gain semantic concept/entity nodes via
    # graph-JSON import (W3) or site-LLM extraction (W2).
    inputs = _ExtractInputs(
        vocab=ctx.vocab,
        mode=ctx.mode,
        raw=raw_sink.get("raw"),
        source_name=_source_name(src),
        deadline=ctx.deadline,
    )
    notes: list[str] = []
    nodes, edges = await asyncio.to_thread(
        _nodes_edges_for_artifact,
        artifact_id,
        ir.ir_id,
        kind,
        content,
        parsed,
        project_id,
        target_graph_id,
        notes=notes,
        inputs=inputs,
    )
    _note_degraded(result, notes)
    # D-35: agent-authored content (and, K1.6, a kept assistant answer)
    # enters the two-tier graph as proposed — the establish seam (human) is
    # the only promotion; a vouched answer names its establisher.
    origin_actor = await ocr_chain.row_actor(store, artifact_id, origin_actor)
    nodes, edges = _tiered_rows(nodes, edges, job, origin_actor)
    # Extraction can take minutes: a delete may have come in between.
    absent = await _artifact_row_absent(store, job, artifact_id)
    if absent:
        result.failed_items.append({"artifact_id": artifact_id, "error": absent})
        return
    if not await _write_rows(
        store, nodes, edges, artifact_id, result, _job_scope(job, project_id)
    ):
        return
    await _drop_superseded_rows(
        store, (project_id, target_graph_id, artifact_id, ir.ir_id), edges
    )
    ctx.sem_node_ids.extend(
        n.node_id for n in nodes if str(n.node_id).startswith("node-sem-")
    )

    KnowledgeEvent(
        event_type="ingest",
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        artifact_id=artifact_id,
        ir_id=ir.ir_id,
        details=f"summary: {_build_summary(parsed)}",
    ).emit()

    # Best-effort: derive A2L link for UNDERSTAND step (ADR-017)
    _derive_a2l_link(
        artifact_id,
        a2l_artifact_id="",
        job_id=job.job_id,
        edge_kind="understand",
    )


def _parse_for_understand(
    artifact_id: str,
    content: bytes,
    kind: str,
) -> dict[str, Any] | None:
    """Parse real artifact bytes for understanding. Returns extracted dict or None."""
    from umrs.knowledge import parse_code

    ext_map = {
        "code": ".py",
        "cpp": ".cpp",
        "cuda": ".cu",
        "document": ".md",
        "schema": ".json",
        "catalog": ".json",
    }
    ext = ext_map.get(kind, ".py")
    fake_name = f"{artifact_id}{ext}"

    try:
        parsed = parse_code(fake_name, content)
        if parsed.error:
            # parse_code is fail-soft: Null-byte/undecodable sources surface
            # as ``result.error`` (Python 3.11+ raises SyntaxError for null
            # bytes; older Pythons raise ValueError through the outer path).
            # Either way the understand flow treats it as parse-rejected.
            logger.debug("Parse rejected for %s: %s", artifact_id, parsed.error)
            return None
        return {
            "modules": parsed.modules,
            "classes": [c.name for c in parsed.classes],
            "functions": [f.name for f in parsed.functions],
            "algorithms": parsed.algorithms,
            "dependencies": parsed.dependencies,
            "kernels": [k.name for k in parsed.kernels],
            "summary": parsed.summary,
            "language": parsed.language,
            "tags": parsed.tags,
        }
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning("Parse failed for %s: %s", artifact_id, exc)
        return None


def _node_id_scope(project_id: str, graph_id: str) -> str:
    """Id prefix for named graphs (default graph keeps legacy node ids)."""
    from umrs.knowledge.graph_registry import default_graph_id

    if not graph_id or graph_id == default_graph_id(project_id):
        return ""
    return f"{graph_id}-"


def _job_scope(job: Any, project_id: str) -> tuple[str, str] | None:
    """``(project_id, scope_path)`` for a scoped understand job, else None
    (ADR-108 D-4; the path rides from the ingest spec, ``_run_scope_path``)."""
    from umrs.knowledge.scope_overlay import scoped_spec_path

    path = scoped_spec_path(getattr(job, "spec", None))
    return (project_id, path) if path else None


def _tiered_rows(nodes: list, edges: list, job: Any, origin_actor: str) -> tuple[list, list]:
    """The rows in the tier the job's spec gives them (``tier_stamp``):
    proposed and stamped for an agent origin or a kept /save answer; a
    vouched /save stamps its human-tier rows with the establisher (rows
    already proposed, e.g. K-1 extractions, keep their own stamp)."""
    from umrs.knowledge.scope_overlay import scoped_spec_path, scoped_tier_stamp
    from umrs.knowledge.session_turns import tier_stamp

    proposed, stamp = tier_stamp(
        {**job.spec, "origin_actor": origin_actor},
        job.job_id,
        str(getattr(job, "user_id", "") or ""),
    )
    # ADR-108 D-4 (S-W3a): a scoped job never writes established rows.
    proposed, stamp = scoped_tier_stamp(
        proposed, stamp, scoped_spec_path(job.spec), job.job_id
    )
    if proposed:
        return _as_proposed_tier(nodes, edges, stamp=stamp)
    if not stamp:
        return nodes, edges
    return _stamp_established(nodes, stamp), _stamp_established(edges, stamp)


def _stamp_established(rows: list, stamp: dict[str, Any]) -> list:
    """*stamp* merged into the content of each established row."""
    import dataclasses

    return [
        dataclasses.replace(row, content={**(row.content or {}), **stamp})
        if row.status == "established"
        else row
        for row in rows
    ]


def _as_proposed_tier(
    nodes: list, edges: list, stamp: dict[str, Any] | None = None
) -> tuple[list, list]:
    """D-35: stamp nodes/edges with the proposed tier (agent origin, 0106).

    Frozen dataclasses → ``dataclasses.replace``; confidence stays 0.0 —
    an unreviewed machine extraction claims no confidence it cannot show.
    ``stamp`` keys go into each row's content (its origin, the writing
    job), so the review inbox can say where the row came from.
    """
    import dataclasses

    extra = dict(stamp or {})

    def _tier(rows: list) -> list:
        return [
            dataclasses.replace(
                row,
                status="proposed",
                confidence=0.0,
                content={**(row.content or {}), **extra},
            )
            for row in rows
        ]

    return _tier(nodes), _tier(edges)


_PROSE_KINDS = {"document", "schema", "catalog"}
_EXCERPT_MAX = 2000


def _with_excerpt(nodes: list, kind: str, content: bytes) -> list:
    """Attach a bounded text excerpt to the file node for prose artifacts.

    Structure nodes (classes/functions/kernels) are code-oriented; document
    text has no structured representation — without an excerpt, prose phrases
    are simply not present in graph content and the K3 ILIKE query can never
    find the document. Code artifacts keep metadata-only file nodes.
    """
    if kind not in _PROSE_KINDS or not nodes:
        return nodes
    excerpt = content.decode("utf-8", errors="replace")[:_EXCERPT_MAX].strip()
    if excerpt:
        import dataclasses

        nodes = [
            dataclasses.replace(
                nodes[0], content={**nodes[0].content, "excerpt": excerpt}
            ),
            *nodes[1:],
        ]
    return nodes


def _build_nodes(
    artifact_id: str,
    ir_id: str,
    parsed: dict[str, Any],
    project_id: str,
    graph_id: str = "",
) -> list:  # list[KnowledgeNode]
    """Build KnowledgeNode entries from parsed code output.

    When ``graph_id`` targets a NAMED graph (not the project default), node
    ids are prefixed with it so one artifact can live in multiple graphs
    without node_id collisions.
    """
    from umrs.knowledge.store import KnowledgeNode

    scope = _node_id_scope(project_id, graph_id)
    nodes: list = []

    file_id = f"node-file-{scope}{artifact_id}"
    nodes.append(
        KnowledgeNode(
            node_id=file_id,
            project_id=project_id,
            label=artifact_id,
            node_type="file",
            content={"artifact_id": artifact_id, "ir_id": ir_id},
            content_hash=_sha256_hex(f"file-{scope}{artifact_id}".encode()),
            source_ir=ir_id,
            graph_id=graph_id,
        )
    )

    for cls_name in parsed.get("classes", []):
        nid = f"node-class-{scope}{cls_name}-{artifact_id}"
        nodes.append(
            KnowledgeNode(
                node_id=nid,
                project_id=project_id,
                label=cls_name,
                node_type="class",
                content={"artifact_id": artifact_id, "parent": file_id},
                content_hash=_sha256_hex(
                    f"class-{scope}{cls_name}-{artifact_id}".encode()
                ),
                source_ir=ir_id,
                graph_id=graph_id,
            )
        )

    for fn_name in parsed.get("functions", []):
        nid = f"node-fn-{scope}{fn_name}-{artifact_id}"
        nodes.append(
            KnowledgeNode(
                node_id=nid,
                project_id=project_id,
                label=fn_name,
                node_type="function",
                content={"artifact_id": artifact_id},
                content_hash=_sha256_hex(f"fn-{scope}{fn_name}-{artifact_id}".encode()),
                source_ir=ir_id,
                graph_id=graph_id,
            )
        )

    return nodes


def _build_edges(nodes: list) -> list:  # list[KnowledgeEdge]
    """Create parent-child edges between nodes."""
    from umrs.knowledge.store import KnowledgeEdge

    edges: list = []
    for node in nodes:
        if node.node_type == "class":
            for n in nodes:
                if n.node_type == "file":
                    edges.append(
                        KnowledgeEdge(
                            edge_id=f"edge-{n.node_id}-contains-{node.node_id}",
                            project_id=node.project_id,
                            source_id=n.node_id,
                            target_id=node.node_id,
                            relation_type="contains",
                            content={"role": "parent"},
                            graph_id=node.graph_id,
                        )
                    )
        elif node.node_type == "function":
            for n in nodes:
                if n.node_type == "class" and node.content.get("parent") == n.node_id:
                    edges.append(
                        KnowledgeEdge(
                            edge_id=f"edge-{n.node_id}-defines-{node.node_id}",
                            project_id=node.project_id,
                            source_id=n.node_id,
                            target_id=node.node_id,
                            relation_type="defines",
                            content={"role": "method"},
                            graph_id=node.graph_id,
                        )
                    )
                    break
    return edges


# ── Semantic extraction (prose → concept/entity graph) ───────────────────────

# DB CHECK constraint allows only these node categories; semantic extraction
# maps every LLM/graph-JSON type onto one of them (raw label survives in
# content["semantic_type"] for UI coloring).
_ENTITY_TYPES = {
    "paper",
    "dataset",
    "software",
    "application",
    "person",
    "institution",
    "model",
    "code",
    "notebook",
    "figure",
    "result",
    "material",
}

# The extraction prompt is built from the graph's vocabulary since ADR-116
# (knowledge/llm_extract.system_prompt); the fixed 13-type list is gone.

def _semantic_db_type(semantic_type: str) -> str:
    """Semantic label → DB-allowed node_type (content keeps the raw label)."""
    return "entity" if semantic_type.strip().lower() in _ENTITY_TYPES else "concept"


def _slug_label(value: Any, *, max_len: int = 40) -> str:
    """Stable slug for node/edge id construction."""
    text = "".join(ch if ch.isalnum() else "-" for ch in str(value).lower())
    slug = "-".join(part for part in text.split("-") if part)
    return slug[:max_len] or "node"


_ID_SLUG_MAX = 40
_UNCUT = 1 << 20


def _id_slug(value: Any) -> str:
    """Slug for a semantic node or edge id, at most 40 characters. A longer
    slug is cut to 31 and given an 8-hex hash of the whole slug, so two
    names that share their first 40 characters never share an id (they
    overwrote each other before ADR-116)."""
    full = _slug_label(value, max_len=_UNCUT)
    if len(full) <= _ID_SLUG_MAX:
        return full
    digest = hashlib.sha256(full.encode("utf-8")).hexdigest()[:8]
    return f"{full[: _ID_SLUG_MAX - 9]}-{digest}"


def _name_key(value: Any) -> str:
    """Uncut slug: the lookup key of a node name or id within one payload."""
    return _slug_label(value, max_len=_UNCUT)


def _first_str(*values: Any, default: str = "") -> str:
    """First non-empty trimmed string value (keeps or-chains out of CCN)."""
    for value in values:
        text = "" if value is None else str(value).strip()
        if text:
            return text
    return default


def _norm_graph_nodes(raw_nodes: list) -> list[dict[str, Any]]:
    """Raw payload nodes → canonical id/name/type dicts."""
    nodes: list[dict[str, Any]] = []
    for entry in raw_nodes:
        if not isinstance(entry, dict):
            continue
        name = _first_str(entry.get("name"), entry.get("label"), entry.get("id"))
        if not name:
            continue
        nodes.append(
            {
                "id": _first_str(entry.get("id"), default=name),
                "name": name,
                "type": _first_str(
                    entry.get("type"), entry.get("category"), default="concept"
                ),
            }
        )
    return nodes[:80]


def _norm_graph_edges(raw_edges: list) -> list[dict[str, Any]]:
    """Raw payload edges → canonical source/target/relation dicts."""
    edges: list[dict[str, Any]] = []
    for entry in raw_edges:
        if not isinstance(entry, dict):
            continue
        source = _first_str(entry.get("source"), entry.get("from"))
        target = _first_str(entry.get("target"), entry.get("to"))
        if not source or not target:
            continue
        edges.append(
            {
                "source": source,
                "target": target,
                "relation": _first_str(
                    entry.get("label"),
                    entry.get("relation"),
                    entry.get("type"),
                    default="related",
                ),
            }
        )
    return edges[:160]


def _first_list(data: dict, *keys: str) -> list:
    """First key whose value is a list (keeps or-chains out of CCN)."""
    for key in keys:
        value = data.get(key)
        if isinstance(value, list):
            return value
    return []


def _normalize_graph_payload(data: Any) -> dict[str, Any] | None:
    """Pre-built graph JSON → canonical {'nodes', 'edges'} shape, or None.

    Accepts nodes/entities + edges/relations/links arrays with the usual
    field aliases (id/name/label; source/target/from/to; type/label/relation).
    """
    if not isinstance(data, dict):
        return None
    raw_nodes = _first_list(data, "nodes", "entities")
    raw_edges = _first_list(data, "edges", "relations", "links")
    if not raw_nodes:
        return None
    nodes = _norm_graph_nodes(raw_nodes)
    if not nodes:
        return None
    return {"nodes": nodes, "edges": _norm_graph_edges(raw_edges)}


def _detect_graph_payload(text: str) -> dict[str, Any] | None:
    """Artifact text that is itself a serialized knowledge graph (W3)."""
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        return _normalize_graph_payload(json.loads(stripped))
    except (json.JSONDecodeError, ValueError):
        return None


def _is_chat_endpoint(ep: Any) -> bool:
    """A registry row that serves general chat (the resolver's ``chat`` role)."""
    from umrs.orchestrator.registry_route import is_chat_row

    return is_chat_row(ep)


def _served_model_name(ep: Any) -> str:
    meta = getattr(ep, "metadata", None) or {}
    return str(meta.get("served_model_name") or ep.model)


def _registry_chat_candidates(project_id: str) -> list[Any]:
    """READY/DEGRADED chat rows the project may use: its own, then system-shared
    (ungated; the resolver gates them, DEC-063)."""
    from umrs.orchestrator.registry_route import registry_rows

    return registry_rows(project_id, "chat")


def _extract_chat_endpoint(project_id: str) -> tuple[str, str] | None:
    """(base_url, model) for semantic extraction, or None when none is usable.

    An explicit UMRS_AGENT_LITELLM_URL wins (the resolver's one declared
    exception, DEC-063), so sites that configured it keep their behaviour.
    Otherwise ``extra.service_roles.knowledge_extraction`` supplies this
    front's role order, or the ADR-106 defaults below apply. Resolution stays
    behind the gated registry resolver (ADR-068, gap D-63): a sensitive project
    is never handed a public passthrough row (refused by name,
    ``source_class_refused``, 2026-11-24). UMRS_KNOWLEDGE_EXTRACT_MODEL, when
    set, still pins one model or ADR-106 role alias (ADR-116 D-2).
    """
    from umrs.knowledge.service_roles import resolve_service_role_candidates
    from umrs.orchestrator import registry_route

    wanted = os.environ.get("UMRS_KNOWLEDGE_EXTRACT_MODEL", "").strip()
    try:
        explicit = registry_route.agent_url_exception(project_id)
        if explicit:
            return explicit, wanted or "gpt-oss"
        rows = _registry_chat_candidates(project_id)
        if wanted:
            candidates = _ranked_candidates(
                registry_route.resolve_candidates(project_id, wanted, rows=rows)
            )
        else:
            candidates = resolve_service_role_candidates(
                project_id,
                "knowledge_extraction",
                role="chat",
                default_roles=_EXTRACT_ROLE_ORDER,
                avoid_roles=_EXTRACT_AVOID_ROLES,
                rows=rows,
            )
    except registry_route.RegistryRouteRefused as exc:
        logger.warning("Extraction endpoint refused: %s", exc)
        return None
    if not candidates:
        return None
    best = _ranked_candidates(candidates)[0] if wanted else candidates[0]
    return best.litellm_url, _served_model_name(best)


# Extraction prefers these ADR-106 roles, in order, and takes a vision or OCR
# model only when nothing else serves chat: on rccs the first registry row
# was svc-vision (Qwen3.6-35B-A3B), whose reply never fitted the token cap
# (2026-11-14, every window of a 10-window paper unparsed).
_EXTRACT_ROLE_ORDER = ("svc-fast", "svc-chat")
_EXTRACT_AVOID_ROLES = ("svc-vision", "svc-vision2", "svc-ocr")


def _role_models(alias: str) -> set[str]:
    """The models an ADR-106 role alias serves on this site (empty when the
    roster cannot be read)."""
    try:
        from umrs.orchestrator.provision_roster import role_alias_models

        return set(role_alias_models(alias))
    except Exception as exc:  # noqa: BLE001 — ranking falls back to registry order
        logger.debug("role alias %s unresolved: %s", alias, exc)
        return set()


def _candidate_rank(ep: Any, preferred: list[set[str]], avoid: set[str]) -> int:
    names = {ep.model, _served_model_name(ep)}
    for rank, models in enumerate(preferred):
        if names & models:
            return rank
    return len(preferred) + (1 if names & avoid else 0)


def _ranked_candidates(candidates: list[Any]) -> list[Any]:
    """Candidates in the order extraction should try them (stable)."""
    preferred = [_role_models(alias) for alias in _EXTRACT_ROLE_ORDER]
    avoid = set().union(*(_role_models(alias) for alias in _EXTRACT_AVOID_ROLES))
    return sorted(candidates, key=lambda ep: _candidate_rank(ep, preferred, avoid))


#: Request fields that switch a reasoning model's thinking off. Qwen3-family
#: models on rccs (svc-fast, svc-vision) otherwise spend the whole reply
#: budget reasoning and return an empty answer; measured through the gateway
#: on 2026-11-14 (svc-fast: 0 entities with thinking, 13 without).
_THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def _extract_thinking_off() -> bool:
    """``UMRS_KNOWLEDGE_EXTRACT_THINKING``: off (default) unless ``on``/``1``/``true``."""
    value = os.environ.get("UMRS_KNOWLEDGE_EXTRACT_THINKING", "").strip().lower()
    return value not in {"on", "1", "true", "yes"}


def _extract_chat(
    messages: list[dict[str, Any]],
    *,
    response_format: dict[str, Any] | None = None,
    **kw: Any,
) -> str:
    """One extraction call. The JSON-mode attempt also switches thinking off;
    the plain retry ``llm_extract`` makes after a 4xx sends neither field, so
    a server that refuses ``chat_template_kwargs`` still gets an answer."""
    from umrs.knowledge import llm_chat

    extra = _THINKING_OFF if response_format is not None and _extract_thinking_off() else None
    return llm_chat.chat_completion(
        messages, response_format=response_format, extra_body=extra, **kw
    )


# The slowest decode rate the default call timeout allows for (tok/s per
# stream). A laptop-class model decodes ~30 tok/s, RIKYU ~57 tok/s per stream
# (fewer with four windows in flight on one endpoint).
_EXTRACT_MIN_DECODE_TOK_S = 25.0


def _extract_timeout(max_tokens: int = 0) -> float:
    """Seconds allowed for one extraction call.

    UMRS_KNOWLEDGE_EXTRACT_TIMEOUT, when set, wins (at least 5 s). Otherwise
    the timeout covers a reply that runs to ``max_tokens`` at
    ``_EXTRACT_MIN_DECODE_TOK_S``, and never less than 60 s: the call is not
    streamed, so the whole reply must arrive inside it (ADR-116 raised the
    cap from 1800 to 2500 tokens, UMRS_KNOWLEDGE_EXTRACT_MAX_TOKENS; 2500
    tokens need 100 s at 25 tok/s).
    Measured 2026-10-09: the same 5-sentence note took 4.6 s or 16.3 s, and
    once timed out at 60 s.
    """
    floor = max(60.0, max_tokens / _EXTRACT_MIN_DECODE_TOK_S)
    raw = os.environ.get("UMRS_KNOWLEDGE_EXTRACT_TIMEOUT", "").strip()
    if not raw:
        return floor
    try:
        return max(5.0, float(raw))
    except ValueError:
        return floor


def _extract_failed(notes: list[str], reason: str) -> None:
    logger.warning("LLM prose extraction unavailable: %s", reason)
    notes.append(f"semantic extraction unavailable: {reason}")


def _llm_extract_document(
    text: str, project_id: str = "", notes: list[str] | None = None, **kw: Any
) -> dict[str, Any] | None:
    """Site-LLM semantic extraction for prose artifacts (W2; ADR-116 D-2).

    The whole text is read in windows (``knowledge.llm_extract``), blocking:
    the understand job calls this from a worker thread. Keyword options:
    ``vocab`` (the job's extraction vocabulary; default the built-in one),
    ``extract_mode`` (``full`` | ``lite`` = one window | ``off`` = no call),
    ``parser_id`` (recorded in each evidence item).

    Disabled with UMRS_KNOWLEDGE_LLM_EXTRACT=0. Any failure still degrades to
    the structural file-node view and the job still succeeds — but the reason
    is appended to ``notes`` so the run is reported as degraded rather than as
    a clean ingest that silently produced an empty graph.
    """
    if _llm_extract_disabled():
        return None
    from umrs.knowledge.llm_extract import normalize_mode

    sink = notes if notes is not None else []
    mode = normalize_mode(kw.get("extract_mode"))
    if mode == "off":
        return None
    target = kw.get("target") or _extract_chat_endpoint(project_id)
    if target is None:
        _extract_failed(sink, _NO_ENDPOINT)
        return None
    return _windowed_extract(text, target, sink, mode, kw)


def _windowed_extract(
    text: str, target: tuple[str, str], notes: list[str], mode: str, kw: dict[str, Any]
) -> dict[str, Any] | None:
    import functools

    from umrs.knowledge import llm_extract, pretag

    base_url, model = target
    settings = llm_extract.ExtractSettings.from_env()
    vocab = kw.get("vocab") or llm_extract.default_vocabulary()
    chat = functools.partial(
        _extract_chat,
        model=model,
        base_url=base_url,
        api_key=None,
        max_tokens=settings.max_tokens,
        timeout=_extract_timeout(settings.max_tokens),
        reasoning_fallback=True,
    )
    request = llm_extract.ExtractRequest(
        chat=chat,
        model=model,
        vocab=vocab,
        mode=mode,
        parser_id=str(kw.get("parser_id") or "raw"),
        tagger=pretag.window_tagger(vocab, notes, deadline=kw.get("deadline")),
        settings=settings,
        deadline=kw.get("deadline"),
    )
    payload = llm_extract.extract_document(text, request, notes)
    if payload is None:
        logger.warning("LLM prose extraction produced nothing: %s", notes[-1:])
    return payload


# The node_type values the DB CHECK constraint allows (migrations/0055).
_NODE_TYPES = frozenset(
    {"class", "function", "file", "module", "concept", "entity", "relationship"}
)


def _node_bucket(entry: dict[str, Any], semantic_type: str) -> str:
    """The vocabulary's bucket for the node (ADR-116 D-6) when it is one the
    DB allows, else today's rule (entity types vs concept)."""
    bucket = str(entry.get("bucket") or "")
    return bucket if bucket in _NODE_TYPES else _semantic_db_type(semantic_type)


def _semantic_content(
    entry: dict[str, Any], artifact_id: str, semantic_type: str, name: str, extractor: str
) -> dict[str, Any]:
    """Node content; an extractor payload (ADR-116 [C-ING]) adds aliases,
    evidence, the extractor id and, for an unclassified type, ``type_raw``."""
    content: dict[str, Any] = {
        "artifact_id": artifact_id,
        "semantic_type": semantic_type,
        "source": str(entry.get("id") or name),
    }
    if not extractor:
        return content
    content.update(
        aliases=list(entry.get("aliases") or []),
        evidence=list(entry.get("evidence") or []),
        extractor=extractor,
    )
    if semantic_type == "unclassified":
        content["type_raw"] = str(entry.get("type_raw") or "")
    return content


@dataclass(frozen=True)
class _SemScope:
    """The ids and graph one artifact's semantic rows are written under."""

    artifact_id: str
    ir_id: str
    project_id: str
    graph_id: str
    scope: str
    extractor: str


def _semantic_node(entry: dict[str, Any], where: _SemScope) -> tuple[Any, str]:
    """One KnowledgeNode and its id slug."""
    from umrs.knowledge.store import KnowledgeNode

    name = " ".join(str(entry.get("name", "")).split())[:120]
    semantic_type = str(entry.get("type", "concept")).strip().lower()
    slug = _id_slug(entry.get("id") or name)
    node_id = f"node-sem-{where.scope}{slug}-{where.artifact_id}"
    node = KnowledgeNode(
        node_id=node_id,
        project_id=where.project_id,
        label=name,
        node_type=_node_bucket(entry, semantic_type),
        content=_semantic_content(
            entry, where.artifact_id, semantic_type, name, where.extractor
        ),
        content_hash=_sha256_hex(f"sem-{where.scope}{node_id}".encode()),
        source_ir=where.ir_id,
        graph_id=where.graph_id,
    )
    return node, slug


def _relation_of(entry: dict[str, Any], extractor: str) -> tuple[str, str]:
    """``(relation_type, id part)``: a vocabulary relation as the extractor
    mapped it (an unmatched ``related_to`` keeps its raw phrase in the id),
    else today's slug of the payload's relation."""
    if not extractor:
        relation = _slug_label(entry.get("relation", "related"), max_len=40)
        return relation, relation
    relation = str(entry.get("relation") or "related_to")
    raw = str(entry.get("rel_raw") or "")
    return relation, _id_slug(f"{relation}-{raw}" if raw else relation)


def _semantic_edge(
    entry: dict[str, Any], ids: dict[str, tuple[str, str]], where: _SemScope
) -> Any | None:
    """One relation edge, or None when an endpoint is unknown or both are one."""
    from umrs.knowledge.store import KnowledgeEdge

    source = ids.get(_name_key(entry.get("source", "")))
    target = ids.get(_name_key(entry.get("target", "")))
    if not source or not target or source[0] == target[0]:
        return None
    relation, rel_part = _relation_of(entry, where.extractor)
    content: dict[str, Any] = {"semantic": True, "artifact_id": where.artifact_id}
    if where.extractor:
        content["extractor"] = where.extractor
    if entry.get("rel_raw"):
        content["rel_raw"] = str(entry["rel_raw"])
    return KnowledgeEdge(
        edge_id=(
            f"edge-sem-{where.scope}{source[1]}-{rel_part}-{target[1]}-{where.artifact_id}"
        ),
        project_id=where.project_id,
        source_id=source[0],
        target_id=target[0],
        relation_type=relation,
        content=content,
        graph_id=where.graph_id,
    )


def _mentions_edge(node: Any, slug: str, where: _SemScope) -> Any:
    from umrs.knowledge.store import KnowledgeEdge

    file_part = f"{where.scope}{where.artifact_id}"  # the id shape since W2
    return KnowledgeEdge(
        edge_id=f"edge-merge-{where.scope}{file_part}-{slug}-{where.artifact_id}",
        project_id=where.project_id,
        source_id=f"node-file-{where.scope}{where.artifact_id}",
        target_id=node.node_id,
        relation_type="mentions",
        content={"semantic": True, "artifact_id": where.artifact_id},
        graph_id=where.graph_id,
    )


def _semantic_nodes_edges(
    artifact_id: str,
    ir_id: str,
    project_id: str,
    graph_id: str,
    payload: dict[str, Any],
) -> tuple[list, list]:
    """Normalized graph payload → KnowledgeNode/KnowledgeEdge rows (W2/W3).

    Node ids carry the artifact suffix, so the same concept ingested from two
    documents stays distinct (ADR-116 D-7 proposes ``same_as`` between them);
    'mentions' edges link each semantic node to its source file node. A
    payload from the windowed extractor (``payload["extractor"]``) carries
    mapped types, buckets, aliases and evidence into the rows.
    """
    where = _SemScope(
        artifact_id=artifact_id,
        ir_id=ir_id,
        project_id=project_id,
        graph_id=graph_id,
        scope=_node_id_scope(project_id, graph_id),
        extractor=str(payload.get("extractor") or ""),
    )
    nodes: list = []
    slugs: list[str] = []
    ids: dict[str, tuple[str, str]] = {}
    for entry in payload.get("nodes", []):
        node, slug = _semantic_node(entry, where)
        ids[_name_key(entry.get("id") or node.label)] = (node.node_id, slug)
        ids.setdefault(_name_key(node.label), (node.node_id, slug))
        nodes.append(node)
        slugs.append(slug)
    edges = [
        edge
        for entry in payload.get("edges", [])
        if (edge := _semantic_edge(entry, ids, where)) is not None
    ]
    edges += [_mentions_edge(n, slug, where) for n, slug in zip(nodes, slugs, strict=True)]
    return nodes, edges


@dataclass(frozen=True)
class _ExtractInputs:
    """Per-artifact extraction inputs beside the text (ADR-116): the job's
    vocabulary and extract mode, the artifact's original bytes and name (the
    document parser reads them; the text the caller has stays the text
    chunking and embedding use)."""

    vocab: Any = None
    mode: str = "full"
    raw: bytes | None = None
    source_name: str = ""
    # The understand job's extraction deadline (``time.monotonic()``).
    deadline: float | None = None

    def bound(self) -> dict[str, Any]:
        """``{"timeout_s": the parse budget}`` when a deadline is set, else
        ``{}`` (the parser's own default cap): ``docmodels_budget``, so the
        parse has its own per-document cap outside the LLM budget and never
        runs past the deadline plus that cap."""
        if self.deadline is None:
            return {}
        from umrs.knowledge.ingest_models import docmodels_budget

        return {"timeout_s": docmodels_budget(self.deadline)}


def _parsed_text(
    text: str, kind: str, notes: list[str], inputs: _ExtractInputs
) -> tuple[str, str]:
    """``(extraction text, parser id)`` through the D-1 parser seam; the
    Docling parse runs inside its docmodels budget (``_ExtractInputs.bound``)."""
    from umrs.knowledge.doc_parse import parse_for_extraction

    raw = inputs.raw if inputs.raw is not None else text.encode("utf-8")
    parsed = parse_for_extraction(
        raw, inputs.source_name, kind, fallback_text=text, **inputs.bound()
    )
    notes.extend(parsed.notes)
    return parsed.text, parsed.parser


def _extraction_input(
    text: str, kind: str, notes: list[str], inputs: _ExtractInputs
) -> tuple[str, str, str]:
    """``(text, mode, parser id)`` the model reads. An agent session-history
    package is read as its turn texts, one window at most."""
    from umrs.knowledge.llm_extract import session_history_text

    history = session_history_text(text)
    if history is not None:
        mode = "off" if inputs.mode == "off" else "lite"
        return history, mode, "session-history"
    if inputs.mode == "off":
        return text, "off", "raw"
    parsed, parser_id = _parsed_text(text, kind, notes, inputs)
    return parsed, inputs.mode, parser_id


def _llm_extract_disabled() -> bool:
    """UMRS_KNOWLEDGE_LLM_EXTRACT=0 (or false) turns semantic extraction off."""
    return os.environ.get("UMRS_KNOWLEDGE_LLM_EXTRACT", "1") in ("0", "false")


_NO_ENDPOINT = "no READY chat endpoint in the registry and UMRS_AGENT_LITELLM_URL unset"


def _endpoint_before_parse(
    kind: str, project_id: str, notes: list[str], inputs: _ExtractInputs
) -> dict[str, Any] | None:
    """``{"target": ...}`` resolved before a Docling parse (a parse whose
    text no model could read is wasted work), ``{}`` when the parse is
    cheap, or None (reason noted) when no chat endpoint is usable."""
    from umrs.knowledge.doc_parse import wants_docling

    if inputs.mode == "off" or not wants_docling(inputs.source_name, kind):
        return {}
    target = _extract_chat_endpoint(project_id)
    if target is None:
        _extract_failed(notes, _NO_ENDPOINT)
        return None
    return {"target": target}


def _model_payload(
    text: str, kind: str, project_id: str, notes: list[str], inputs: _ExtractInputs
) -> dict[str, Any] | None:
    """The site-LLM payload for structure-free prose, or None (mode off,
    extraction switched off, or no endpoint: then nothing is parsed)."""
    if _llm_extract_disabled():
        return None
    extra = _endpoint_before_parse(kind, project_id, notes, inputs)
    if extra is None:
        return None
    text, mode, parser_id = _extraction_input(text, kind, notes, inputs)
    if mode == "off":
        return None
    return _llm_extract_document(
        text,
        project_id=project_id,
        notes=notes,
        vocab=inputs.vocab,
        extract_mode=mode,
        parser_id=parser_id,
        deadline=inputs.deadline,
        **extra,
    )


def _nodes_edges_for_artifact(
    artifact_id: str,
    ir_id: str,
    kind: str,
    content: bytes,
    parsed: dict[str, Any],
    project_id: str,
    target_graph_id: str,
    notes: list[str] | None = None,
    inputs: _ExtractInputs | None = None,
) -> tuple[list, list]:
    """Structural nodes/edges plus, for prose artifacts, semantic ones.

    Order matters: graph-JSON artifacts (W3) import verbatim; ordinary prose
    without code structure falls back to site-LLM extraction (W2).

    K-1 (ADR-084 D-2, accepted 2026-10-24): entities and relations a model
    extracted are a judgement, so they land ``proposed`` whoever uploaded
    the document. The document node, the deterministic structure and a
    graph-JSON payload the author wrote keep the actor's tier (the caller
    demotes everything for agent origins).

    Blocking (document parser, model calls): the understand job runs it in a
    worker thread (ADR-116).
    """
    nodes = _build_nodes(
        artifact_id, ir_id, parsed, project_id, graph_id=target_graph_id
    )
    nodes = _with_excerpt(nodes, kind, content)
    edges = _build_edges(nodes)
    if kind not in _PROSE_KINDS:
        return nodes, edges
    text = content.decode("utf-8", errors="replace")
    payload = _detect_graph_payload(text)
    model_extracted = payload is None and len(nodes) == 1
    if model_extracted:
        # Structural parse found nothing semantic → LLM extraction (W2).
        sink = notes if notes is not None else []
        payload = _model_payload(text, kind, project_id, sink, inputs or _ExtractInputs())
    if payload is not None:
        sem_nodes, sem_edges = _semantic_nodes_edges(
            artifact_id, ir_id, project_id, target_graph_id, payload
        )
        if model_extracted:
            sem_nodes, sem_edges = _as_proposed_tier(
                sem_nodes, sem_edges, stamp={"origin_actor": "extracted"}
            )
        nodes = [*nodes, *sem_nodes]
        edges = [*edges, *sem_edges]
    return nodes, edges


# ── Result Persistence ───────────────────────────────────────────────────────


# Written into the attempt result only when set (truthy).
_OPTIONAL_RESULT_KEYS = (
    "archive_key",
    "work_level_proposals_left_out",
    "edges_to_left_out_nodes",
    "partial_reads",
    "extract_notes",
    "same_as_proposed",
    "established_kept",
    "kept_documents",
    "skipped_stages",
    "ocr_jobs",
)


def _write_result(attempt: JobAttempt, result: Any) -> None:
    """Store job result in attempt metrics."""
    result_dict = {
        "artifact_ids": result.artifact_ids if hasattr(result, "artifact_ids") else [],
        "ir_ids": result.ir_ids if hasattr(result, "ir_ids") else [],
        "nodes_created": getattr(result, "nodes_created", 0),
        "edges_created": getattr(result, "edges_created", 0),
        "already_ir": getattr(result, "already_ir", 0),
        "no_object": getattr(result, "no_object", 0),
        "failed_items": result.failed_items if hasattr(result, "failed_items") else [],
        "degraded": getattr(result, "degraded", False),
        "degraded_reason": getattr(result, "degraded_reason", ""),
    }
    for key in _OPTIONAL_RESULT_KEYS:
        value = getattr(result, key, None)
        if value:
            result_dict[key] = value
    attempt.metrics["result"] = json.dumps(result_dict)
    logger.info(
        "Job result written: type=%s degraded=%s",
        type(result).__name__,
        result_dict.get("degraded", False),
    )


# ── Status Checkers ──────────────────────────────────────────────────────────


def _knowledge_ref_counts(ref: str, key: str) -> int:
    """Parse `key=N` out of a `type|k=v|k=v` backend_ref (0 when absent)."""
    for part in ref.split("|")[1:]:
        if part.startswith(f"{key}="):
            value = part.split("=", 1)[1]
            return int(value) if value.isdigit() else 0
    return 0


class KnowledgeIngestStatusChecker(BackendStatusChecker):
    """Status checker for synchronous knowledge-ingest jobs.

    Honesty rule (audit B7): an attempt where every source failed is a
    failure, not a success — the legacy prefix-only mapping reported
    ``failed=N`` jobs as ``succeeded`` while nothing was ingested.
    """

    @property
    def job_type(self) -> JobType:
        return JobType.KNOWLEDGE_INGEST

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        if not attempt.backend_ref:
            return AttemptCheckResult.failed("No backend reference")
        ref = attempt.backend_ref
        if ref.startswith("knowledge_ingest|"):
            artifacts = _knowledge_ref_counts(ref, "artifacts")
            failed = _knowledge_ref_counts(ref, "failed")
            if artifacts == 0 and failed > 0:
                return AttemptCheckResult.failed(
                    _with_first_failure(
                        f"ingest: all {failed} source(s) failed, 0 artifacts stored", attempt
                    )
                )
            return AttemptCheckResult.succeeded(
                metrics={"verified_after_submit": True},
                detail=ocr_chain.stage_detail(attempt),
            )
        return AttemptCheckResult.failed("Unexpected backend reference")


class KnowledgeUnderstandStatusChecker(BackendStatusChecker):
    """Status checker for synchronous knowledge-understand jobs."""

    @property
    def job_type(self) -> JobType:
        return JobType.KNOWLEDGE_UNDERSTAND

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        if not attempt.backend_ref:
            return AttemptCheckResult.failed("No backend reference")
        ref = attempt.backend_ref
        if ref.startswith("knowledge_understand|"):
            ir_ids = _knowledge_ref_counts(ref, "ir_ids")
            already = _knowledge_ref_counts(ref, "already")
            failed = _knowledge_ref_counts(ref, "fail")
            media = _knowledge_ref_counts(ref, "media")
            if ir_ids + already + media == 0 and failed > 0:
                return AttemptCheckResult.failed(
                    _with_first_failure(
                        f"understand: all {failed} artifact(s) failed, no IR produced", attempt
                    )
                )
            return AttemptCheckResult.succeeded(
                metrics={"verified_after_submit": True},
                detail=ocr_chain.stage_detail(attempt),
            )
        return AttemptCheckResult.failed("Unexpected backend reference")


def _with_first_failure(message: str, attempt: Any) -> str:
    """``message`` plus the first failed item's reason from the stored result,
    so the job says why — "no embedding model for image content", not only a
    count."""
    try:
        stored = json.loads((getattr(attempt, "metrics", None) or {}).get("result") or "{}")
        items = stored.get("failed_items") or []
        reason = str(items[0].get("error") or "") if items else ""
    except (AttributeError, TypeError, ValueError):
        reason = ""
    return f"{message} — {reason}" if reason else message


_EMBED_DEGRADED_DETAIL = {
    "no_dsn": "degraded: no knowledge database configured — no vectors written",
}


def _embed_degraded_result(ref: str) -> AttemptCheckResult:
    if "reason=no_pool" in ref:
        return AttemptCheckResult.failed(
            "embed: knowledge database configured but unreachable — no vectors "
            "written (the job retries)"
        )
    if "reason=no_embedder" in ref:
        # Maintainer decision 2026-10-09: the image bundles a text embedder, so
        # lacking one is a failure, not an opt-out.
        return AttemptCheckResult.failed(
            "embed: no text embedding model (UMRS_KNOWLEDGE_EMBED_MODEL is not a "
            "staged model dir, and the bundled e5-base-v2 is absent) — nothing embedded"
        )
    reason = next((r for r in _EMBED_DEGRADED_DETAIL if f"reason={r}" in ref), "")
    return AttemptCheckResult.succeeded(
        metrics={"verified_after_submit": True, "degraded": True},
        detail=_EMBED_DEGRADED_DETAIL.get(reason, "degraded: no vectors written"),
    )


class KnowledgeEmbedStatusChecker(BackendStatusChecker):
    """Status checker for synchronous knowledge-embed jobs.

    ``mode=degraded`` refs for an opt-out site (no embedder, no knowledge
    database configured) are documented no-ops: embed is an opt-in stage, so
    the attempt succeeds — with a detail `r4 job describe` prints, because a
    green ingest with zero vectors was invisible (defect-wave 2026-10-08 #2).
    A configured database that is unreachable is transient and fails, so the
    job retries instead of losing the document's vectors. Genuine failures
    (0 embedded with failing artifacts) fail honestly.
    """

    @property
    def job_type(self) -> JobType:
        return JobType.KNOWLEDGE_EMBED

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        if not attempt.backend_ref:
            return AttemptCheckResult.failed("No backend reference")
        ref = attempt.backend_ref
        if ref.startswith("knowledge_embed|"):
            if "mode=degraded" in ref:
                return _embed_degraded_result(ref)
            embedded = _knowledge_ref_counts(ref, "embedded")
            failed = _knowledge_ref_counts(ref, "failed")
            if embedded == 0 and failed > 0:
                return AttemptCheckResult.failed(
                    _with_first_failure(
                        f"embed: all {failed} artifact(s) failed, 0 vectors written", attempt
                    )
                )
            return AttemptCheckResult.succeeded(
                metrics={"verified_after_submit": True},
                detail=(
                    _with_first_failure(f"{failed} artifact(s) not embedded", attempt)
                    if failed
                    else None
                ),
            )
        return AttemptCheckResult.failed("Unexpected backend reference")


# ── KnowledgeEmbedBackend ──────────────────────────────────────────────────────
#
# Audit B3 (2026-08-25): the durable ingest lane produced graph nodes but never
# embeddings — knowledge_node_embeddings existed (0075) with zero writers from
# the KNOWLEDGE_INGEST → KNOWLEDGE_UNDERSTAND chain, leaving the vector plane
# permanently blind to fresh ingestion. This backend closes the gap:
# artifact bytes → chunks → canonical chunk nodes (part_of the file node) →
# one vector row per chunk node.
#
# Offline invariant: the embedder is a pre-staged local SentenceTransformer
# directory — UMRS_KNOWLEDGE_EMBED_MODEL, else the e5-base-v2 the umrs-server
# image bundles (knowledge/text_embedder.py; maintainer decision 2026-10-09:
# text embedding works out of the box). Names are never resolved via the
# network. Without a staged model, or for a modality no embedder serves
# (images, audio, video, binary), the work FAILS — never a quiet no-op.

_NODE_EMBED_MODEL_ENV = TEXT_EMBEDDER_ENV
_NODE_EMBED_CHUNK_TOKENS_ENV = "UMRS_KNOWLEDGE_EMBED_CHUNK_TOKENS"
_NODE_EMBED_MAX_CHUNKS_ENV = "UMRS_KNOWLEDGE_EMBED_MAX_CHUNKS"

_node_embedder: Any = None
_node_embedder_unavailable: bool = False


def _get_node_embedder() -> Any:
    """Resolve the site-local node embedder, or None when not pre-staged.

    Only local directories are accepted: model downloads at runtime are
    forbidden by the platform offline rule, so a bare HF id fails closed.
    """
    global _node_embedder, _node_embedder_unavailable
    if _node_embedder is not None:
        return _node_embedder
    if _node_embedder_unavailable:
        return None
    model_path = configured_text_embedder()
    if not os.path.isdir(model_path):
        logger.warning(
            "%s=%r is not a pre-staged model directory — node embedding "
            "disabled (runtime model downloads are forbidden)",
            _NODE_EMBED_MODEL_ENV,
            model_path,
        )
        _node_embedder_unavailable = True
        return None
    try:
        from langchain_community.embeddings import SentenceTransformerEmbeddings

        _node_embedder = SentenceTransformerEmbeddings(model_name=model_path)
    except Exception as exc:  # noqa: BLE001 — degrade, never crash the chain
        logger.warning("node embedder init failed (%s): %s", model_path, exc)
        _node_embedder_unavailable = True
        return None
    return _node_embedder


def _reset_node_embedder_for_tests() -> None:
    """Test hook: drop the cached embedder/unavailable flag between cases."""
    global _node_embedder, _node_embedder_unavailable
    _node_embedder = None
    _node_embedder_unavailable = False


_EMBED_BATCH_ARTIFACTS = 16  # texts per chunk+embed call (one sandbox per batch)


def _artifact_text(
    src: dict[str, Any], s3_client: Any, bucket: str, result: KnowledgeEmbedResult
) -> str | None:
    """The artifact's text, or None (failure/skip recorded on ``result``)."""
    artifact_id = src.get("artifact_id", "")
    if not artifact_id:
        result.failed_items.append({"artifact_id": "", "error": "missing artifact_id"})
        return None
    content = _embed_bytes(src, s3_client, bucket, result)
    if content is None:
        return None
    from umrs.knowledge.retrieval.hydrate import decode_chunked

    raw, other = _text_content(src, content)
    text = decode_chunked(raw) if raw is not None else ""
    other = other or _not_text_reason(raw or b"", text)
    if other:
        result.failed_items.append(_not_embeddable(artifact_id, other))
        return None
    if not text:
        result.skipped += 1
        return None
    return text


def _embed_read_bytes() -> int:
    """The bytes of a text the embed job reads: room for the chunks it keeps
    (``UMRS_KNOWLEDGE_EMBED_MAX_CHUNKS`` chunks of
    ``UMRS_KNOWLEDGE_EMBED_CHUNK_TOKENS`` tokens, 16 bytes a token), at least
    256 KiB. It read and embedded every chunk and kept the first 128: 8 MiB
    of text embedded 8656 chunks, and a 400 MiB upload was read whole
    (cycle-3 P1, 2026-10-22)."""
    cap = max(int(os.environ.get(_NODE_EMBED_MAX_CHUNKS_ENV, "128")), 1)
    tokens = max(int(os.environ.get(_NODE_EMBED_CHUNK_TOKENS_ENV, "256")), 1)
    return max(cap * tokens * 16, 256 * 1024)


def read_chunked_bytes(
    s3_client: Any, bucket: str, source_ref: str, name: str = ""
) -> _Bounded | None:
    """The bytes of an artifact the embed job chunks — a text's first
    :func:`_embed_read_bytes`, a binary document whole within READ_CAP (its
    extracted text past it) —
    shared with retrieval, which slices chunks out of the same text."""
    return _read_bounded(
        s3_client, bucket, source_ref, name, limit=_embed_read_bytes(), whole_text_max=0
    )


def _embed_bytes(
    src: dict[str, Any], s3_client: Any, bucket: str, result: KnowledgeEmbedResult
) -> bytes | None:
    """The bytes the embed job chunks, or None (the failure on *result*); a
    text cut short is named in ``result.cut_texts``."""
    artifact_id, source_ref = src["artifact_id"], str(src.get("source_ref") or "")
    read = read_chunked_bytes(s3_client, bucket, source_ref, _source_name(src))
    if read is None:
        result.failed_items.append(
            _unreadable(artifact_id, s3_client, bucket, source_ref)
        )
        return None
    if read.content is None:
        result.failed_items.append(_not_embeddable(artifact_id, read.refused))
    elif read.cut:
        result.cut_texts.add(artifact_id)
    return read.content


def _unreadable(
    artifact_id: str, s3_client: Any, bucket: str, source_ref: str
) -> dict[str, Any]:
    """The failure of an artifact whose bytes could not be read: permanent
    only when the object is gone (ADR-093 D-11, 2026-10-11)."""
    missing = _object_gone(s3_client, bucket, source_ref)
    if not missing:
        return {
            "artifact_id": artifact_id,
            "error": "artifact content unavailable",
            "permanent": False,
        }
    return {
        "artifact_id": artifact_id,
        "error": _content_missing(source_ref),
        "code": "content_missing",
        "permanent": True,
    }


def _not_embeddable(artifact_id: str, other: str) -> dict[str, Any]:
    """The failure of content this site has no embedder for: permanent."""
    error = (
        f"no embedding model for {other} content: this site embeds text "
        f"only ({configured_text_embedder()})"
        if other in _NON_TEXT_KINDS
        else other
    )
    return {"artifact_id": artifact_id, "error": error, "permanent": True}


# The share of control characters (beyond tab/newline/CR/FF/VT) above which
# decoded bytes are binary, not text: random bytes decode to about 20%, a log
# with colour escapes to a few percent (2026-10-10).
_CONTROL_CHAR_SHARE = 0.10
_CONTROL_CHARS = re.compile(r"[\x01-\x08\x0e-\x1f\x7f]")


def _not_text_reason(raw: bytes, text: str) -> str:
    """Why decoded artifact bytes are no text to chunk ("" = they are).

    The text the chunker sees has its NUL bytes removed (Postgres refuses
    them, ``hydrate.decode_chunked``), so NUL no longer stops binary bytes
    by accident: a zip container the extractor did not open (DOCX, XLSX, a
    PPTX without its name) and binary bytes under a text name are refused
    here, by name, per artifact."""
    if raw.startswith(b"PK\x03\x04"):
        return (
            "document with no extractable text (a zip container: this lane "
            "extracts PDF and PPTX only)"
        )
    sample = text[:8192]
    controls = len(_CONTROL_CHARS.findall(sample))
    if sample and controls > _CONTROL_CHAR_SHARE * len(sample):
        return "content is not text (binary bytes under a text name)"
    return ""


async def _embed_one_artifact(
    store: Any,
    src: dict[str, Any],
    project_id: str,
    graph_id: str,
    chunk_embedder: Any,
    s3_client: Any,
    bucket: str,
    result: KnowledgeEmbedResult,
) -> None:
    """Chunk + embed one artifact and write its chunk nodes + vector rows."""
    text = _artifact_text(src, s3_client, bucket, result)
    if text is None:
        return
    embedded = (await _chunk_and_embed_batch(store, chunk_embedder, [(src, text)]))[0]
    await _write_embedded_chunks(
        store, src["artifact_id"], project_id, graph_id, embedded, result
    )


# ADR-093 D-11 (C9): after a re-chunk to n chunks, the artifact's chunks n..
# in this scope are orphans; deleting the node takes its part_of edge and its
# vector with it (ON DELETE CASCADE, migrations 0055/0075). Candidates are the
# part_of edges into the file node plus the exact ids n..cap-1 (a node whose
# edge write never happened); a candidate must carry the writer's own id for
# its index, so another scope or another artifact can never match.
_DELETE_ORPHAN_CHUNKS_SQL = (
    "DELETE FROM knowledge_nodes n "
    "WHERE n.node_id IN ("
    "SELECT e.source_id FROM knowledge_edges e "
    "WHERE e.target_id = $1 AND e.relation_type = 'part_of' "
    "UNION SELECT unnest($2::text[])) "
    "AND n.project_id = $3 "
    "AND n.content->>'kind' = 'chunk' "
    "AND n.content->>'artifact_id' = $4 "
    "AND n.node_id = $5 || (n.content->>'chunk_index') "
    "AND CASE WHEN n.content->>'chunk_index' ~ '^[0-9]{1,9}$' "
    "THEN (n.content->>'chunk_index')::int >= $6 ELSE false END"
)
# ADR-093 D-11 / ADR-083 D-2: a rewritten chunk keeps one vector per space
# and no vector of a text it no longer has. Rows on the written chunks under
# another model name go when they sit in the writer's space (the same model
# staged under another path, which the dense lane would rank beside the new
# vector) or record another text's md5 (the cut before a re-chunk).
_DELETE_STALE_VECTORS_SQL = (
    "DELETE FROM knowledge_node_embeddings e "
    "USING unnest($1::text[], $2::text[]) AS w(node_id, md5) "
    "WHERE e.node_id = w.node_id AND e.model_name <> $3 "
    "AND (e.model_name = $4 OR e.model_name LIKE $5 "
    "OR (e.content_hash <> '' AND e.content_hash <> w.md5))"
)
# The header title of a sent-v1 chunk: the artifact's metadata title, else
# (in chunking.pick_title) its first markdown heading, else its source name.
_ARTIFACT_LABELS_SQL = (
    "SELECT artifact_id, metadata->>'title', title, metadata->>'source_name', "
    "metadata->>'staged_from' FROM knowledge_artifacts "
    "WHERE artifact_id = ANY($1::text[])"
)


@dataclass(frozen=True)
class _ChunkTarget:
    """Where one artifact's chunks go (node ids: the writer's scheme, which
    the neighbour merge and the orphan delete rely on)."""

    artifact_id: str
    project_id: str
    graph_id: str
    scope: str
    scheme: str
    # S-W5b: set for an OCR text, whose chunks are written proposed.
    ocr: ocr_chain.OcrChunks | None = None

    @property
    def file_node_id(self) -> str:
        return f"node-file-{self.scope}{self.artifact_id}"

    @property
    def chunk_prefix(self) -> str:
        return f"node-chunk-{self.scope}{self.artifact_id}-"

    def chunk_id(self, index: int) -> str:
        return f"{self.chunk_prefix}{index}"


def _chunk_content(
    target: _ChunkTarget, index: int, chunk: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """``(node content, search_text)`` of one chunk. ``chunk_md5`` is the
    body's md5; a sent-v1 ``search_text`` is header, newline, body, and
    ``header_chars`` says where the body starts (hydrate's md5 rule).

    Postgres refuses NUL in TEXT and JSONB. The embed job's text has none
    (``hydrate.decode_chunked``); a body that still carries one keeps its
    md5 and offsets, its excerpt loses the NUL, and it stores no
    ``search_text`` (``content.nul_in_body``) — the row is written, never
    the whole batch failed."""
    from umrs.knowledge.chunking import FIXED_V0, header_search_text

    body = chunk["text"]
    nul = "\x00" in body
    content: dict[str, Any] = {
        "kind": "chunk",
        "artifact_id": target.artifact_id,
        "chunk_index": index,
        "chunk_start": chunk.get("start"),
        "chunk_end": chunk.get("end"),
        "chunk_md5": hashlib.md5(body.encode("utf-8")).hexdigest(),
        "excerpt": body.replace("\x00", "")[:500],
        "origin": "knowledge_embed",
        "chunk_scheme": target.scheme,
        **(target.ocr.fields(chunk) if target.ocr else {}),
    }
    if nul:
        content["nul_in_body"] = True
    if target.scheme == FIXED_V0:
        # ADR-093 D-6: the full body for the lexical lanes
        return content, None if nul else body
    header = str(chunk.get("header") or "")
    search_text, header_chars = header_search_text(header, body)
    content.update(
        header=header,
        section=str(chunk.get("section") or ""),
        header_chars=header_chars,
    )
    if isinstance(chunk.get("num_tokens"), int):
        content["num_tokens"] = chunk["num_tokens"]
    return content, None if nul else search_text


# ADR-118 D-7: the tier of the artifact's file node and of its stored chunks,
# locked so that nobody establishes one while the job writes.
_DOCUMENT_TIERS_SQL = (
    "SELECT n.node_type = 'file', n.status, n.content->>'origin_actor', "
    "n.content->>'job_id', n.node_id, n.scope_path, n.discard_event "
    "FROM knowledge_nodes n "
    "WHERE n.node_id IN (SELECT unnest($1::text[]) "
    "UNION SELECT e.source_id FROM knowledge_edges e "
    "WHERE e.target_id = ANY($1::text[]) AND e.relation_type = 'part_of') "
    "AND (n.node_type = 'file' OR n.content->>'kind' = 'chunk') "
    "FOR NO KEY UPDATE OF n"
)


class _ChunkTier(NamedTuple):
    """The stamp of a write's proposed chunks (``{}``: all established), and
    the stored chunks that are established and stay so."""

    stamp: dict[str, Any]
    established: frozenset[str] = frozenset()


def _chunk_edge_id(target: _ChunkTarget, index: int) -> str:
    return f"edge-{target.chunk_id(index)}-part-of-{target.file_node_id}"


def _caused_by_agent(job: Any) -> bool:
    """Whether an agent or a work level caused the job: it only proposes."""
    from umrs.knowledge.actors import AGENT_ACTOR, normalize_actor
    from umrs.knowledge.scope_overlay import scoped_spec_path

    spec = getattr(job, "spec", None) or {}
    by_agent = normalize_actor(spec.get("origin_actor")) == AGENT_ACTOR
    return by_agent or bool(scoped_spec_path(spec))


def _agent_stamp(job: Any) -> dict[str, Any]:
    """The stamp of an embed job an agent or a work level caused, else ``{}``.
    It names the understand job, so one "establish run" takes the document
    and its chunks."""
    from umrs.knowledge.actors import AGENT_ACTOR

    if not _caused_by_agent(job):
        return {}
    return {
        "origin_actor": AGENT_ACTOR,
        "job_id": str(job.spec.get("parent_job_id") or job.job_id),
    }


async def _document_rows(conn: Any, target: _ChunkTarget, bound: int) -> list[Any]:
    """The file node and the stored chunks (``_DOCUMENT_TIERS_SQL``), locked.
    ``bound``: the chunk ids the write can touch without a part_of edge."""
    ids = [target.file_node_id, *(target.chunk_id(i) for i in range(bound))]
    return await conn.fetch(_DOCUMENT_TIERS_SQL, ids)


def _chunk_tier(
    target: _ChunkTarget, own: dict[str, Any], rows: list[Any]
) -> _ChunkTier | None:
    """The tier this write's chunks take, or None when the write must not
    happen: an agent never rewrites chunks that are established. Another job
    (a re-embed) writes them all, and keeps a proposed document proposed.
    New chunks of an OCR text are always proposed (S-W5b).
    ``rows``: :func:`_document_rows`."""
    established = frozenset(
        str(row[4]) for row in rows if not row[0] and row[1] == "established"
    )
    if own and established:
        return None
    if target.ocr:
        return _ChunkTier(target.ocr.stamp, established)
    return _ChunkTier(own or _stored_stamp(rows), established)


def _stored_stamp(rows: list[Any]) -> dict[str, Any]:
    """The stamp of the document's first proposed row, else ``{}``."""
    from umrs.knowledge.actors import AGENT_ACTOR

    stored = next((row for row in rows if row[1] == "proposed"), None)
    if stored is None:
        return {}
    stamp = {"origin_actor": stored[2] or AGENT_ACTOR, "job_id": stored[3]}
    return {key: value for key, value in stamp.items() if value}


async def _chunk_scope(
    conn: Any, target: _ChunkTarget, job: Any, rows: list[Any]
) -> tuple[str | None, str | None]:
    """ADR-108 D-4: the tag of the chunks this write adds, and the event that
    discarded their document (D-5). A document's chunks share both: those of
    its stored proposed chunks, else of its file node (none when that is
    established: everybody sees it); else the job's scope."""
    from umrs.knowledge.scope_tagging import document_scope

    # The file node (row[0] true) after the chunks.
    stored = sorted((r for r in rows if r[0] or r[1] == "proposed"), key=lambda r: bool(r[0]))
    if stored:
        first = stored[0]
        return (first[5], first[6]) if first[1] == "proposed" else (None, None)
    scope = _job_scope(job, target.project_id)
    if scope is None:
        return None, None
    tag = await document_scope(conn, target.project_id, target.artifact_id, scope[1])
    return tag, None


async def _new_chunk_rows(
    conn: Any, target: _ChunkTarget, count: int
) -> tuple[list[str], list[str]]:
    """The chunk and edge ids of the first ``count`` chunks not stored yet."""
    from umrs.knowledge.scope_tagging import missing_rows

    return await missing_rows(
        conn,
        [target.chunk_id(i) for i in range(count)],
        [_chunk_edge_id(target, i) for i in range(count)],
    )


async def _write_chunk(
    store: Any,
    conn: Any,
    target: _ChunkTarget,
    index: int,
    chunk: dict[str, Any],
    vector: Any,
    model_name: str,
    tier: _ChunkTier,
    modality: str = "text",
) -> str | None:
    """One chunk node, its part_of edge and its vector, on ``conn`` (the
    artifact's transaction); returns the chunk's md5 (the body's), or None
    when the store kept an established chunk, whose vector then stays too.
    ``modality`` is the modality admitted by the writer's resolved space.
    With a stamp the rows land proposed and carry it, except a chunk that is
    established already."""
    from umrs.knowledge.rag_upload_mint import MINT_CHUNK_CLASS, MINT_PART_OF_RELATION
    from umrs.knowledge.store import KnowledgeEdge, KnowledgeNode

    chunk_id = target.chunk_id(index)
    content, search_text = _chunk_content(target, index, chunk)
    chunk_md5 = content["chunk_md5"]
    node = KnowledgeNode(
        node_id=chunk_id,
        project_id=target.project_id,
        label=f"chunk {index} of {target.artifact_id}",
        node_type="entity",
        content=content,
        content_hash=chunk_md5,
        graph_id=target.graph_id,
        search_text=search_text,
        node_class=MINT_CHUNK_CLASS,
    )
    edge = KnowledgeEdge(
        edge_id=_chunk_edge_id(target, index),
        project_id=target.project_id,
        source_id=chunk_id,
        target_id=target.file_node_id,
        relation_type="part_of",
        content={"kind": "part_of", "origin": "knowledge_embed"},
        graph_id=target.graph_id,
        relation_class=MINT_PART_OF_RELATION,
    )
    if tier.stamp:
        (proposed,), (edge,) = _as_proposed_tier([node], [edge], stamp=tier.stamp)
        node = node if chunk_id in tier.established else proposed
    if await store.upsert_node(node, conn=conn) is False:
        return None
    await store.upsert_edge(edge, conn=conn)
    await store.upsert_node_embedding(
        chunk_id,
        model_name,
        vector,
        content_hash=chunk_md5,
        modality=modality,
        conn=conn,
    )
    return chunk_md5


def _deleted_rows(status: Any) -> int:
    """Rows a ``DELETE n`` command status reports (0 when it names none)."""
    try:
        return int(str(status).rsplit(" ", 1)[-1])
    except ValueError:
        return 0


async def _drop_chunks_from(
    conn: Any, target: _ChunkTarget, keep: int, bound: int
) -> int:
    """Delete the artifact's chunks ``keep``.. in this scope — an earlier cut
    left them — with their edges and vectors, on ``conn`` (the artifact's
    transaction). Returns the nodes removed."""
    exact = [target.chunk_id(i) for i in range(keep, max(keep, bound))]
    status = await conn.execute(
        _DELETE_ORPHAN_CHUNKS_SQL,
        target.file_node_id,
        exact,
        target.project_id,
        target.artifact_id,
        target.chunk_prefix,
        keep,
    )
    return _deleted_rows(status)


async def _drop_stale_vectors(
    conn: Any, target: _ChunkTarget, md5s: list[str | None], model_name: str
) -> int:
    """Delete the written chunks' vectors under other model names that are
    stale: same space, or another text's md5, on ``conn`` (the artifact's
    transaction). A None md5 is a chunk that was not written. Returns the
    rows removed."""
    from umrs.knowledge.retrieval.dense import same_space_pattern
    from umrs.knowledge.text_embedder import embedding_space

    written = {target.chunk_id(i): md5 for i, md5 in enumerate(md5s) if md5}
    if not written:
        return 0
    status = await conn.execute(
        _DELETE_STALE_VECTORS_SQL,
        list(written),
        list(written.values()),
        model_name,
        embedding_space(model_name),
        same_space_pattern(model_name),
    )
    return _deleted_rows(status)


async def _with_ocr(conn: Any, target: _ChunkTarget, is_ocr: bool) -> _ChunkTarget:
    """The target, for an OCR text with what its chunks record (S-W5b)."""
    if not is_ocr:
        return target
    ocr = await ocr_chain.ocr_chunks(conn, target.artifact_id, target.file_node_id)
    return replace(target, ocr=ocr)


def _admitted_modality(space: EmbeddingSpace) -> str:
    """The text lane's modality, or the resolved space's non-text modality."""
    return "text" if "text" in space.modalities else space.modalities[0]


async def _write_embedded_chunks(
    store: Any,
    artifact_id: str,
    project_id: str,
    graph_id: str,
    embedded: dict[str, Any],
    result: KnowledgeEmbedResult,
    job: Any = None,
) -> None:
    """Write chunk nodes + part_of edges + vectors for one artifact.

    ``job`` gives the rows their tier (:func:`_chunk_tier`, ADR-118 D-7).

    Honest writes (ADR-093 D-11): after writing n chunks, the artifact's
    chunks n.. from an earlier cut are deleted with their vectors, and so are
    stale vectors of the n written ones (:func:`_drop_stale_vectors`); the
    per-artifact cap stays (``UMRS_KNOWLEDGE_EMBED_MAX_CHUNKS``, 128) and the
    stamp records the scheme, ``chunks_total`` and ``chunks_indexed``. The
    scheme is the one the worker reports (none: fixed-v0).

    Wave F (2026-10-11): all of it — the artifact-row check, the file-node
    lookup, every node, edge and vector, both deletes — is ONE transaction.
    Each write used to autocommit on its own pool connection, so a failed
    edge left a committed chunk node with no edge and no vector (3 such
    orphans on the stand-alone stack). An artifact without its active row
    writes nothing and fails by name. The stamp stays best-effort after the
    commit.
    """
    from umrs.knowledge.chunking import resolve_scheme
    from umrs.knowledge.embedding_metadata import ChunkStamp
    from umrs.knowledge.scope_tagging import discard_rows

    chunks, vectors = embedded.get("chunks") or [], embedded.get("vectors") or []
    if not chunks:
        result.skipped += 1
        return
    pool = getattr(store, "_pool", None)
    if pool is None:
        raise RuntimeError(f"no knowledge pool: chunks of {artifact_id} not written")
    scheme = resolve_scheme(embedded.get("scheme"))
    wanted = _ChunkTarget(
        artifact_id, project_id, graph_id, _node_id_scope(project_id, graph_id), scheme
    )
    model_name = configured_text_embedder()
    cap = int(os.environ.get(_NODE_EMBED_MAX_CHUNKS_ENV, "128"))
    pairs, total = _kept_chunks(chunks, vectors, cap, artifact_id in result.cut_texts)
    async with pool.acquire() as conn, conn.transaction():
        space = await _require_embedding_space(conn, model_name)
        admitted_modality = _admitted_modality(space)
        is_ocr = await _require_artifact_row(conn, wanted)
        target = await _with_ocr(conn, await _resolve_target(conn, wanted), is_ocr)
        rows = await _document_rows(conn, target, cap)
        tier = _chunk_tier(target, _agent_stamp(job), rows)
        if tier is None:
            logger.info("embed: %s keeps its established chunks", artifact_id)
            result.skipped += 1
            return
        scope_tag, discarded = await _chunk_scope(conn, target, job, rows)
        new = await _new_chunk_rows(conn, target, len(pairs))
        md5s = [
            await _write_chunk(
                store,
                conn,
                target,
                i,
                chunk,
                vector,
                model_name,
                tier,
                admitted_modality,
            )
            for i, (chunk, vector) in enumerate(pairs)
        ]
        await _tag_new_rows(conn, project_id, new, scope_tag)
        await discard_rows(conn, *new, discarded)
        removed = await _drop_chunks_from(conn, target, len(pairs), cap) if pairs else 0
        stale = await _drop_stale_vectors(conn, target, md5s, model_name)
    kept = md5s.count(None)
    result.nodes_embedded += len(pairs) - kept
    result.established_kept += kept
    if not pairs:
        return
    result.chunks_removed += removed
    result.vectors_removed += stale
    stamp = ChunkStamp(scheme=scheme, total=total, indexed=len(pairs))
    _note_truncation(artifact_id, stamp, result)
    await _stamp_embedded(store, artifact_id, model_name, len(vectors[0]), stamp)


async def _require_embedding_space(conn: Any, model_name: str) -> EmbeddingSpace:
    """ADR-083 D-1 (slice KN-S5): refuse vectors of a model no active
    embedding space owns, before anything is written (inside the artifact's
    transaction, so a refusal writes nothing). The refusal is not permanent:
    registering the space and re-running the embed repairs it. Return the
    resolved space so the vector write records its admitted modality."""
    from umrs.knowledge.embedding_space_guard import require_writer_space
    from umrs.knowledge.embedding_space_site import site_embedding_spaces

    return await require_writer_space(conn, model_name, site_spaces=site_embedding_spaces)


def _kept_chunks(
    chunks: list[Any], vectors: list[Any], cap: int, cut: bool
) -> tuple[list[tuple[Any, Any]], int]:
    """``(the (chunk, vector) pairs written, the chunk total stamped)``.

    A text read only up to the embed budget (``cut``) ends at the cut: its
    last two chunks may differ from the whole text's (the cut ends a
    sentence, a short tail merges back), so they are not written — except
    the first, which is always kept: a cut text of one or two chunks (a
    single-line FASTA or hex dump is one tokenizer word) wrote nothing, no
    stamp and no failure (cycle-3 memfix #3). Its total — the chunks of the
    part read, a lower bound — always exceeds the chunks written, so the
    truncation is reported."""
    if cut:
        kept = max(len(chunks) - 2, min(len(chunks), 1))
        chunks, vectors = chunks[:kept], vectors[:kept]
    pairs = list(zip(chunks, vectors))[: max(cap, 0)]
    total = max(len(chunks), len(pairs) + 1) if cut else len(chunks)
    return pairs, total


# Wave F: the artifact's active row, locked against a delete for the length
# of the write (FOR SHARE).
# It answers 'ocr' for the text OCR read (S-W5b), else 'row'.
_ARTIFACT_ROW_LOCK_SQL = (
    "SELECT CASE WHEN metadata ? 'ocr' THEN 'ocr' ELSE 'row' END "
    "FROM knowledge_artifacts WHERE artifact_id = $1 "
    "AND project_id = $2 AND status = 'active' "
    "AND NOT coalesce(metadata, '{}'::jsonb) ? 'redacted' FOR SHARE"
)


class _ArtifactRowAbsent(RuntimeError):
    """The artifact has no active row in the project: nothing is written."""


async def _require_artifact_row(conn: Any, target: _ChunkTarget) -> bool:
    """Refuse by name an artifact without its active row in the project, or
    one removed from the target graph. The second is its own statement: it
    must see what a delete the lock waited for has committed. True: the
    artifact is an OCR text."""
    row = await conn.fetchval(
        _ARTIFACT_ROW_LOCK_SQL, target.artifact_id, target.project_id
    )
    if not row:
        from umrs.knowledge.redaction import derivation_refusal

        raise _ArtifactRowAbsent(
            await derivation_refusal(conn, target.artifact_id)
            or f"artifact row absent: {target.artifact_id} has no active row in "
            f"project {target.project_id}; no chunk written (re-ingest it)"
        )
    graphs = _graph_family(target.project_id, target.graph_id)
    removed = await _contribution_removed(conn, target.artifact_id, graphs)
    if removed:
        raise _ArtifactRowAbsent(removed)
    return row == "ocr"


# The chunks of an artifact hang on its file node in the graph (part_of; the
# 0055 edge FK). The writer's own id scope for the graph is checked first (a
# primary-key read); only when that node is absent are the artifact's file
# nodes in the graph listed: an imported named-graph bundle restores its rows
# into graph '' under their source scope (ids ``node-file-g-<src>-<art>``),
# and a re-embed must replace those chunks in place, not write a chunk 0
# whose edge has no target (review chunk-data-6, 2026-10-10). The lock makes
# two embed writers of one document wait for each other (``_chunk_tier``).
_FILE_NODE_SQL = (
    "SELECT 1 FROM knowledge_nodes WHERE node_id = $1 AND project_id = $2 "
    "FOR NO KEY UPDATE"
)
_FILE_NODES_SQL = (
    "SELECT node_id FROM knowledge_nodes WHERE project_id = $1 "
    "AND node_type = 'file' AND content->>'artifact_id' = $2 "
    "AND graph_id = ANY($3::text[]) FOR NO KEY UPDATE"
)
_FILE_NODE_PREFIX = "node-file-"


class _NoFileNode(RuntimeError):
    """No single file node of the artifact in the graph to hang chunks on.
    ``permanent`` when the lookup succeeded and found none or several (a
    re-ingest, not a retry, repairs it); a failed read is transient."""

    def __init__(self, message: str, *, permanent: bool = False) -> None:
        super().__init__(message)
        self.permanent = permanent


def _graph_family(project_id: str, graph_id: str) -> list[str]:
    """The graph ids one id scope covers: the default graph and legacy ''."""
    from umrs.knowledge.graph_registry import default_graph_id

    default = default_graph_id(project_id)
    return ["", default] if graph_id in ("", default) else [graph_id]


def _scope_of(node_id: str, artifact_id: str) -> str | None:
    """The id scope a file node id carries (``node-file-{scope}{artifact}``)."""
    if not (node_id.startswith(_FILE_NODE_PREFIX) and node_id.endswith(artifact_id)):
        return None
    scope = node_id[len(_FILE_NODE_PREFIX) : len(node_id) - len(artifact_id)]
    return scope if scope == "" or scope.endswith("-") else None


async def _file_node_scopes(conn: Any, target: _ChunkTarget) -> set[str]:
    """The id scopes of the artifact's file nodes in the target's graph,
    read and locked on ``conn`` (the artifact's transaction). A failed read
    raises by name: fail closed, never the writer's own scope on a guess
    (wave F — that fallback committed chunk nodes whose edge then failed)."""
    family = _graph_family(target.project_id, target.graph_id)
    try:
        own = target.file_node_id
        if await conn.fetchval(_FILE_NODE_SQL, own, target.project_id):
            return {target.scope}
        rows = await conn.fetch(
            _FILE_NODES_SQL, target.project_id, target.artifact_id, family
        )
    except Exception as exc:
        raise _NoFileNode(
            f"file node of {target.artifact_id} unreadable: {exc}; no chunk written"
        ) from exc
    scopes = (_scope_of(str(row[0]), target.artifact_id) for row in rows)
    return {scope for scope in scopes if scope is not None}


async def _resolve_target(conn: Any, target: _ChunkTarget) -> _ChunkTarget:
    """The target whose file node exists: the writer's scope, else the one
    scope the artifact's file node in this graph carries. Refused by name
    when there is none (or several), or when it cannot be read — never a
    chunk without its edge."""
    scopes = await _file_node_scopes(conn, target)
    if target.scope in scopes:
        return target
    if len(scopes) == 1:
        return replace(target, scope=next(iter(scopes)))
    where = target.graph_id or "the default graph"
    raise _NoFileNode(
        f"no single file node of {target.artifact_id} in {where} "
        f"({len(scopes)} found): its chunks would have no part_of target — "
        "re-ingest the artifact",
        permanent=True,
    )


def _note_truncation(
    artifact_id: str, stamp: Any, result: KnowledgeEmbedResult
) -> None:
    if stamp.indexed < stamp.total:
        result.chunks_truncated += 1
        logger.warning(
            "embed: artifact %s has %d chunks; %d indexed (%s)",
            artifact_id,
            stamp.total,
            stamp.indexed,
            _NODE_EMBED_MAX_CHUNKS_ENV,
        )


async def _stamp_embedded(
    store: Any, artifact_id: str, model_name: str, dim: int, chunks: Any = None
) -> None:
    """The artifact's embedding metadata now tells the truth (model, dim,
    current; with ``chunks``, its chunk scheme and counts) — best-effort: a
    failed stamp never undoes written vectors."""
    pool = getattr(store, "_pool", None)
    if pool is None or not model_name:
        return
    from umrs.knowledge.embedding_metadata import stamp_artifact_embedded

    try:
        await stamp_artifact_embedded(
            pool, artifact_id, model=model_name, dim=dim, chunks=chunks
        )
    except Exception as exc:  # noqa: BLE001 — metadata stamp is best-effort beside the vectors
        logger.warning("embedding stamp failed for %s: %s", artifact_id, exc)


async def _record_permanent_failures(
    pool: Any, result: KnowledgeEmbedResult, chunk_embedder: Any
) -> None:
    """Record the artifacts this run failed for good under the site's model
    and scheme, so the next KNOWLEDGE_REINDEX pass passes them over (ADR-093
    D-11, 2026-10-11) — best-effort: the job result names them either way."""
    from umrs.knowledge.chunking import FIXED_V0
    from umrs.knowledge.embedding_metadata import record_embed_failures

    failures = [
        (str(item.get("artifact_id") or ""), str(item.get("error") or ""))
        for item in result.failed_items
        if item.get("permanent")
    ]
    if not failures:
        return
    scheme = str(getattr(chunk_embedder, "scheme", "") or FIXED_V0)
    try:
        await record_embed_failures(
            pool, failures, model=configured_text_embedder(), scheme=scheme
        )
    except Exception as exc:  # noqa: BLE001 — the record is best-effort beside the result
        logger.warning("embed failure record not written: %s", exc)


def _chunk_embedder_for_site() -> tuple[Any | None, str]:
    """(chunk-embedder, degraded reason). The ``embedding-job`` sandbox when
    the site opted in (D-12 move leg; the server never loads the model then),
    else the in-process embedder. A misconfigured sandbox raises by name, as
    does an unknown ``UMRS_KNOWLEDGE_CHUNK_SCHEME`` (default fixed-v0)."""
    from umrs.knowledge.chunking import configured_scheme
    from umrs.knowledge.embed_sandbox import (
        InProcessChunkEmbedder,
        SandboxChunkEmbedder,
        sandbox_config_from_env,
    )

    model_name = configured_text_embedder()
    max_tokens = int(os.environ.get(_NODE_EMBED_CHUNK_TOKENS_ENV, "256"))
    lane = {
        "prefix_model_name": model_name,
        "max_tokens": max_tokens,
        "scheme": configured_scheme(),
    }
    no_embedder = (
        f"no text embedding model: {model_name} is not a staged model directory "
        f"(set {_NODE_EMBED_MODEL_ENV}, or run the umrs-server image, which bundles "
        "e5-base-v2)"
    )
    config = sandbox_config_from_env(model_name)
    if config is not None:
        return SandboxChunkEmbedder(config, **lane), ""
    embedder = _get_node_embedder()
    if embedder is None:
        return None, no_embedder
    return InProcessChunkEmbedder(embedder, **lane), ""


def _prepared_batch(
    batch: list[dict[str, Any]], s3: tuple[Any, str], result: KnowledgeEmbedResult
) -> list[tuple[dict[str, Any], str]]:
    """(source, text) pairs of one batch; unreadable sources are recorded."""
    pairs = [(src, _artifact_text(src, *s3, result)) for src in batch]
    return [(src, text) for src, text in pairs if text is not None]


def _label_row(row: Any) -> tuple[str, str]:
    """``(metadata title, source name)`` of one artifact row."""
    title = row[1] or row[2] or ""
    name = row[3] or Path(str(row[4] or "")).name
    return str(title), str(name)


async def _artifact_labels(
    store: Any, artifact_ids: list[str]
) -> dict[str, tuple[str, str]]:
    """``{artifact_id: (metadata title, source name)}`` from the artifact
    rows; empty without a pool or when the read fails (a header degrades,
    the chunk body does not)."""
    pool = getattr(store, "_pool", None)
    if pool is None or not artifact_ids:
        return {}
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(_ARTIFACT_LABELS_SQL, artifact_ids)
    except Exception as exc:  # noqa: BLE001 — headers are best-effort
        logger.warning("chunk header titles unavailable: %s", exc)
        return {}
    return {str(row[0]): _label_row(row) for row in rows}


def _header_labels(
    src: dict[str, Any], labels: dict[str, tuple[str, str]]
) -> tuple[str, str]:
    """``(metadata title, source name)`` of one source (descriptor metadata
    fills in for a row the store could not read)."""
    meta = src.get("metadata") if isinstance(src.get("metadata"), dict) else {}
    title, name = labels.get(str(src.get("artifact_id") or ""), ("", ""))
    return title or str(meta.get("title") or ""), name or str(
        meta.get("source_name") or ""
    )


def _header_title(
    src: dict[str, Any], text: str, labels: dict[str, tuple[str, str]]
) -> str:
    """The sent-v1 header title of one source."""
    from umrs.knowledge.chunking import pick_title

    title, name = _header_labels(src, labels)
    return pick_title(title, text, name)


def _has_headings(src: dict[str, Any], labels: dict[str, tuple[str, str]]) -> bool:
    """Whether the source's '#' lines are markdown headings (its file type):
    a code, config or plain-text file's '# comment' never names a section
    (review chunk-data-8, 2026-10-10)."""
    from umrs.knowledge.chunking import has_heading_syntax

    return has_heading_syntax(_header_labels(src, labels)[1])


async def _chunk_and_embed_batch(
    store: Any, chunk_embedder: Any, prepared: list[tuple[dict[str, Any], str]]
) -> list[dict[str, Any]]:
    """One chunk + embed call, in a worker thread (the model run blocks). A
    sent-v1 lane also gets each text's header title and whether its '#'
    lines are headings (ADR-093 D-11)."""
    from umrs.knowledge.chunking import FIXED_V0

    texts = [text for _, text in prepared]
    if getattr(chunk_embedder, "scheme", FIXED_V0) == FIXED_V0:
        return await asyncio.to_thread(chunk_embedder.chunk_and_embed, texts)
    ids = [str(src.get("artifact_id") or "") for src, _ in prepared]
    labels = await _artifact_labels(store, ids)
    titles = [_header_title(src, text, labels) for src, text in prepared]
    headings = [_has_headings(src, labels) for src, _ in prepared]
    return await asyncio.to_thread(
        chunk_embedder.chunk_and_embed, texts, titles, headings
    )


async def _embed_sources(
    store: Any,
    sources: list[dict[str, Any]],
    project_id: str,
    graph_id: str,
    chunk_embedder: Any,
    s3: tuple[Any, str],
    result: KnowledgeEmbedResult,
    job: Any = None,
) -> None:
    """Embed every source in batches; a failed chunk+embed call fails its
    batch's artifacts by name, a failed write fails its artifact alone.

    The object-store reads and the model run in a worker thread: both are
    blocking, and this runs on the API process's event loop. Inline, one
    batch held every request for its whole duration (gateway 504s during a
    1000-document ingest, ADR-093 eval, 2026-10-10).
    """
    for i in range(0, len(sources), _EMBED_BATCH_ARTIFACTS):
        batch = sources[i : i + _EMBED_BATCH_ARTIFACTS]
        prepared = await asyncio.to_thread(_prepared_batch, batch, s3, result)
        if not prepared:
            continue
        try:
            embedded = await _chunk_and_embed_batch(store, chunk_embedder, prepared)
        except Exception as exc:  # noqa: BLE001 — per-batch isolation, named per artifact
            logger.error("embed batch failed (%d artifacts): %s", len(prepared), exc)
            result.failed_items.extend(
                {"artifact_id": src.get("artifact_id", ""), "error": str(exc)}
                for src, _ in prepared
            )
            continue
        for (src, _), res in zip(prepared, embedded):
            await _write_isolated(store, src, project_id, graph_id, res, result, job)


async def _write_isolated(
    store: Any,
    src: dict[str, Any],
    project_id: str,
    graph_id: str,
    embedded: dict[str, Any],
    result: KnowledgeEmbedResult,
    job: Any = None,
) -> None:
    """One artifact's chunk write; a failure fails that artifact alone, by
    name (until 2026-10-10 one bad row failed the 16-artifact batch, and
    the artifacts after it were never written or stamped)."""
    artifact_id = str(src.get("artifact_id") or "")
    try:
        await _write_embedded_chunks(
            store, artifact_id, project_id, graph_id, embedded, result, job
        )
    except Exception as exc:  # noqa: BLE001 — per-artifact isolation, named
        logger.error("embed write failed for %s: %s", artifact_id, exc)
        result.failed_items.append(
            {
                "artifact_id": artifact_id,
                "error": str(exc),
                "permanent": bool(getattr(exc, "permanent", False)),
            }
        )


class KnowledgeEmbedBackend(OrchestratorBackend):
    """Chunk artifact text → canonical chunk nodes + node vectors (B3)."""

    @property
    def backend_name(self) -> str:
        return "knowledge_embed"

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        project_id = job_project(job)
        await _require_run_graph(job)
        _sse_token = None
        try:  # SSE project attribution for every attempt event
            from umrs.knowledge import events_sse

            _sse_token = events_sse.set_project_ctx(project_id)
        except Exception:  # noqa: BLE001, S110 — SSE context is best-effort
            pass
        try:
            return await self._submit_embed(job, attempt, project_id)
        finally:
            if _sse_token is not None:
                from umrs.knowledge import events_sse

                events_sse.reset_project_ctx(_sse_token)

    async def _submit_embed(
        self,
        job: Job,
        attempt: JobAttempt,
        project_id: str,
    ) -> str:
        sources: list[dict[str, Any]] = job.spec.get("sources", [])
        graph_id = str(job.spec.get("graph_id") or "")

        result = KnowledgeEmbedResult()
        chunk_embedder, no_embedder = _chunk_embedder_for_site()
        if chunk_embedder is None:
            logger.info("knowledge_embed degraded (no-op): %s", no_embedder)
            result.degraded = True
            result.degraded_reason = no_embedder
            _write_result(attempt, result)
            return (
                f"knowledge_embed|mode=degraded|reason=no_embedder|project={project_id}"
            )

        s3_client, s3_bucket = _build_s3_client({**job.spec, "project_id": project_id})

        from umrs.knowledge.store import KnowledgeStore

        async with _open_pool() as pool:
            if pool is None:
                # Configured but unreachable is transient: the checker fails it
                # so the job retries. No database configured is a no-op.
                reason = "no_pool" if _resolve_knowledge_dsn() else "no_dsn"
                logger.warning("knowledge_embed degraded: Postgres pool unavailable (%s)", reason)
                result.degraded = True
                result.degraded_reason = "Postgres pool unavailable"
                _write_result(attempt, result)
                return (
                    f"knowledge_embed|mode=degraded|reason={reason}|project={project_id}"
                )
            store = KnowledgeStore(pool)
            texts = await media_chain.embed_media(
                store, sources, (project_id, graph_id), (s3_client, s3_bucket), result, job
            )
            await _embed_sources(
                store,
                texts,
                project_id,
                graph_id,
                chunk_embedder,
                (s3_client, s3_bucket),
                result,
                job,
            )
            await _record_permanent_failures(pool, result, chunk_embedder)

        _write_result(attempt, result)
        return (
            f"knowledge_embed|project={project_id}|lane={chunk_embedder.lane}|"
            f"embedded={result.nodes_embedded}|skipped={result.skipped}|"
            f"failed={len(result.failed_items)}|kept={result.established_kept}"
        )


def _enqueue_embed_job(
    project_id: str,
    user_id: str,
    job: Any,
    sources: list[dict[str, Any]],
) -> str | None:
    """Enqueue the KNOWLEDGE_EMBED job chained to a completed understand.

    Mirrors _enqueue_understand_job: the descriptors travelled with the
    parent spec, so the embed stage re-processes exactly the artifacts the
    understand stage touched — never a whole-project re-list.
    """
    from .models import JobType

    if not sources:
        return None

    from .service import JobSubmission, get_job_service

    embed_job_id = get_job_service().submit_job(
        JobSubmission(
            project_id=project_id,
            user_id=user_id,
            job_type=JobType.KNOWLEDGE_EMBED,
            spec={
                "sources": sources,
                "project_id": project_id,
                "parent_job_id": job.job_id,
                **_graph_fields(job),
                **_run_origin_actor(job),
                **_run_scope_path(job),
            },
            priority=job.priority,
            max_attempts=3,
        ),
    )
    logger.info(
        "Enqueued KNOWLEDGE_EMBED: job=%s artifacts=%d",
        embed_job_id,
        len(sources),
    )
    return embed_job_id


# ── KnowledgeVerifyBackend ────────────────────────────────────────────────────


async def _run_verifier(
    verifier: Any, store: Any, project_id: str, job: Job, attempt: JobAttempt
) -> list[Any]:
    """Run one verifier (2026-09-23 repair: the helper had been lost in a
    merge and the call site would NameError at runtime — the unit suite
    only exercises the no-pool path, so it never fired).

    Best-effort per verifier: one failing verifier logs and returns [];
    the verify run continues.
    """
    try:
        if not verifier.can_run(project_id):
            return []
        return list(await verifier.run(store, project_id))
    except Exception as exc:  # noqa: BLE001 — one verifier must not kill the verify run
        logger.warning(
            "Verifier %s failed for job %s attempt %s: %s",
            getattr(verifier, "name", "?"),
            job.job_id,
            attempt.attempt_id,
            exc,
        )
        return []


class KnowledgeVerifyBackend(OrchestratorBackend):
    """Run all verifiers → produce confidence report."""

    @property
    def backend_name(self) -> str:
        return "knowledge_verify"

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        from umrs.knowledge.store import KnowledgeStore
        from umrs.knowledge.verification_store import (
            VerificationReport,
            VerificationStore,
        )
        from umrs.knowledge.verifiers import get_all_verifiers

        # The job's own project, every time: these backends are process
        # singletons, and caching the first job's project ran every later
        # job under it (cycle-3 N7, 2026-10-22); never spec.project_id
        # (``job_project``).
        project_id = job_project(job)

        KnowledgeEvent(
            event_type="verify",
            job_id=job.job_id,
            attempt_id=attempt.attempt_id,
            details=f"project={project_id} verifiers={len(get_all_verifiers())}",
        ).emit()

        pool = await _created_pool()
        if pool is None:
            return (
                f"knowledge_verify|project={project_id}|degraded=no_pool|confidence=0.0"
            )

        try:
            store = KnowledgeStore(pool)
            vstore = VerificationStore(pool)
            verifiers = get_all_verifiers()
            findings: list[dict[str, Any]] = []

            for verifier in verifiers:
                findings.extend(
                    await _run_verifier(verifier, store, project_id, job, attempt)
                )

            # Compute confidence score
            confidence = self._compute_confidence(findings)

            # Write report to verification store
            report = VerificationReport(
                project_id=project_id,
                report_version=1,
                confidence=confidence,
                severity_counts=self._severity_counts(findings),
            )

            try:
                await vstore.create_report(report)
                KnowledgeEvent(
                    event_type="verify",
                    job_id=job.job_id,
                    attempt_id=attempt.attempt_id,
                    details=f"confidence={confidence:.2f} report_v{report.report_version}",
                ).emit()
            except Exception as report_exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
                logger.warning("Failed to write verification report: %s", report_exc)

            _write_result(
                attempt,
                KnowledgeIngestResult(
                    artifact_ids=[],
                    failed_items=[],
                    degraded=False,
                ),
            )

            return (
                f"knowledge_verify|project={project_id}|"
                f"confidence={confidence:.2f}|findings={len(findings)}"
            )

        finally:
            await _close_pool(pool)

    def _compute_confidence(self, findings: list[dict[str, Any]]) -> float:
        """Compute confidence score 0.0-1.0 from findings.

        Severity weights: blocking=0.0, high=0.5, medium=0.8, low=0.95, info=1.0.
        Confidence = weighted average.
        """
        weights = {
            "blocking": 0.0,
            "high": 0.5,
            "medium": 0.8,
            "low": 0.95,
            "info": 1.0,
        }
        if not findings:
            return 1.0

        total_weight = 0.0
        count = 0
        for f in findings:
            severity = f.get("severity", "medium")
            w = weights.get(severity, 0.8)
            total_weight += w
            count += 1

        if count == 0:
            return 1.0
        return total_weight / count

    def _severity_counts(self, findings: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {
            "blocking": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "info": 0,
        }
        for f in findings:
            severity = f.get("severity", "medium")
            if severity in counts:
                counts[severity] += 1
            else:
                counts["medium"] += 1
        return counts

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        if not attempt.backend_ref:
            return AttemptCheckResult.failed("No backend reference")
        if attempt.backend_ref.startswith("knowledge_verify|"):
            return AttemptCheckResult.succeeded(metrics={"verified_after_submit": True})
        return AttemptCheckResult.failed("Unexpected backend reference")


# ── DomainBenchmarkBackend (D-44 graduation, 2026-09-23) ─────────────────────


class DomainBenchmarkBackend(OrchestratorBackend):
    """Score the project's graph against a domain benchmark suite.

    Format decision (2026-09-23): spec = {project_id, benchmark: [
        {"question": str, "expected_node_ids": [str, ...]}]}. Scoring is
    node-existence — mechanically real, no LLM: an expected id present in
    the graph (any tier) scores; the established/proposed split reports
    the two-tier state honestly. score = matched / total expected.
    """

    @property
    def backend_name(self) -> str:
        return "domain_benchmark"

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        project_id = job_project(job)
        items = self._validated_items(job.spec.get("benchmark"))
        if items is None:
            ref = f"domain_benchmark|project={project_id}|error=bad_benchmark_spec"
            KnowledgeEvent(
                event_type="benchmark",
                job_id=job.job_id,
                attempt_id=attempt.attempt_id,
                details="bad benchmark spec (items must carry expected_node_ids)",
            ).emit()
            return ref

        KnowledgeEvent(
            event_type="benchmark",
            job_id=job.job_id,
            attempt_id=attempt.attempt_id,
            details=f"project={project_id} items={len(items)}",
        ).emit()

        pool = await _created_pool()
        if pool is None:
            return f"domain_benchmark|project={project_id}|degraded=no_pool"

        from umrs.knowledge.store import KnowledgeStore

        try:
            return await self._score(KnowledgeStore(pool), project_id, items, job, attempt)
        finally:
            await _close_pool(pool)

    async def _score(
        self,
        store: Any,
        project_id: str,
        items: list[dict[str, list[str]]],
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        """Node-existence scoring + metrics/event/ref (the D-44 executor core)."""
        expected = sorted({nid for item in items for nid in item["expected_node_ids"]})
        status_map = await store.benchmark_node_status(project_id, expected)
        matched = [nid for nid, st in status_map.items() if st is not None]
        established = [nid for nid, st in status_map.items() if st == "established"]
        total = len(expected)
        score = len(matched) / total if total else 0.0

        attempt.metrics["benchmark"] = json.dumps(
            {
                "score": score,
                "matched": len(matched),
                "total": total,
                "established": len(established),
                "proposed": len(matched) - len(established),
                "items": len(items),
            }
        )
        ref = (
            f"domain_benchmark|project={project_id}"
            f"|score={score:.3f}|matched={len(matched)}|total={total}"
        )
        KnowledgeEvent(
            event_type="benchmark",
            job_id=job.job_id,
            attempt_id=attempt.attempt_id,
            details=f"score={score:.3f} matched={len(matched)}/{total}",
        ).emit()
        return ref

    @staticmethod
    def _validated_items(benchmark: Any) -> list[dict[str, list[str]]] | None:
        """Items with at least one expected_node_ids string each; else None."""
        if not isinstance(benchmark, list) or not benchmark:
            return None
        items: list[dict[str, list[str]]] = []
        for item in benchmark:
            if not isinstance(item, dict):
                return None
            ids = DomainBenchmarkBackend._validated_ids(item.get("expected_node_ids"))
            if ids is None:
                return None
            items.append(
                {
                    "question": str(item.get("question", "")),
                    "expected_node_ids": ids,
                }
            )
        return items

    @staticmethod
    def _validated_ids(raw: Any) -> list[str] | None:
        """Non-empty list of non-empty id strings; None when the shape is bad."""
        if not isinstance(raw, list) or not raw:
            return None
        if not all(isinstance(nid, str) and nid.strip() for nid in raw):
            return None
        return [nid.strip() for nid in raw]


class DomainBenchmarkStatusChecker(BackendStatusChecker):
    """Status checker for synchronous domain-benchmark jobs."""

    @property
    def job_type(self) -> JobType:
        return JobType.DOMAIN_BENCHMARK

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        if not attempt.backend_ref:
            return AttemptCheckResult.failed("No backend reference")
        if attempt.backend_ref.startswith("domain_benchmark|error="):
            return AttemptCheckResult.failed("Bad benchmark spec")
        if attempt.backend_ref.startswith("domain_benchmark|"):
            return AttemptCheckResult.succeeded(
                metrics={"benchmarked_after_submit": True}
            )
        return AttemptCheckResult.failed("Unexpected backend reference")


class KnowledgeVerifyStatusChecker(BackendStatusChecker):
    """Status checker for synchronous knowledge-verify jobs."""

    @property
    def job_type(self) -> JobType:
        return JobType.KNOWLEDGE_VERIFY

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        if not attempt.backend_ref:
            return AttemptCheckResult.failed("No backend reference")
        if attempt.backend_ref.startswith("knowledge_verify|"):
            return AttemptCheckResult.succeeded(metrics={"verified_after_submit": True})
        return AttemptCheckResult.failed("Unexpected backend reference")


# ── KnowledgeExportBackend ────────────────────────────────────────────────────


def _export_store(project_id: str = "", pool: Any = None) -> tuple[Any, str]:
    """Resolve an export's bound store, or the server default when unbound."""
    if project_id:
        from umrs.shared.storage.project_storage import project_s3_config

        config = project_s3_config(project_id, pool=pool)
        if config is not None:
            return config.get_client(), config.bucket
    return _build_s3_client({})


def _lazy_artifact_reader(project_id: str = "", pool: Any = None) -> Any:
    """``source_ref -> bytes | None`` over the ingest bucket; the S3 client is
    built on first use (an empty project never probes S3). Unreadable = None:
    the export keeps that row's physical identity (ADR-032 #1)."""
    state: dict[str, Any] = {}

    def read(source_ref: str) -> bytes | None:
        if "client" not in state:
            state["client"], state["bucket"] = _export_store(project_id, pool)
        return _fetch_artifact_bytes(state["client"], state["bucket"], source_ref)

    return read


def _lazy_chunked_reader(project_id: str = "", pool: Any = None) -> Any:
    """``source_ref -> bytes | None``: only the bytes the embed job chunked
    (:func:`read_chunked_bytes`), which every chunk-text slice lies in — the
    export's fallback for a chunk whose stored text does not match read the
    artifact whole (fixverify memfix-r3 round 2; retrieval reads the same)."""
    state: dict[str, Any] = {}

    def read(source_ref: str) -> bytes | None:
        if "client" not in state:
            state["client"], state["bucket"] = _export_store(project_id, pool)
        got = read_chunked_bytes(state["client"], state["bucket"], source_ref)
        return None if got is None else got.content

    return read


def _chunk_text_kwargs(
    spec: dict[str, Any] | None, submitter: str = ""
) -> dict[str, Any]:
    """ADR-093 D-12: the export spec's chunk-text opt-in as engine kwargs.

    The engine's MD-5 gate decides on the job's verified submitter, never on
    the spec: ``chunk_text_acknowledgement`` is written by whoever submits
    the job (POST /jobs takes any spec), so a member could name the owner
    in it (review chunk-data-2, 2026-10-10)."""
    spec = spec or {}
    return {
        "chunk_text": bool(spec.get("chunk_text", False)),
        "chunk_text_submitter": str(submitter or ""),
    }


def _export_folder(project_id: str) -> Path:
    """A working directory of one export's own, inside the folder of the
    project: an erasure deletes that folder (``redaction.StoredBundles``)."""
    root = os.getenv("UMRS_KB_EXPORT_DIR", str(Path(os.getcwd()) / ".kb_exports"))
    return Path(root) / project_id / uuid.uuid4().hex


#: The newest export of a project that was not published, beside the running ones.
_UNPUBLISHED = "unpublished"
#: Seconds without a write after which an export's directory is abandoned.
_EXPORT_ABANDONED_S = 24 * 3600


def _last_write(folder: Path) -> float:
    """When something in the directory was written last; now, if it is going."""
    try:
        return max(p.stat().st_mtime for p in (folder, *folder.rglob("*")))
    except OSError:
        return time.time()


def _sweep_abandoned(project: Path) -> None:
    """Remove what an export whose process died left in the project's folder."""
    for folder in project.glob("[0-9a-f]" * 32):
        if time.time() - _last_write(folder) > _EXPORT_ABANDONED_S:
            shutil.rmtree(folder, ignore_errors=True)


async def _exported(engine: Any, project_id: str, folder: Path) -> Any:
    """Run the export; a failed one leaves no half-written directory."""
    _sweep_abandoned(folder.parent)
    try:
        return await engine.export_project(project_id)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _drop_working_copy(result: KnowledgeExportResult) -> None:
    """The published archive is the export. The newest one that is not
    published stays for an operator, in place of the one before it."""
    if not result.bundle_path:
        return
    bundle = Path(result.bundle_path)
    if result.archive_key:
        shutil.rmtree(bundle.parent, ignore_errors=True)
        result.bundle_path = ""
        return
    kept = bundle.parent.with_name(_UNPUBLISHED)
    shutil.rmtree(kept, ignore_errors=True)
    with suppress(OSError):  # another export was faster: this one is swept later
        bundle.parent.rename(kept)
        result.bundle_path = str(kept / bundle.name)
    logger.warning(
        "knowledge export of %s is not published (%s); the bundle is in %s",
        result.project_id,
        result.degraded_reason,
        result.bundle_path,
    )


class _ExportIntegrityMixin:
    """Shared export+integrity flow for the export backend's submit path."""

    async def _export_with_integrity(
        self,
        pool: Any,
        project_id: str,
        degraded_reason: str,
        store_cls: Any,
        engine_cls: Any,
        verify_fn: Any,
        allow_unsigned: bool = False,
        raw: dict[str, Any] | None = None,
        chunk_text_spec: dict[str, Any] | None = None,
        submitter: str = "",
    ) -> KnowledgeExportResult:
        """Run the export (or degraded fallback) and post-verify the bundle."""
        if pool is None:
            return KnowledgeExportResult(
                project_id=project_id,
                degraded=True,
                degraded_reason=degraded_reason,
            )
        secret_key = os.getenv("UMRS_SECRET_KEY", "")
        folder = _export_folder(project_id)
        engine = engine_cls(
            store=store_cls(pool),
            output_dir=folder,
            secret_key=secret_key,
            allow_unsigned=allow_unsigned,
            artifact_reader=_lazy_artifact_reader(project_id, pool),
            chunk_reader=_lazy_chunked_reader(project_id, pool),
            include_raw=bool((raw or {}).get("include")),
            raw_acknowledgement=(raw or {}).get("acknowledgement"),
            **_chunk_text_kwargs(chunk_text_spec, submitter),
        )
        result = await _exported(engine, project_id, folder)
        if secret_key and not result.degraded and result.bundle_path:
            ok = verify_fn(Path(result.bundle_path), secret_key)
            if not ok:
                logger.error("Bundle integrity check failed for %s", result.bundle_path)
                result.degraded = True
                result.degraded_reason = "bundle integrity check failed"
        return result

    @staticmethod
    def _publish_archive(result: KnowledgeExportResult, job_id: str) -> None:
        """D-40 transport: pack the bundle and upload it under the project's
        key prefix so the owner can download it (gateway files route).

        Failure never fails the export — the result turns degraded with the
        reason named (the bundle directory stays for an operator).
        """
        if result.degraded or not result.bundle_path:
            return
        import tempfile

        from umrs.knowledge.bundle_archive import export_archive_key, pack_bundle
        from umrs.shared.storage.project_storage import project_s3_config
        from umrs.shared.storage.s3_config import get_s3_config

        key = export_archive_key(result.project_id, job_id)
        try:
            config = project_s3_config(result.project_id) or get_s3_config()
            with tempfile.TemporaryDirectory() as tmp:
                archive = pack_bundle(
                    Path(result.bundle_path), Path(tmp) / "bundle.kb.tar.gz"
                )
                config.get_client().upload_file(str(archive), config.bucket, key)
        except Exception as exc:  # noqa: BLE001 — honest degraded marker, never a silent success
            logger.warning(
                "knowledge export archive publish failed for %s: %s", key, exc
            )
            result.degraded = True
            result.degraded_reason = f"archive publish failed: {exc}"
            return
        result.archive_key = key


class KnowledgeExportBackend(OrchestratorBackend, _ExportIntegrityMixin):
    """Export project knowledge to a .kb bundle directory."""

    @property
    def backend_name(self) -> str:
        return "knowledge_export"

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        from umrs.knowledge.bundle_export import (
            KnowledgeExportEngine,
            verify_bundle_integrity,
        )
        from umrs.knowledge.store import KnowledgeStore

        # The job's own project, every time: these backends are process
        # singletons, and caching the first job's project ran every later
        # job under it (cycle-3 N7, 2026-10-22); never spec.project_id
        # (``job_project``).
        project_id = job_project(job)
        allow_unsigned = bool(job.spec.get("allow_unsigned", False))

        KnowledgeEvent(
            event_type="create",
            job_id=job.job_id,
            attempt_id=attempt.attempt_id,
            details=f"project={project_id} export",
        ).emit()

        pool = await _created_pool()
        degraded_reason = ""

        if pool is None:
            degraded_reason = "Postgres pool unavailable"
            logger.warning("KnowledgeExport degraded: %s", degraded_reason)

        try:
            result = await self._export_with_integrity(
                pool,
                project_id,
                degraded_reason,
                KnowledgeStore,
                KnowledgeExportEngine,
                verify_bundle_integrity,
                allow_unsigned=allow_unsigned,
                raw={
                    "include": bool(job.spec.get("include_raw", False)),
                    "acknowledgement": job.spec.get("raw_acknowledgement"),
                },
                chunk_text_spec=job.spec,
                submitter=job.user_id,
            )
            self._publish_archive(result, job.job_id)
            _drop_working_copy(result)
            _write_result(attempt, result)

            degraded_suffix = (
                f"|degraded={result.degraded_reason}" if result.degraded else ""
            )
            return (
                f"knowledge_export|project={project_id}|"
                f"artifacts={result.artifact_count}|"
                f"embeds={result.embedding_count}|"
                f"left_out={sum(result.work_level_proposals_left_out.values())}|"
                f"hash={result.manifest_hash}"
                f"{f'|archive={result.archive_key}' if result.archive_key else ''}"
                f"{degraded_suffix}"
            )

        finally:
            await _close_pool(pool)


class KnowledgeExportStatusChecker(BackendStatusChecker):
    """Status checker for synchronous knowledge-export jobs."""

    @property
    def job_type(self) -> JobType:
        return JobType.KNOWLEDGE_EXPORT

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        if not attempt.backend_ref:
            return AttemptCheckResult.failed("No backend reference")
        if attempt.backend_ref.startswith("knowledge_export|"):
            return AttemptCheckResult.succeeded(metrics={"verified_after_submit": True})
        return AttemptCheckResult.failed("Unexpected backend reference")


# ── Auto-Ingestion Enqueuers (TASK-035) ───────────────────────────────────────


async def _resolve_succeeded_attempts(pool: Any, job: Any) -> list[Any]:
    """Resolve attempt IDs to inspect: commit pointer or latest success."""
    commit_id = getattr(job, "commit_attempt_id", None)
    if commit_id:
        return [commit_id]
    try:
        rows = await pool.fetch(
            "SELECT attempt_id FROM job_attempts WHERE job_id = $1 "
            "AND status = 'succeeded' ORDER BY attempt_no DESC LIMIT 1",
            job.job_id,
        )
        return [r["attempt_id"] for r in rows] if rows else []
    except Exception:  # noqa: BLE001 — best-effort adapter path, reported not raised
        return []


def _parse_metrics_jsonb(value: Any) -> dict[str, Any]:
    """Normalize a JSONB ``metrics`` value to a dict.

    Ad-hoc asyncpg pools (no registered type codecs) return JSON/JSONB
    columns as ``str``; app-layer pools return ``dict``.  Malformed values
    return ``{}`` — callers treat them as empty, never as crash-worthy.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Malformed metrics JSON from job_attempts: %.80s", value)
            return {}
    return dict(value) if isinstance(value, dict) else {}


async def _artifacts_from_attempt_metrics(
    pool: Any, attempts: list[Any]
) -> list[dict[str, Any]]:
    """Extract artifact dicts recorded in attempt metrics."""
    results: list[dict[str, Any]] = []
    for att_id in attempts:
        try:
            row = await pool.fetchval(
                "SELECT metrics FROM job_attempts WHERE attempt_id = $1",
                att_id,
            )
            metrics = _parse_metrics_jsonb(row)
            results.extend(_ingestible(metrics.get("artifacts", [])))
        except Exception:  # noqa: BLE001, S110 — best-effort, must not raise
            pass
    return results


def _ingestible(entries: Any) -> list[dict[str, Any]]:
    """Attempt-metrics artifacts the auto-ingest may take: those with an id
    and not marked ``"ingest": false`` (ADR-105 D-10, A105-S7: outside the
    steps' declared ingest selection, ``shared.step_ingest``)."""
    if not isinstance(entries, list):
        return []
    return [
        art
        for art in entries
        if isinstance(art, dict)
        and art.get("artifact_id")
        and art.get("ingest") is not False
    ]


def _collect_artifact_ids(job: Any) -> list[dict[str, Any]]:
    """Collect artifact IDs from a successful job's attempt metrics.

    Returns a list of dicts with artifact_id, content_hash, kind, source_ref.
    Only the job's own outputs: the project's stored ``knowledge_artifacts``
    rows are already acquired, and re-submitting them as ingest sources (kind
    document/schema, rag:// or content-key refs) failed every one at the source
    resolver on each workflow success (ops-watch #612-#620, 2026-10-27).
    """
    artifacts: list[dict[str, Any]] = []
    if not _resolve_knowledge_dsn():
        return artifacts

    async def _collect() -> list[dict[str, Any]]:
        async with _open_pool() as pool:
            if pool is None:
                return []
            attempts = await _resolve_succeeded_attempts(pool, job)
            return await _artifacts_from_attempt_metrics(pool, attempts)

    try:
        collected = _run_coroutine_sync(_collect(), "collect-artifacts")
        if collected:
            artifacts = collected
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning(
            "Artifact collection failed for job %s: %s",
            getattr(job, "job_id", "?"),
            exc,
        )

    return artifacts


def _dedup_artifacts(
    artifact_refs: list[dict[str, Any]],
    project_id: str,
) -> tuple[list[dict[str, Any]], str]:
    """Filter artifact refs through content-hash dedup (artifact_storage).

    Returns (deduped_refs, bucket_name). Falls back to all refs when
    the unbound project's default S3 is unavailable (degraded mode). A
    project-binding failure must not turn into a default-store read.
    """
    from umrs.shared.storage.project_storage import project_s3_config

    deduped: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    bound = project_s3_config(project_id)
    if bound is not None:
        bucket = bound.bucket
        s3_client = bound.get_client()
    else:
        bucket = _resolve_bucket()
        s3_client = None

    try:
        from umrs.knowledge.artifact_storage import ArtifactStorage

        if bound is None:
            endpoint = os.getenv("S3_ENDPOINT_URL", "http://localhost:9000")
            key = os.getenv("S3_ACCESS_KEY", "")
            secret = os.getenv("S3_SECRET_KEY", "")

            s3_client = boto3.client(
                "s3",
                endpoint_url=endpoint,
                aws_access_key_id=key,
                aws_secret_access_key=secret,
                use_ssl=False,
            )
        storage = ArtifactStorage(s3_client, bucket)

        for art_ref in artifact_refs:
            content_hash = art_ref.get("content_hash", "") or art_ref.get("sha256", "")

            if not content_hash or content_hash in seen_hashes:
                continue

            # Check if content already exists (dedup)
            if storage.artifact_exists(project_id, content_hash):
                seen_hashes.add(content_hash)
                logger.debug(
                    "Artifact %s already exists (dedup), skip",
                    content_hash[:16],
                )
                continue

            seen_hashes.add(content_hash)
            deduped.append(art_ref)
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        # Storage unavailable — proceed anyway (degraded)
        logger.warning(
            "Dedup check skipped (S3 unavailable): %s — enqueuing all",
            exc,
        )
        deduped = artifact_refs

    return deduped, bucket


async def _record_workflow_contribution(
    pool: Any,
    artifact_id: str,
    project_id: str,
    job: Any,
    title: str,
    *,
    minted: bool = False,
) -> None:
    """K1.2: a workflow output is the run owner's contribution to the
    project default graph (origin ``workflow``)."""
    from umrs.knowledge.contributions import Contribution, record_with_pool
    from umrs.knowledge.graph_registry import default_graph_id

    await record_with_pool(
        pool,
        Contribution(
            artifact_id=artifact_id,
            graph_id=default_graph_id(project_id),
            project_id=project_id,
            user_id=str(getattr(job, "user_id", "") or ""),
            origin_actor="workflow",
            title=title,
            minted=minted,
        ),
    )


def _store_artifact_provenance(
    deduped: list[dict[str, Any]],
    project_id: str,
    job: Any,
    attempt: Any,
    workflow: str,
    step: str,
) -> None:
    """Store artifact metadata with provenance (best-effort)."""
    if not _resolve_knowledge_dsn():
        return
    try:
        from umrs.knowledge.contributions import artifact_stored
        from umrs.knowledge.store import KnowledgeStore

        scope_kw = _job_scope_kwargs(job)

        async def _store_provenance():
            async with _open_pool() as pool:
                if pool is None:
                    return
                store = KnowledgeStore(pool)
                for art in deduped:
                    try:
                        aid = art.get("artifact_id", f"art-{uuid.uuid4().hex[:8]}")
                        ch = art.get("content_hash", "") or art.get("sha256", "")
                        kind = art.get("kind", "document")
                        held_before = await artifact_stored(pool, aid)
                        held_by = await store.insert_artifact(
                            artifact_id=aid,
                            content_hash=ch,
                            kind=kind,
                            project_id=project_id,
                            metadata={
                                "produced_by_job_id": job.job_id,
                                "produced_by_attempt_id": attempt.attempt_id
                                if hasattr(attempt, "attempt_id")
                                else "",
                                "workflow": workflow,
                                "step": step,
                            },
                            # ADR-108 D-4: written before the ingest job,
                            # whose insert dedups onto this row.
                            **scope_kw,
                        )
                        await _record_workflow_contribution(
                            pool,
                            held_by or aid,
                            project_id,
                            job,
                            f"{workflow}/{step}",
                            minted=not held_before and held_by in ("", aid),
                        )
                    except Exception as exc:  # noqa: BLE001 — best-effort, named
                        # A provenance row is not written: say which (wave F).
                        logger.warning(
                            "artifact provenance row not written: %s: %s",
                            art.get("artifact_id", ""),
                            exc,
                        )

        try:
            _fire_coroutine(_store_provenance(), "artifact_provenance")
        except Exception:  # noqa: BLE001, S110 — best-effort, must not raise
            pass
    except Exception:  # noqa: BLE001, S110 — best-effort, must not raise
        pass


_AUTO_MODE_ENV = "UMRS_KNOWLEDGE_EXTRACT_AUTO_MODE"


def auto_extract_mode() -> str:
    """The extract mode of the automatic ingest of workflow and pipeline
    outputs (ADR-116 D-2): ``UMRS_KNOWLEDGE_EXTRACT_AUTO_MODE``, default
    ``lite`` (one window, the pre-ADR-116 cost)."""
    from umrs.knowledge.llm_extract import normalize_mode

    return normalize_mode(os.environ.get(_AUTO_MODE_ENV), "lite")


def _job_extract_mode(job: Any, explicit: str | None = None) -> str:
    """``explicit``, else the job spec's ``extract_mode``, else ``full`` (a
    user upload reads the whole document)."""
    from umrs.knowledge.llm_extract import normalize_mode

    spec = getattr(job, "spec", None) or {}
    return normalize_mode(explicit or spec.get("extract_mode"), "full")


def _run_scope_path(job: Any) -> dict[str, str]:
    """ADR-108 D-6: a scoped run's ``scope_path`` rides into the ingest of
    its outputs, so ``attach_scope_path`` stamps each artifact with it."""
    spec = getattr(job, "spec", None)
    path = spec.get("scope_path") if isinstance(spec, dict) else None
    return {"scope_path": str(path)} if path else {}


def _run_origin_actor(job: Any) -> dict[str, str]:
    """ADR-118 D-7: a chained job inherits its parent's ``origin_actor``: the
    ingest of a run's outputs, and the embed of an understood document."""
    spec = getattr(job, "spec", None)
    actor = spec.get("origin_actor") if isinstance(spec, dict) else None
    return {"origin_actor": str(actor)} if actor else {}


def _named_graph_fields(job: Any, attempt: Any, workflow: str, step: str) -> dict[str, Any]:
    """What the ingest job of a run that names its graph carries: the graph,
    its check, and what :func:`_producer` reads back. Else nothing."""
    graph = job.spec.get("graph_id")
    if not graph:
        return {}
    job_type = getattr(job, "job_type", "unknown")
    return {
        "graph_id": graph,
        _RUN_GRAPH_KEY: True,
        _PRODUCED_BY_KEY: {
            "job_type": getattr(job_type, "value", job_type),
            "attempt_id": getattr(attempt, "attempt_id", ""),
            "workflow": workflow,
            "step": step,
        },
    }


def _enqueue_ingest_job(
    deduped: list[dict[str, Any]],
    bucket: str,
    project_id: str,
    user_id: str,
    job: Any,
    attempt: Any,
    workflow: str,
    step: str,
    extract_mode: str | None = None,
) -> str | None:
    """Enqueue the KNOWLEDGE_INGEST job. Returns job ID or None.

    Its spec carries ``extract_mode`` (default: the auto mode), which the
    understand job it chains inherits (ADR-116 D-2). For a run that names its
    graph the job itself records the artifact rows, after its check."""
    from .models import JobType
    from .service import JobSubmission, get_job_service

    ingest_sources = [
        {
            "kind": art.get("kind", "document"),
            "uri": art.get("source_ref", ""),
            "artifact_id": art.get("artifact_id", ""),
            "content_hash": content_hash,
        }
        for art in deduped
        if (content_hash := (art.get("content_hash") or art.get("sha256", "")))
    ]

    if not ingest_sources:
        return None

    named = _named_graph_fields(job, attempt, workflow, step)
    if not named:
        _store_artifact_provenance(deduped, project_id, job, attempt, workflow, step)

    job_id = get_job_service().submit_job(
        JobSubmission(
            project_id=project_id,
            user_id=user_id,
            job_type=JobType.KNOWLEDGE_INGEST,
            spec={
                "sources": ingest_sources,
                "bucket": bucket,
                "project_id": project_id,
                # ADR-105 D-10 (A105-S7): the run whose outputs these are, so
                # its receipt finds this ingest (understand jobs carry it too).
                "parent_job_id": job.job_id,
                "extract_mode": extract_mode or auto_extract_mode(),
                **named,
                **_run_origin_actor(job),
                **_run_scope_path(job),
            },
            priority=job.priority,
            max_attempts=3,
        ),
    )
    logger.info(
        "Enqueued KNOWLEDGE_INGEST: job=%s artifacts=%d",
        job_id,
        len(ingest_sources),
    )
    return job_id


def _list_project_artifact_sources(project_id: str) -> list[dict[str, Any]]:
    """List all artifact sources for a project (best-effort)."""
    if not _resolve_knowledge_dsn():
        return []
    try:
        from umrs.knowledge.store import KnowledgeStore

        async def _list_new() -> list[dict[str, Any]]:
            async with _open_pool() as pool:
                if pool is None:
                    return []
                store = KnowledgeStore(pool)
                arts, _ = await store.list_artifacts(project_id)
                return [
                    {
                        "artifact_id": a.artifact_id,
                        "content_hash": a.content_hash,
                        "kind": a.kind,
                        "source_ref": a.source_ref,
                    }
                    for a in arts
                ]

        try:
            return _run_coroutine_sync(_list_new(), "list-artifact-sources") or []
        except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
            logger.warning(
                "Artifact source listing failed for project %s: %s",
                project_id,
                exc,
            )
            return []
    except Exception:  # noqa: BLE001 — best-effort adapter path, reported not raised
        return []


def _enqueue_understand_job(
    project_id: str,
    user_id: str,
    job: Any,
    sources: list[dict[str, Any]] | None = None,
    extract_mode: str | None = None,
) -> str | None:
    """Enqueue the KNOWLEDGE_UNDERSTAND job. Returns job ID or None.

    ``extract_mode`` (ADR-116 D-2): given, else the parent job's, else
    ``full``.

    ``sources`` carries the already-collected deduplicated descriptors (the
    preferential source: concurrent provenance persistence must not race a
    just-written table). Falls back to the project listing for callers that
    did not collect descriptors first.
    """
    from umrs.knowledge.session_turns import tier_fields

    from .models import JobType

    if sources is None:
        sources = _list_project_artifact_sources(project_id)
    if not sources:
        logger.info("No artifacts for KNOWLEDGE_UNDERSTAND: job=%s", job.job_id)
        return None

    from .service import JobSubmission, get_job_service

    us_job_id = get_job_service().submit_job(
        JobSubmission(
            project_id=project_id,
            user_id=user_id,
            job_type=JobType.KNOWLEDGE_UNDERSTAND,
            spec={
                "sources": sources,
                "project_id": project_id,
                "parent_job_id": job.job_id,
                **_graph_fields(job),
                # D-35 producer leg: agent-originated extractions land proposed.
                "origin_actor": job.spec.get("origin_actor", ""),
                # K1.6: a kept (proposed) or vouched (established) /save.
                **tier_fields(job.spec),
                # ADR-108 D-4 (S-W3a): a scoped ingest's graph rows land
                # proposed and tagged with its scope.
                **_run_scope_path(job),
                # ADR-116 D-2: full | lite | off.
                "extract_mode": _job_extract_mode(job, extract_mode),
            },
            priority=job.priority,
            max_attempts=3,
        ),
    )
    logger.info(
        "Enqueued KNOWLEDGE_UNDERSTAND: job=%s artifacts=%d",
        us_job_id,
        len(sources),
    )
    return us_job_id


def _create_produced_by_edges(
    deduped: list[dict[str, Any]],
    project_id: str,
    user_id: str,
    job: Any,
    attempt: Any,
    workflow: str,
    step: str,
) -> None:
    """Create PRODUCED_BY edges in the knowledge graph (best-effort).

    The rows inherit who caused the run (KN-1): an agent's or a scoped run's
    land proposed, as its extracted rows do (``_write_run_rows``)."""
    from umrs.knowledge.store import KnowledgeStore

    if not (deduped and _resolve_knowledge_dsn()):
        return
    try:
        # Named-graph ingestion (0069): provenance goes to the target graph.
        where = _ProvenanceWhere(
            project_id=project_id,
            user_id=user_id,
            job=job,
            attempt=attempt,
            workflow=workflow,
            step=step,
            graph_id=str(job.spec.get("graph_id") or ""),
        )

        async def _create_edges():
            async with _open_pool() as pool:
                if pool is None:
                    logger.warning(
                        "produced_by edges skipped: knowledge pool unavailable "
                        "job=%s artifacts=%d",
                        job.job_id,
                        len(deduped),
                    )
                    return
                rows = _provenance_rows(deduped, where)
                await _write_run_rows(KnowledgeStore(pool), *rows, job)

        try:
            _fire_coroutine(_create_edges(), "produced_by_edges")
        except Exception:
            logger.warning(
                "produced_by edge scheduling failed job=%s workflow=%s step=%s",
                job.job_id,
                workflow,
                step,
                exc_info=True,
            )
    except Exception:
        logger.warning("_create_produced_by_edges aborted", exc_info=True)


@dataclass(frozen=True)
class _ProvenanceWhere:
    """The run a set of provenance rows describes."""

    project_id: str
    user_id: str
    job: Any
    attempt: Any
    workflow: str
    step: str
    graph_id: str = ""

    @property
    def prod_entity_id(self) -> str:
        """The run's node in this graph: its failed attempts have a node in
        the default graph, and no edge may cross graphs."""
        return self._scope + f"prod-job-{self.job.job_id}"

    @property
    def _scope(self) -> str:
        return _node_id_scope(self.project_id, self.graph_id)

    @property
    def record(self) -> dict[str, str]:
        """The run, as an artifact and its node name it."""
        return {
            "produced_by_job_id": self.job.job_id,
            "produced_by_attempt_id": self.attempt_id,
            "workflow": self.workflow,
            "step": self.step,
        }

    @property
    def attempt_id(self) -> str:
        return getattr(self.attempt, "attempt_id", "")

    def artifact_node_id(self, artifact_id: str) -> str:
        """The artifact's node in this graph: identical bytes have one
        artifact id, and a run may only write the node of its own graph."""
        return self._scope + artifact_id


def _producer(job: Any) -> _ProvenanceWhere | None:
    """The run whose outputs *job* ingests, when that run named its graph.
    Its actor and scope are in *job*'s spec (:func:`_enqueue_ingest_job`)."""
    made = job.spec.get(_PRODUCED_BY_KEY)
    if not made:
        return None
    project_id, user_id = job_project(job), str(job.user_id)
    run = SimpleNamespace(
        job_id=job.spec["parent_job_id"], job_type=made["job_type"], spec=job.spec
    )
    return _ProvenanceWhere(
        project_id=project_id,
        user_id=user_id,
        job=run,
        attempt=SimpleNamespace(attempt_id=made["attempt_id"]),
        workflow=made["workflow"],
        step=made["step"],
        graph_id=str(job.spec["graph_id"]),
    )


def _stamp_producer(descs: list[dict[str, Any]], job: Any) -> None:
    """Name the run on each artifact it produced (:func:`_producer`)."""
    run = _producer(job)
    if run is not None:
        for desc in descs:
            desc["metadata"] = {**(desc.get("metadata") or {}), **run.record}


async def _record_producer(job: Any, descs: list[dict[str, Any]]) -> None:
    """The run's node and produced_by edges in the graph it names, under the
    ids that hold the bytes. A failure fails the attempt: a retry of the
    ingest writes them, and nothing later would."""
    from umrs.knowledge.store import KnowledgeStore

    run = _producer(job)
    if run is None or not (descs and _resolve_knowledge_dsn()):
        return
    async with _open_pool() as pool:
        if pool is None:
            raise RuntimeError("knowledge pool unavailable")
        store = KnowledgeStore(pool)
        await _write_run_rows(store, *_provenance_rows(descs, run), run.job)
        for desc in descs:
            # The artifact's node may be another work level's proposal (S-W3b),
            # which hides this run's edge from its own scope.
            await _widen_stored(store, desc, run.project_id, run)


def _prod_job_node(where: _ProvenanceWhere) -> Any:
    """The run's provenance node. The semantic role stays in the label;
    node_type must be one of ALLOWED_NODE_TYPES ("entity" covers
    job/provenance roles) — anything else violates
    knowledge_nodes_node_type_check."""
    from umrs.knowledge.store import KnowledgeNode

    job = where.job
    job_type = getattr(job, "job_type", "unknown")
    return KnowledgeNode(
        node_id=where.prod_entity_id,
        project_id=where.project_id,
        label=f"job:{job.job_id}",
        node_type="entity",
        graph_id=where.graph_id,
        content={
            "job_id": job.job_id,
            "job_type": getattr(job_type, "value", job_type),
            "workflow": where.workflow,
            "step": where.step,
            "user_id": where.user_id,
        },
        content_hash=_sha256_hex(
            f"provenance-{job.job_id}-{where.workflow}-{where.step}".encode()
        ),
        # NULL, not "": source_ir FKs into knowledge_ir and an empty string
        # matches no ir_id (knowledge_nodes_source_ir_fkey).
        source_ir=None,
    )


def _artifact_node(art: dict[str, Any], where: _ProvenanceWhere) -> Any:
    """An artifact's entity node, so produced_by edge endpoints resolve.

    ``knowledge_edges.source_id``/``target_id`` are FKs into
    ``knowledge_nodes``; artifact ids alone (knowledge_artifacts rows) do NOT
    satisfy that invariant."""
    from umrs.knowledge.store import KnowledgeNode

    aid = art.get("artifact_id", "")
    node_id = where.artifact_node_id(aid)
    return KnowledgeNode(
        node_id=node_id,
        project_id=where.project_id,
        label=f"artifact:{aid}",
        node_type="entity",
        content={
            # A delete of the artifact finds the node by one or the other.
            **({"artifact_id": aid} if node_id != aid else {}),
            "content_hash": art.get("content_hash", ""),
            "kind": art.get("kind", ""),
            "source_ref": art.get("source_ref", ""),
            **where.record,
        },
        content_hash=_sha256_hex(f"artifact-node-{aid}".encode()),
        # NULL, not "" (knowledge_nodes_source_ir_fkey).
        source_ir=None,
        graph_id=where.graph_id,
    )


def _produced_edge(aid: str, where: _ProvenanceWhere) -> Any:
    """One artifact → job produced_by edge."""
    from umrs.knowledge.store import KnowledgeEdge

    return KnowledgeEdge(
        edge_id=f"edge-{aid}-produced_by-{where.job.job_id}",
        project_id=where.project_id,
        source_id=where.artifact_node_id(aid),
        target_id=where.prod_entity_id,
        relation_type="produced_by",
        graph_id=where.graph_id,
        content={
            "workflow": where.workflow,
            "step": where.step,
            "attempt_id": where.attempt_id,
        },
    )


def _artifact_ids(deduped: list[dict[str, Any]]) -> list[str]:
    """The run's artifact ids, in order, skipping descriptors without one."""
    return [aid for art in deduped if (aid := art.get("artifact_id", ""))]


# KN-1: the upsert keeps a stored row's tier, so a person's record over an
# agent's stayed proposed. The upsert replaced the content: a stamp here is
# an agent's later write.
_ESTABLISH_RECORDS_SQL = (
    "UPDATE knowledge_nodes SET status = 'established' WHERE project_id = $1 "
    "AND node_id = ANY($2::text[]) AND status = 'proposed' "
    "AND content->>'origin_actor' IS NULL"
)


async def _write_run_rows(store: Any, nodes: list, edges: list, job: Any) -> None:
    """Write a run's own records in the tier of who caused it (KN-1):
    proposed and stamped with the run for an agent's or a scoped run,
    established for a person's. A scoped run's rows go in and are tagged in
    one transaction (ADR-108 D-4): a failure fails them all. A root run's
    take one statement each; an edge that fails is logged by name and the
    rest still go in. A person's record also establishes the proposed row it
    replaced."""
    from umrs.knowledge.actors import AGENT_ACTOR

    by_agent = _caused_by_agent(job)
    if by_agent:
        stamp = {"origin_actor": AGENT_ACTOR, "job_id": job.job_id}
        nodes, edges = _as_proposed_tier(nodes, edges, stamp=stamp)
    scope = _job_scope(job, nodes[0].project_id)
    if scope is not None:
        kept = sum(await _write_scoped_rows(store, nodes, edges, scope))
    else:
        kept = await _write_root_rows(store, nodes, edges)
    if not by_agent:
        ids = [node.node_id for node in nodes]
        await store._pool.execute(_ESTABLISH_RECORDS_SQL, nodes[0].project_id, ids)
    if kept:
        logger.info("run %s left %d established graph rows as they were", job.job_id, kept)


async def _write_root_rows(store: Any, nodes: list, edges: list) -> int:
    """The nodes, then each edge; how many established rows were kept."""
    kept, _ = await _upsert_rows(store, nodes, [])
    for edge in edges:
        try:
            kept += await store.upsert_edge(edge) is False
        except Exception as exc:
            # Authorization constraint: never silently swallow a graph
            # write failure — context needed for audit.
            logger.warning(
                "%s edge write failed source_node=%s target_node=%s error=%r",
                edge.relation_type,
                edge.source_id,
                edge.target_id,
                exc,
                exc_info=True,
            )
    return kept


def _provenance_rows(
    deduped: list[dict[str, Any]], where: _ProvenanceWhere
) -> tuple[list, list]:
    """The job node and each artifact's node, then each produced_by edge."""
    nodes = [_prod_job_node(where)]
    nodes += [_artifact_node(art, where) for art in deduped if art.get("artifact_id")]
    return nodes, [_produced_edge(aid, where) for aid in _artifact_ids(deduped)]


def enqueue_knowledge_ingest(
    job: Any,
    attempt: Any,
    workflow: str = "default",
    step: str = "main",
    extract_mode: str | None = None,
) -> list[str]:
    """Enqueue KNOWLEDGE_INGEST and KNOWLEDGE_UNDERSTAND jobs.

    Idempotent by content hash — checks artifact_storage first.
    Returns list of enqueued job IDs. This is the automatic ingest of a
    run's outputs: its understand jobs run ``extract_mode`` when given,
    else the auto mode (default ``lite``, ADR-116 D-2).

    Sets artifact metadata:
      - produced_by_job_id
      - workflow
      - step
    """
    enqueued: list[str] = []

    project_id = getattr(job, "project_id", "")
    user_id = getattr(job, "user_id", "")
    if not project_id or not user_id:
        return enqueued

    # 1. Collect artifact references from the successful run
    artifact_refs = _collect_artifact_ids(job)
    if not artifact_refs:
        logger.info("No artifacts found for auto-ingest: job=%s", job.job_id)
        return enqueued

    from umrs.knowledge.llm_extract import normalize_mode

    mode = normalize_mode(extract_mode, auto_extract_mode())
    if job.spec.get("graph_id"):
        return _enqueue_named_graph_ingest(
            artifact_refs, project_id, user_id, job, attempt, workflow, step, mode
        )

    # 2. Filter through content-hash dedup (artifact_storage)
    deduped, bucket = _dedup_artifacts(artifact_refs, project_id)
    if not deduped:
        logger.info(
            "All artifacts deduplicated, nothing to ingest: job=%s",
            job.job_id,
        )
        return enqueued

    return _enqueue_ingest_chain(
        deduped, bucket, project_id, user_id, job, attempt, workflow, step, mode
    )


def _enqueue_named_graph_ingest(
    refs: list[dict[str, Any]],
    project_id: str,
    user_id: str,
    job: Any,
    attempt: Any,
    workflow: str,
    step: str,
    mode: str,
) -> list[str]:
    """The ingest of a run that names its graph.

    Bytes the project already holds are not left out: they may be in another
    graph only. No row is written here. The ingest job checks the graph and
    then records the run and queues the understand job, both under the stored
    artifact ids; a refusal is on record there (a failed job on the run's
    receipt), and a retry of it writes everything.
    """
    from umrs.shared.storage.project_storage import project_s3_config

    bound = project_s3_config(project_id)
    bucket = bound.bucket if bound is not None else _resolve_bucket()
    unique = {ref.get("content_hash") or ref.get("sha256") or "": ref for ref in refs}
    ingest_job_id = _enqueue_ingest_job(
        list(unique.values()),
        bucket,
        project_id,
        user_id,
        job,
        attempt,
        workflow,
        step,
        mode,
    )
    return [ingest_job_id] if ingest_job_id else []


def _enqueue_ingest_chain(
    deduped: list[dict[str, Any]],
    bucket: str,
    project_id: str,
    user_id: str,
    job: Any,
    attempt: Any,
    workflow: str,
    step: str,
    extract_mode: str | None = None,
) -> list[str]:
    """Enqueue the ingest→understand chain + provenance edges (fail-soft).
    Both jobs carry ``extract_mode`` (default: the auto mode)."""
    mode = extract_mode or auto_extract_mode()
    enqueued: list[str] = []

    # 3. Enqueue KNOWLEDGE_INGEST job (with provenance metadata)
    try:
        ingest_job_id = _enqueue_ingest_job(
            deduped, bucket, project_id, user_id, job, attempt, workflow, step, mode
        )
        if ingest_job_id:
            enqueued.append(ingest_job_id)
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning("Failed to enqueue KNOWLEDGE_INGEST: %s", exc)

    # 4. Enqueue KNOWLEDGE_UNDERSTAND job (always after ingest). The
    # deduplicated descriptors are authoritative here: provenance persistence
    # is concurrent and must not gate UNDERSTAND construction on a just-written
    # table being visible (fire-and-forget ordering is not a contract).
    try:
        us_job_id = _enqueue_understand_job(
            project_id, user_id, job, deduped, extract_mode=mode
        )
        if us_job_id:
            enqueued.append(us_job_id)
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning("KnowledgeUnderstand enqueue failed: %s", exc)

    # 5. Create PRODUCED_BY edge in knowledge graph (best-effort)
    try:
        _create_produced_by_edges(
            deduped, project_id, user_id, job, attempt, workflow, step
        )
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning("PRODUCED_BY edge creation failed: %s", exc)

    return enqueued


def _failure_rows(job: Any, attempt_no: int, exit_reason: str) -> tuple[list, list]:
    """A failed run's node, its failure node and the caused_by edge. The
    run's node comes first so the edge's FK resolves (same invariant as
    produced_by edges)."""
    from umrs.knowledge.store import KnowledgeEdge, KnowledgeNode

    job_id, project_id = job.job_id, job.project_id
    fail_entity_id = f"fail-{job_id}-{attempt_no}"
    run = KnowledgeNode(
        node_id=f"prod-job-{job_id}",
        project_id=project_id,
        label=f"job:{job_id}",
        node_type="entity",
        content={"job_id": job_id, "user_id": job.user_id},
        content_hash=_sha256_hex(f"provenance-{job_id}".encode()),
        source_ir=None,
    )
    failure = KnowledgeNode(
        node_id=fail_entity_id,
        project_id=project_id,
        label=f"job:{job_id} FAILED",
        node_type="entity",
        content={
            "job_id": job_id,
            "attempt_no": attempt_no,
            "exit_reason": exit_reason,
            "user_id": job.user_id,
        },
        content_hash=_sha256_hex(f"failure-{job_id}-{exit_reason}".encode()),
        source_ir=None,
    )
    edge = KnowledgeEdge(
        edge_id=f"edge-{job_id}-failure-{fail_entity_id}",
        project_id=project_id,
        source_id=run.node_id,
        target_id=fail_entity_id,
        relation_type="caused_by",
        content={"reason": exit_reason},
    )
    return [run, failure], [edge]


def enqueue_ingest_failure(job: Any, attempt_no: int, exit_reason: str) -> None:
    """Log that auto-ingest was skipped due to job failure.

    Creates a FAILURE node in the project's default graph for traceability,
    in the tier of who caused the run (KN-1). Not for the ingest chain of a
    run that names its graph: the default graph has other readers, and the
    job row keeps the reason.
    """
    try:
        named = (getattr(job, "spec", None) or {}).get(_RUN_GRAPH_KEY)
        if named or not _resolve_knowledge_dsn():
            return

        from umrs.knowledge.store import KnowledgeStore

        async def _log_failure() -> None:
            try:
                async with _open_pool() as pool:
                    if pool is None:
                        return
                    rows = _failure_rows(job, attempt_no, exit_reason)
                    await _write_run_rows(KnowledgeStore(pool), *rows, job)
            except Exception:
                logger.warning(
                    "ingest failure graph write aborted job=%s attempt_no=%s",
                    job.job_id,
                    attempt_no,
                    exc_info=True,
                )

        try:
            _fire_coroutine(_log_failure(), "ingest_failure_log")
        except Exception:
            logger.warning(
                "ingest failure log scheduling failed job=%s", job.job_id, exc_info=True
            )
    except Exception:
        logger.warning("enqueue_ingest_failure aborted", exc_info=True)


# ── A2L Bridge (ADR-017) ──────────────────────────────────────────────────


def _bridge_a2l_ref(artifact_id: str, content_hash: str, project_id: str) -> None:
    """Best-effort: store artifact → A2L identity mapping in DB.

    Never raises — A2L unavailability must NOT fail knowledge jobs.
    """
    try:
        from umrs.knowledge.a2l_bridge import A2lBridge
        from umrs.knowledge.store import get_store
        from umrs.settings import Settings

        settings = Settings()
        bridge = A2lBridge(gateway_url=settings.gateway_url)

        # Resolve first (A2L may already know this hash)
        ref = bridge.resolve_a2l_hash(content_hash)
        if ref and ref.a2l_id:
            bridge.sync_a2l_ref(
                type(ref)(
                    artifact_id=artifact_id, a2l_hash=content_hash, a2l_id=ref.a2l_id
                )
            )
            a2l_id = ref.a2l_id
        else:
            a2l_id = ""

        # Always persist UMRS→A2L mapping regardless of resolve result
        store = get_store()
        pool = store._pool
        if pool:

            async def _persist() -> None:
                await store.insert_a2l_ref(artifact_id, content_hash, a2l_id)

            asyncio.run(_persist())
    except Exception:  # noqa: BLE001, S110 — best-effort, must not raise
        # Best-effort: silently degrade — A2L absent or unavailable
        pass
