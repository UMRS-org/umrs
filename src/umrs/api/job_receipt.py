"""``GET /umrs/jobs/{job_id}/receipt``: one job's results, joined at read time.

ADR-105 D-10 (slice A105-S7, 2026-11-24). A finished run leaves up to four
provenance records: the commit attempt's metrics (the stored outputs and
whether each is ingested), ``artifacts`` registry rows (0068), ``a2l_artifacts``
rows (0077) and the knowledge ingest it chained (``knowledge_artifacts``
metadata, the ingest and understand jobs). Nothing joined them; an agent
asked three routes and still missed the knowledge leg.

The receipt is a read-time join in the ``asset_index/fanout.py`` style: no
new table, no cache, every call re-reads. It carries references (ids, URIs,
hashes), never content, so a tool can hand an agent a receipt instead of a
blob. Each section degrades on its own: a store that cannot be read becomes
a named warning and an empty section, never a failed receipt.

ADR-139 D-6 (2026-12-31) extends the same receipt, with no second store,
by who started the job (``attribution``) and how far a cancel got
(``cancellation``). Both are read from what the server stamped on the durable
job and its attempts, never from the headers of the receipt request. Each is
a section like the joined ones: one that cannot be read is empty and named in
a warning, never a failed receipt.

``attribution`` shows an approver and a plan id only for a job that a plan
commit provably started (:func:`_commit_proof`), which needs a plan id as the
job's key and one of two proofs.

* A ``workflow_run`` job. Its trust rests on the type being server-only on
  both create paths: ``api.jobs._enforce_client_job_types`` refuses it on
  ``POST /umrs/jobs`` (fan-out children included) and
  ``job_tracking_handler._check_submit_surface`` on the ZMQ client submit.
  The server builds its spec and chooses its key, so runs are not sealed and
  runs stored before this change keep their approver.
* A script job that carries the commit's seal (``job_plans.commit_seal``),
  an HMAC under the server's key over the job's project, user, plan id,
  stamped attribution and planned spec.

A job created directly satisfies neither, whatever its body claimed: the
create routes remove an approver and a seal from a client's spec and refuse a
key shaped like a plan id, and a row stored before they did has no valid
seal. What is not shown is named in a warning with its cause: a script job
without a seal (committed before 2026-12-31, or not by a commit), a seal that
does not verify (the row was changed, or the server's signing key changed: a
server without ``UMRS_SECRET_KEY`` signs with a per-process key), a copy or
part of an approved run under another key, and a job that an explicit retry
or reproduce started again (``fan_out.RESTARTED_AT_KEY``): the approval
covered its first start. An automatic retry under the job's restart policy
is that same approved start. What is not known is null, never guessed. The
session id is the one the calling session named for its own job
(client-asserted lineage).

``cancellation`` is the cancel record of ``jobs.cancel_record`` as the cancel
left it on the attempt it ended, state and witness as stored. Only text is
served: a field that holds anything else is null and named in a warning, and
the requester's reason is cut at 500 characters. A cancelled job with no
record on that attempt, or with one that names no known state, gets null and
a warning, not a made-up record. For a workflow run this is the run's own
record. ``requested_by`` is the user id of who asked, which the job's owner
already reads in the attempt metrics of ``GET /umrs/jobs/{id}``.

``step_cancellations`` (2026-12-31) is the scheduler side of a cancelled
workflow run: one entry per Slurm job of a step for which the step lane sent
a scancel, with that job's own cancel record. They are read from the run's
execution record (``steps[].extra.slurm_jobs[].cancel``), the only place
they are kept. That record lives in the execution registry: in Postgres
(``workflow_executions.record_json``) where the server has a database, and
then it outlasts a restart; in memory only otherwise, and then it is gone
after one. A record that cannot be found or read gives an empty list and a
warning under ``cancellation`` that says so, never a failed receipt. Only
checked text is served (:func:`_step_cancel_view`): no workdir, no login, no
node. At most :data:`STEP_CANCEL_LIMIT` entries are listed, and a warning
names how many were left out.

Access is the job's own (owner or admin, ``_enforce_job_access``): another
user's or another project's job answers 404 like an unknown id, and every
joined row is further bound to the job's project. The route is the same in
every deploy profile (hosted, stand-alone, own HPC): it reads only the
server's own database through the job store's pool.
"""

from __future__ import annotations

import hmac
import logging
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from umrs_protocol import result_manifest as rm

from ..jobs.cancel_record import (
    CANCEL_KEY,
    CAUSE_KEY,
    CAUSE_LANE,
    CAUSE_RUN_CANCELLED,
    at_cancel,
)
from ..jobs.cancel_record import STATES as CANCEL_STATES
from ..jobs.job_events import valid_session_id
from ..jobs.models import Job, JobAttempt
from ..jobs.store import JobNotFoundError, JobStore
from ..knowledge.actors import AGENT_ACTOR, HUMAN_ACTOR, normalize_actor
from ..pipeline_sdk.staged_s3 import split_s3_ref
from ..shared.storage.project_storage import (
    ProjectStorageUnavailable,
    resolve_bucket_store,
)
from ..shared.storage.s3_config import get_s3_config
from ..workflow_plans import PLAN_ID_PREFIX
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

#: Rows per joined section; a receipt is a handle, not a dump.
SECTION_LIMIT = 200


class ReceiptAttempt(BaseModel):
    """The attempt whose results the job committed."""

    attempt_id: str
    attempt_no: int
    status: str
    backend: str
    ended_at: str | None = None
    exit_reason: str | None = None


class ReceiptOutput(BaseModel):
    """One stored output of the commit attempt."""

    name: str = ""
    source_ref: str = ""
    content_hash: str = ""
    size_bytes: int | None = None
    ingest: bool = Field(
        True, description="False: outside the steps' declared ingest selection"
    )


class ReceiptArtifact(BaseModel):
    """One artifact-registry row the job registered."""

    registry_id: str
    name: str
    uri: str
    size_bytes: int | None = None
    checksum: str | None = None


class ReceiptA2LArtifact(BaseModel):
    """One a2l artifact recorded for the job."""

    id: str
    type: str
    uri: str
    status: str


class ReceiptKnowledgeJob(BaseModel):
    """A knowledge ingest or understand job the run chained."""

    job_id: str
    job_type: str
    status: str


class ReceiptWarning(BaseModel):
    """A section that could not be read, and why."""

    section: str
    reason: str


class BuildReceipt(BaseModel):
    """A native build's receipt (ADR-141 slice 4). Three classes of statement
    under three keys: ``signed`` is what the person signed, ``recorded_by_umrs``
    is what this server did or received (its ``gate_reported`` is what the
    person's gate answered), and ``reported_by_job`` is the job's own report,
    which UMRS did not observe. A job that left no report has none."""

    v: int = 1
    outcome: str = Field(..., description="built, failed or no_report")
    note: str = ""
    artefact_note: str
    signed: dict[str, Any]
    recorded_by_umrs: dict[str, Any]
    reported_by_job: dict[str, Any] | None = None


class ReceiptAttribution(BaseModel):
    """Who started the job, as the server recorded it (ADR-139 D-6)."""

    actor: Literal["user", "agent"] | None = Field(
        None,
        description=(
            "agent: the server recorded an agent marker. user: a plan commit "
            "or a job type the server stamps, with no agent marker. null: "
            "nothing was recorded"
        ),
    )
    session_id: str | None = Field(
        None, description="The session that named this job as its own"
    )
    approved_by: str | None = Field(
        None,
        description=(
            "The person whose approval a plan commit verified; null without "
            "one, and for a job no plan commit provably started"
        ),
    )
    plan_id: str | None = Field(
        None, description="The plan whose commit started the job; null otherwise"
    )


class ReceiptCancellation(BaseModel):
    """The job's cancel record, as stored (ADR-139 D-5)."""

    state: str | None = Field(
        None, description="cancel_requested, cancel_acknowledged or cancelled"
    )
    requested_at: str | None = None
    requested_by: str | None = None
    actor: str | None = None
    reason: str | None = Field(
        None, description="The requester's reason, at most 500 characters"
    )
    scheduler_job_id: str | None = None
    acknowledged_at: str | None = None
    confirmed_at: str | None = None
    witness: str | None = Field(
        None, description="What confirmed the end; null while nothing has"
    )


class ReceiptStepCancellation(BaseModel):
    """The cancel record of one Slurm job of a run's step (ADR-139 D-5)."""

    step: str = Field(..., description="The step's name, at most 200 characters")
    scheduler_job_id: str | None = None
    state: str = Field(
        ..., description="cancel_requested, cancel_acknowledged or cancelled"
    )
    witness: str | None = Field(
        None,
        description=(
            "The scheduler state that confirmed the end; null while nothing has"
        ),
    )
    requested_at: str | None = None
    acknowledged_at: str | None = None
    confirmed_at: str | None = None
    cause: Literal["run_cancelled", "lane"] | None = Field(
        None,
        description=(
            "run_cancelled: the scancel was sent for the run's cancel. lane: "
            "the step lane sent it on its own (a step deadline, a newer "
            "attempt). null: not recorded"
        ),
    )


class JobReceiptResponse(BaseModel):
    """A job's results as references (ADR-105 D-10)."""

    job_id: str
    job_type: str
    status: str
    project_id: str
    execution_id: str | None = None
    workflow_name: str | None = None
    workflow_version: str | None = None
    commit_attempt: ReceiptAttempt | None = None
    result_manifest: rm.ResultManifest | None = None
    outputs: list[ReceiptOutput] = Field(default_factory=list)
    artifacts: list[ReceiptArtifact] = Field(default_factory=list)
    a2l_artifacts: list[ReceiptA2LArtifact] = Field(default_factory=list)
    knowledge_jobs: list[ReceiptKnowledgeJob] = Field(default_factory=list)
    knowledge_artifact_ids: list[str] = Field(default_factory=list)
    attribution: ReceiptAttribution = Field(default_factory=ReceiptAttribution)
    cancellation: ReceiptCancellation | None = Field(
        None, description="null when the job is not cancelled or kept no record"
    )
    step_cancellations: list[ReceiptStepCancellation] = Field(
        default_factory=list,
        description=(
            "Only for a cancelled workflow run: the cancel record of each "
            "Slurm job of a step the step lane sent a scancel for, at most 50; "
            "a warning under cancellation says when they cannot be read"
        ),
    )
    warnings: list[ReceiptWarning] = Field(default_factory=list)
    build: BuildReceipt | None = Field(
        None, description="Only for a native_build job that has ended"
    )


# ── sections ────────────────────────────────────────────────────────────────

_ARTIFACTS_SQL = (
    "SELECT id::text, name, uri, size_bytes, checksum FROM artifacts "
    "WHERE job_id = %s AND COALESCE(project_id, '') = %s "
    "ORDER BY created_at, id LIMIT %s"
)
_A2L_SQL = (
    "SELECT id, type, uri, status::text FROM a2l_artifacts "
    "WHERE job_id = %s AND COALESCE(project_id, '') = %s AND deleted_at IS NULL "
    "ORDER BY created_at, id LIMIT %s"
)
_KNOWLEDGE_JOBS_SQL = (
    "SELECT job_id, job_type, status FROM jobs "
    "WHERE spec->>'parent_job_id' = %s AND project_id = %s "
    "AND job_type IN ('knowledge_ingest', 'knowledge_understand') "
    "ORDER BY created_at, job_id LIMIT %s"
)
_KNOWLEDGE_ARTIFACTS_SQL = (
    "SELECT artifact_id FROM knowledge_artifacts "
    "WHERE metadata->>'produced_by_job_id' = %s AND project_id = %s "
    "ORDER BY artifact_id LIMIT %s"
)


def _rows(conn: Any, sql: str, job: Job) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute(sql, (job.job_id, job.project_id or "", SECTION_LIMIT))
        return list(cur.fetchall())


def _artifacts(conn: Any, job: Job) -> list[ReceiptArtifact]:
    return [
        ReceiptArtifact(
            registry_id=r[0], name=r[1], uri=r[2], size_bytes=r[3], checksum=r[4]
        )
        for r in _rows(conn, _ARTIFACTS_SQL, job)
    ]


def _a2l(conn: Any, job: Job) -> list[ReceiptA2LArtifact]:
    return [
        ReceiptA2LArtifact(id=r[0], type=r[1], uri=r[2], status=r[3])
        for r in _rows(conn, _A2L_SQL, job)
    ]


def _knowledge_jobs(conn: Any, job: Job) -> list[ReceiptKnowledgeJob]:
    return [
        ReceiptKnowledgeJob(job_id=r[0], job_type=r[1], status=r[2])
        for r in _rows(conn, _KNOWLEDGE_JOBS_SQL, job)
    ]


def _knowledge_artifacts(conn: Any, job: Job) -> list[str]:
    return [str(r[0]) for r in _rows(conn, _KNOWLEDGE_ARTIFACTS_SQL, job)]


#: (response field, reader). Each runs on its own; a failure is a warning.
SECTIONS: tuple[tuple[str, Callable[[Any, Job], list]], ...] = (
    ("artifacts", _artifacts),
    ("a2l_artifacts", _a2l),
    ("knowledge_jobs", _knowledge_jobs),
    ("knowledge_artifact_ids", _knowledge_artifacts),
)


def _read_section(conn: Any, reader: Callable, job: Job) -> list:
    try:
        return reader(conn, job)
    finally:
        # Reads only: end the implicit transaction (a failed SELECT aborts
        # it, and the next section must not inherit that).
        conn.rollback()


def _joined(store: JobStore, job: Job) -> dict[str, Any]:
    """The database sections of the receipt plus their warnings."""
    out: dict[str, Any] = {"warnings": []}
    pool = getattr(store, "db_pool", None)
    if pool is None:
        out["warnings"].append(ReceiptWarning(section="*", reason="no database pool"))
        return out
    conn = pool.getconn()
    try:
        for name, reader in SECTIONS:
            try:
                out[name] = _read_section(conn, reader, job)
            except Exception as exc:  # noqa: BLE001 — one section, named
                logger.warning("job receipt section %s unreadable: %s", name, exc)
                out["warnings"].append(
                    ReceiptWarning(section=name, reason=type(exc).__name__)
                )
    finally:
        pool.putconn(conn)
    return out


# ── the commit attempt ──────────────────────────────────────────────────────


def _status(value: Any) -> str:
    return str(getattr(value, "value", value) or "")


def _commit_attempt(store: JobStore, job: Job) -> JobAttempt | None:
    if not job.commit_attempt_id:
        return None
    for attempt in store.get_attempts_for_job(job.job_id):
        if attempt.attempt_id == job.commit_attempt_id:
            return attempt
    return None


def _attempt_view(attempt: JobAttempt) -> ReceiptAttempt:
    return ReceiptAttempt(
        attempt_id=attempt.attempt_id,
        attempt_no=attempt.attempt_no,
        status=_status(attempt.status),
        backend=attempt.backend,
        ended_at=attempt.ended_at.isoformat() if attempt.ended_at else None,
        exit_reason=attempt.exit_reason,
    )


def _output(entry: dict[str, Any]) -> ReceiptOutput:
    size = entry.get("size_bytes")
    return ReceiptOutput(
        name=str(entry.get("name") or ""),
        source_ref=str(entry.get("source_ref") or entry.get("uri") or ""),
        content_hash=str(entry.get("content_hash") or entry.get("sha256") or ""),
        size_bytes=size if isinstance(size, int) else None,
        ingest=entry.get("ingest") is not False,
    )


def _outputs(attempt: JobAttempt | None) -> list[ReceiptOutput]:
    entries = (attempt.metrics or {}).get("artifacts") if attempt else None
    if not isinstance(entries, list):
        return []
    return [_output(e) for e in entries[:SECTION_LIMIT] if isinstance(e, dict)]


def _spec_text(job: Job, key: str) -> str | None:
    value = job.spec.get(key) if isinstance(job.spec, dict) else None
    return value if isinstance(value, str) and value else None


def _native_result_checksum(metrics: dict[str, Any]) -> rm.Checksum:
    """Carry a recorded SHA-256 without claiming fresh verification."""
    value = metrics.get("content_hash")
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        return rm.Checksum(value="", state="unknown")
    return rm.Checksum(value=value, state="pending")


def _native_result_bucket(job: Job) -> str:
    """Resolve the result bucket with the same project binding as the writer."""
    default = get_s3_config()
    try:
        store = resolve_bucket_store(default.bucket, job.project_id or None, default=default)
    except ProjectStorageUnavailable as exc:
        raise_typed(PlatformError.projects("unavailable", str(exc)), cause=exc)
    return store.bucket if store is not None else default.bucket


def _batch_result_manifest(
    job: Job, attempt: JobAttempt | None
) -> rm.ResultManifest | None:
    """The native result of a completed batch-inference commit attempt."""
    identity = (_status(job.job_type), _status(job.status))
    if identity != ("batch_infer", "completed"):
        return None
    if attempt is None:
        return None
    metrics = attempt.metrics or {}
    key = metrics.get("s3_key")
    size = metrics.get("size_bytes")
    if not isinstance(key, str) or not key:
        return None
    output = rm.OutputEntry(
        bucket=_native_result_bucket(job),
        key=key,
        role=rm.ROLE_FINAL,
        partial=False,
        storage=rm.STORAGE_OBJECT_STORE,
        size_bytes=size if isinstance(size, int) else None,
        media_type="application/x-ndjson",
        checksum=_native_result_checksum(metrics),
    )
    return rm.ResultManifest(
        execution_id=job.job_id,
        status=_status(job.status),
        kind="batch_infer",
        partial=False,
        project_id=job.project_id,
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        attempt_no=attempt.attempt_no,
        started_at=attempt.started_at.isoformat() if attempt.started_at else None,
        finished_at=attempt.ended_at.isoformat() if attempt.ended_at else None,
        models=[rm.ModelIdentity(job.spec["model"])],
        outputs=[output],
        outputs_total=1,
    )


def _model_eval_result_manifest(
    job: Job, attempt: JobAttempt | None
) -> rm.ResultManifest | None:
    """The native result of a completed model-evaluation commit attempt."""
    identity = (_status(job.job_type), _status(job.status))
    if identity != ("model_eval", "completed") or attempt is None:
        return None
    metrics = attempt.metrics or {}
    key = metrics.get("s3_key")
    size = metrics.get("size_bytes")
    if not isinstance(key, str) or not key:
        return None
    output = rm.OutputEntry(
        bucket=_native_result_bucket(job),
        key=key,
        role=rm.ROLE_FINAL,
        partial=False,
        storage=rm.STORAGE_OBJECT_STORE,
        size_bytes=size if isinstance(size, int) else None,
        media_type="application/x-ndjson",
        checksum=_native_result_checksum(metrics),
    )
    return rm.ResultManifest(
        execution_id=job.job_id,
        status=_status(job.status),
        kind="model_eval",
        partial=False,
        project_id=job.project_id,
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        attempt_no=attempt.attempt_no,
        started_at=attempt.started_at.isoformat() if attempt.started_at else None,
        finished_at=attempt.ended_at.isoformat() if attempt.ended_at else None,
        models=[rm.ModelIdentity(job.spec["target_model"])],
        outputs=[output],
        outputs_total=1,
    )


def _pipeline_uri_ref(value: Any) -> tuple[str, str] | None:
    """Parse a plain S3 URI, rejecting URLs and signed references."""
    if not isinstance(value, str):
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if parsed.scheme != "s3":
        return None
    if any((parsed.query, parsed.fragment, parsed.username, parsed.password)):
        return None
    try:
        bucket, key = split_s3_ref(value, None)
    except (TypeError, ValueError):
        return None
    if bucket is None:
        return None
    return bucket, key


def _pipeline_explicit_ref(artifact: dict[str, Any]) -> tuple[str, str] | None:
    """Use an explicitly recorded bucket/key pair, if one is present."""
    bucket = artifact.get("bucket")
    key = artifact.get("s3_key")
    if key is None:
        key = artifact.get("key")
    if not isinstance(bucket, str) or not bucket:
        return None
    if not isinstance(key, str) or not key:
        return None
    return _pipeline_uri_ref(f"s3://{bucket}/{key}")


def _pipeline_object_ref(artifact: dict[str, Any]) -> tuple[str, str] | None:
    """Return an artifact's recorded S3 address, never a guessed one."""
    uris = (artifact.get("source_ref"), artifact.get("uri"))
    for value in uris:
        ref = _pipeline_uri_ref(value)
        if ref is not None:
            return ref
    if any(value not in (None, "") for value in uris):
        return None
    return _pipeline_explicit_ref(artifact)


def _pipeline_checksum(artifact: dict[str, Any]) -> rm.Checksum | None:
    """Describe a recorded digest without claiming a fresh verification."""
    value = (
        artifact.get("content_hash")
        or artifact.get("sha256")
        or artifact.get("checksum")
    )
    if not isinstance(value, str) or not value:
        return None
    algorithm = artifact.get("checksum_algorithm") or "sha256"
    if not isinstance(algorithm, str) or not algorithm:
        algorithm = "sha256"
    return rm.Checksum(value=value, state="pending", algorithm=algorithm)


def _pipeline_outputs(
    artifacts: list[Any],
) -> tuple[list[rm.OutputEntry], list[rm.ManifestWarning]]:
    """Map only native object references; retain other records as warnings."""
    outputs: list[rm.OutputEntry] = []
    warnings: list[rm.ManifestWarning] = []
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            warnings.append(
                rm.ManifestWarning("outputs", "a recorded artifact is not an object")
            )
            continue
        ref = _pipeline_object_ref(artifact)
        if ref is None:
            warnings.append(
                rm.ManifestWarning("outputs", "a recorded artifact is not an S3 object")
            )
            continue
        outputs.append(_pipeline_output(artifact, ref))
    return outputs, warnings


def _pipeline_output(artifact: dict[str, Any], ref: tuple[str, str]) -> rm.OutputEntry:
    """Build one output using only fields recorded with the artifact."""
    size = artifact.get("size_bytes")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        size = None
    step = artifact.get("step")
    role = artifact.get("role")
    if role not in (rm.ROLE_FINAL, rm.ROLE_STEP_OUTPUT):
        role = rm.ROLE_STEP_OUTPUT
    return rm.OutputEntry(
        bucket=ref[0],
        key=ref[1],
        step=step if isinstance(step, str) and step else None,
        role=role,
        partial=False,
        storage=rm.STORAGE_OBJECT_STORE,
        size_bytes=size,
        checksum=_pipeline_checksum(artifact),
    )


def _pipeline_commit(job: Job, attempt: JobAttempt | None) -> bool:
    return (
        _status(job.job_type) == "pipeline_run"
        and _status(job.status) == "completed"
        and attempt is not None
    )


def _pipeline_artifacts(attempt: JobAttempt) -> list[Any] | None:
    metrics = attempt.metrics
    if not isinstance(metrics, dict):
        return None
    artifacts = metrics.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return None
    return artifacts


def _pipeline_source(job: Job) -> rm.SourceIdentity:
    name = _spec_text(job, "pipeline_name") or _spec_text(job, "workflow_name")
    version = _spec_text(job, "pipeline_version") or _spec_text(job, "workflow_version")
    return rm.SourceIdentity(
        name=name,
        version=version,
        sha256=_spec_text(job, "source_sha256"),
    )


def _pipeline_result_manifest(
    job: Job, attempt: JobAttempt | None
) -> rm.ResultManifest | None:
    """The native results recorded by a completed pipeline commit attempt."""
    if not _pipeline_commit(job, attempt):
        return None
    artifacts = _pipeline_artifacts(attempt)
    if artifacts is None:
        return None
    outputs, warnings = _pipeline_outputs(artifacts)
    return rm.ResultManifest(
        execution_id=_spec_text(job, "execution_id") or job.job_id,
        status=_status(job.status),
        kind="pipeline_run",
        partial=False,
        project_id=job.project_id,
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        attempt_no=attempt.attempt_no,
        started_at=attempt.started_at.isoformat() if attempt.started_at else None,
        finished_at=attempt.ended_at.isoformat() if attempt.ended_at else None,
        source=_pipeline_source(job),
        outputs=outputs,
        outputs_total=len(outputs),
        warnings=warnings,
    )


def _result_manifest(job: Job, attempt: JobAttempt | None) -> rm.ResultManifest | None:
    if _status(job.job_type) == "pipeline_run":
        return _pipeline_result_manifest(job, attempt)
    if _status(job.job_type) == "model_eval":
        return _model_eval_result_manifest(job, attempt)
    return _batch_result_manifest(job, attempt)


def _stored_build(attempt: JobAttempt) -> Any:
    return (attempt.metrics or {}).get("build_receipt")


def _build_attempt(store: JobStore, job: Job) -> JobAttempt | None:
    """The attempt that recorded a native build's end. A build that failed
    has no commit attempt, and its receipt says why: the last attempt that
    holds one."""
    if _status(job.job_type) != "native_build":
        return None
    attempts = store.get_attempts_for_job(job.job_id)
    held = [a for a in attempts if isinstance(_stored_build(a), dict)]
    return max(held, key=lambda a: a.attempt_no) if held else None


def _build(attempt: JobAttempt | None) -> BuildReceipt | None:
    """The stored receipt, None when it does not have the receipt's shape."""
    if attempt is None:
        return None
    try:
        return BuildReceipt(**_stored_build(attempt))
    except (TypeError, ValueError):
        logger.warning(
            "job receipt: the build receipt of %s is malformed", attempt.job_id
        )
        return None


# ── attribution and cancellation (ADR-139 D-6) ──────────────────────────────

_NOT_A_COMMIT = (
    "an approval is recorded on this job, but no plan commit started it; "
    "it is not shown"
)
_NO_SEAL = (
    "this script job has a plan id as its key and no seal: committed before "
    "the server sealed commits (2026-12-31), or not by a commit; its plan and "
    "approval are not shown"
)
_BAD_SEAL = (
    "this script job is keyed by a plan id, but the seal does not verify: the "
    "stored attribution was changed, or the server's signing key changed "
    "since the commit; its plan and approval are not shown"
)
_COPY_OF_RUN = (
    "a copy or part of an approved run; the approval is on the run it came from"
)
_RESTARTED = (
    "this job was started again by a retry or a reproduce after its approval; "
    "the approval of its first start is not shown"
)
_NO_CANCEL_RECORD = "no cancel record is stored on the attempt this cancel ended"
_UNUSABLE_CANCEL_RECORD = (
    "the cancel record stored on the attempt this cancel ended names no known "
    "state; it is not shown"
)
#: Characters of a cancel reason the receipt serves.
REASON_LIMIT = 500


def _spec(job: Job) -> dict[str, Any]:
    """The job's spec; an empty one for a stored value that is no object."""
    return job.spec if isinstance(job.spec, dict) else {}


def _seal_refusal(job: Job) -> str | None:
    """Why the seal of a plan-keyed script *job* proves no commit; None when
    it is the one a commit computed for this row."""
    from ..server.job_tracking_handler import COMMIT_SEAL_KEY
    from .job_plans import commit_seal

    carried = _spec_text(job, COMMIT_SEAL_KEY)
    if carried is None:
        return _NO_SEAL
    expected = commit_seal(job.project_id, job.user_id, job.idempotency_key, _spec(job))
    same = hmac.compare_digest(carried.encode("utf-8"), expected.encode("utf-8"))
    return None if same else _BAD_SEAL


def _commit_proof(job: Job) -> tuple[bool, str | None]:
    """Whether a plan commit provably started *job*, and when not, the reason
    worth a warning (None: nothing is withheld). The key alone proves nothing
    (it only has to look like a plan id), so it counts only with evidence a
    direct create cannot produce: the job type ``workflow_run``, which only
    the server's trigger path creates and keys, or the commit's seal on a
    script job. A plan-keyed script job without that proof always gets a
    reason, with or without a stored approver: its unknown is not silent."""
    planned = (job.idempotency_key or "").startswith(PLAN_ID_PREFIX)
    kind = _status(job.job_type)
    if kind == "workflow_run" and planned:
        return True, None
    if kind == "hpc_script" and planned:
        why = _seal_refusal(job)
        return why is None, why
    if _spec_text(job, "approved_by") is None:
        return False, None
    return False, _COPY_OF_RUN if kind == "workflow_run" else _NOT_A_COMMIT


def _restarted(job: Job) -> bool:
    """An explicit retry or reproduce started *job* again after its commit."""
    from ..jobs.fan_out import RESTARTED_AT_KEY

    origin = _spec(job).get("origin")
    return isinstance(origin, dict) and RESTARTED_AT_KEY in origin


def _actor(job: Job, committed: bool) -> str | None:
    """``agent`` when the server's stamp says so (the one actor rule,
    ``normalize_actor``). ``user`` only where the server decides the actor
    and stamped none: a committed plan, or a job type the create routes
    stamp. For any other directly created job the server records no actor,
    and the receipt does not call an unrecorded sender a person."""
    from ..server.job_tracking_handler import KNOWLEDGE_WRITING_JOB_TYPES

    if normalize_actor(_spec(job).get("origin_actor")) == AGENT_ACTOR:
        return AGENT_ACTOR
    decided = committed or _status(job.job_type) in KNOWLEDGE_WRITING_JOB_TYPES
    return HUMAN_ACTOR if decided and job.user_id else None


def _session_id(job: Job) -> str | None:
    origin = _spec(job).get("origin")
    if not isinstance(origin, dict):
        return None
    return valid_session_id(origin.get("session_id"))


def _attribution(job: Job) -> tuple[ReceiptAttribution, list[ReceiptWarning]]:
    proven, why = _commit_proof(job)
    approved_by = _spec_text(job, "approved_by") if proven else None
    if approved_by and _restarted(job):
        approved_by, why = None, _RESTARTED
    shown = ReceiptAttribution(
        actor=_actor(job, proven),
        session_id=_session_id(job),
        approved_by=approved_by,
        plan_id=job.idempotency_key if proven else None,
    )
    return shown, _warnings("attribution", why)


def _warnings(section: str, reason: str | None) -> list[ReceiptWarning]:
    return [ReceiptWarning(section=section, reason=reason)] if reason else []


def _cancel_fields(record: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """The record's fields that are text, and a note that names the others.
    A stored value of another type is not turned into text: what it holds
    was never meant for a reader."""
    names = list(ReceiptCancellation.model_fields)
    odd = [n for n in names if not isinstance(record.get(n), (str, type(None)))]
    fields = {n: record.get(n) or None for n in names if n not in odd}
    if fields.get("reason"):
        fields["reason"] = fields["reason"][:REASON_LIMIT]
    note = f"not text, shown as null: {', '.join(odd)}" if odd else None
    return fields, note


def _cancel_record(store: JobStore, job: Job) -> Any:
    """What is stored as the record on the attempt this cancel ended."""
    ended = at_cancel(job, store.get_attempts_for_job(job.job_id)).ended
    metrics = getattr(ended, "metrics", None)
    return metrics.get(CANCEL_KEY) if isinstance(metrics, dict) else None


def _cancellation(
    store: JobStore, job: Job
) -> tuple[ReceiptCancellation | None, list[ReceiptWarning]]:
    """The record on the attempt this cancel ended (``at_cancel``), field by
    field as stored. Nothing is derived: a state is never read from a time,
    and a record without a known state is not shown at all."""
    if _status(job.status) != "cancelled":
        return None, []
    record = _cancel_record(store, job)
    if not isinstance(record, dict) or not record:
        return None, _warnings("cancellation", _NO_CANCEL_RECORD)
    if record.get("state") not in CANCEL_STATES:
        return None, _warnings("cancellation", _UNUSABLE_CANCEL_RECORD)
    fields, note = _cancel_fields(record)
    return ReceiptCancellation(**fields), _warnings("cancellation", note)


# ── the step jobs of a cancelled run ────────────────────────────────────────

#: Step job records one receipt lists.
STEP_CANCEL_LIMIT = 50
#: Characters of a step name the receipt serves.
STEP_NAME_LIMIT = 200
_NO_RUN_RECORD = (
    "the run's execution record was not found or could not be read, so the "
    "cancel records of its step jobs are not shown; a server without a "
    "database keeps that record in memory only and loses it at a restart"
)
_NO_EXECUTION_ID = (
    "this run names no execution, so the cancel records of its step jobs "
    "cannot be looked up"
)
_NOT_THIS_RUN = (
    "the execution record under this run's id belongs to another job; the "
    "cancel records of its step jobs are not shown"
)
#: A scheduler job id: a number, with the suffix of an array task or a part.
_SCHEDULER_ID = re.compile(r"[0-9]{1,20}(?:[_.+][0-9A-Za-z_.+\[\]-]{0,40})?")
#: A witness: the record's own words, or scheduler states (comma separated).
_WITNESS = re.compile(r"[A-Za-z_]{1,32}(?:,[A-Za-z_]{1,32}){0,15}")


def _matching(value: Any, pattern: re.Pattern[str]) -> str | None:
    """*value* when it is text of the expected form, else None: a stored
    value of another form may hold what no reader was meant to see."""
    if isinstance(value, str) and pattern.fullmatch(value):
        return value
    return None


def _a_time(value: Any) -> str | None:
    """*value* when it is a time as the record writes one, else None."""
    try:
        return datetime.fromisoformat(value).isoformat()
    except (TypeError, ValueError):
        return None


def _step_cancel_view(step: str, facts: dict[str, Any]) -> dict[str, Any] | None:
    """The served fields of one step job's cancel record; None for a job
    without a record or with one that names no known state. Each field is
    served only in the form the lane writes it; the job's other facts (its
    workdir, the login it ran under) are never read."""
    record = facts.get(CANCEL_KEY)
    if not isinstance(record, dict) or record.get("state") not in CANCEL_STATES:
        return None
    cause = facts.get(CAUSE_KEY)
    return {
        "step": step[:STEP_NAME_LIMIT],
        "scheduler_job_id": _matching(record.get("scheduler_job_id"), _SCHEDULER_ID),
        "state": record["state"],
        "witness": _matching(record.get("witness"), _WITNESS),
        "requested_at": _a_time(record.get("requested_at")),
        "acknowledged_at": _a_time(record.get("acknowledged_at")),
        "confirmed_at": _a_time(record.get("confirmed_at")),
        "cause": cause if cause in (CAUSE_RUN_CANCELLED, CAUSE_LANE) else None,
    }


def _step_job_facts(record: Any) -> list[tuple[str, dict[str, Any]]]:
    """(step name, job facts) of every recorded Slurm job of the run, in the
    record's order: a job is recorded once, under its workdir."""
    from ..server.step_reaper import JOBS_KEY

    found = []
    for step in record.to_dict()["steps"]:
        jobs = (step.get("extra") or {}).get(JOBS_KEY)
        for facts in (jobs if isinstance(jobs, dict) else {}).values():
            if isinstance(facts, dict):
                found.append((str(step.get("name") or ""), facts))
    return found


def _run_record(job: Job) -> tuple[Any, str | None]:
    """The execution record of run *job*, or why there is none to read. The
    registry reads through to its database, so a record the server kept
    there is found after a restart; one kept in memory only is not."""
    from ..server.workflow_execution_registry import get_execution_registry

    execution_id = _spec_text(job, "execution_id")
    if execution_id is None:
        return None, _NO_EXECUTION_ID
    record = get_execution_registry().get(execution_id)
    if record is None:
        return None, _NO_RUN_RECORD
    if getattr(record, "durable_job_id", None) not in (None, job.job_id):
        return None, _NOT_THIS_RUN
    return record, None


def _step_cancellations(
    job: Job,
) -> tuple[list[ReceiptStepCancellation], list[ReceiptWarning]]:
    """The cancel records of the step jobs of cancelled run *job*, at most
    :data:`STEP_CANCEL_LIMIT`. Any other job has none, and nothing is looked
    up for it."""
    if _status(job.job_type) != "workflow_run" or _status(job.status) != "cancelled":
        return [], []
    record, why = _run_record(job)
    if record is None:
        return [], _warnings("cancellation", why)
    views = [_step_cancel_view(step, facts) for step, facts in _step_job_facts(record)]
    shown = [ReceiptStepCancellation(**view) for view in views if view]
    return shown[:STEP_CANCEL_LIMIT], _warnings("cancellation", _left_out(len(shown)))


def _left_out(count: int) -> str | None:
    """What to say when *count* step job records are more than one receipt
    lists; None when all are shown."""
    if count <= STEP_CANCEL_LIMIT:
        return None
    return (
        f"{count} step jobs have a cancel record; the first "
        f"{STEP_CANCEL_LIMIT} are shown"
    )


def _section(name: str, read: Callable[[], tuple], empty: Any) -> tuple:
    """One of the two sections above, degraded like a joined one: a read
    that raises gives the empty section and a warning that names it."""
    try:
        return read()
    except Exception as exc:  # noqa: BLE001 — one section, named
        logger.warning("job receipt section %s unreadable: %s", name, exc)
        return empty, _warnings(name, type(exc).__name__)


def build_receipt(store: JobStore, job: Job) -> JobReceiptResponse:
    """The receipt of a job the caller may read."""
    built = _build_attempt(store, job)
    attempt = _commit_attempt(store, job)
    attribution, unshown = _section(
        "attribution", lambda: _attribution(job), ReceiptAttribution()
    )
    cancellation, unkept = _section(
        "cancellation", lambda: _cancellation(store, job), None
    )
    step_cancels, unread = _section(
        "cancellation", lambda: _step_cancellations(job), []
    )
    joined = _joined(store, job)
    joined["warnings"] = [*joined["warnings"], *unshown, *unkept, *unread]
    return JobReceiptResponse(
        build=_build(built),
        job_id=job.job_id,
        job_type=_status(job.job_type),
        status=_status(job.status),
        project_id=job.project_id,
        execution_id=_spec_text(job, "execution_id"),
        workflow_name=_spec_text(job, "workflow_name"),
        workflow_version=_spec_text(job, "workflow_version"),
        commit_attempt=_attempt_view(attempt) if attempt else None,
        result_manifest=_result_manifest(job, attempt),
        outputs=_outputs(attempt or built),
        attribution=attribution,
        cancellation=cancellation,
        step_cancellations=step_cancels,
        **joined,
    )


def register(router: APIRouter) -> None:
    """Add the receipt route to ``api.jobs``' ``/umrs/jobs`` router, at that
    module's end. It reuses that module's identity and access helpers,
    imported here so neither module imports the other at load time. A plain
    route on that router, not a nested one: FastAPI 0.138 keeps an included
    router as one opaque entry in ``router.routes``, which route readers
    (``route.path``) cannot read."""
    from .jobs import (
        CallerIdentity,
        _enforce_job_access,
        get_caller_identity,
        get_job_store,
    )

    @router.get(
        "/{job_id}/receipt",
        operation_id="job_receipt",
        response_model=JobReceiptResponse,
        summary="A job's results as references",
        description=(
            "ADR-105 D-10: the job, its commit attempt's stored outputs (and "
            "whether each is ingested), its artifact-registry and a2l rows, and "
            "the knowledge ingest and understand jobs it chained, joined at read "
            "time. References only (ids, URIs, hashes), never content; a section "
            "that cannot be read is named in warnings. A native build adds "
            "`build`: what was signed, what UMRS recorded and what the job itself "
            "reported, kept apart; the last is the job's own word. ADR-139 D-6: who "
            "started the job (an approver and plan id only for a job a plan "
            "commit provably started and no retry or reproduce started "
            "again; a warning says why one is not shown) and the stored "
            "cancel record; a cancelled workflow run adds `step_cancellations`, "
            "the cancel record of each Slurm job of its steps. Another "
            "user's job answers 404 like an unknown id."
        ),
    )
    def get_job_receipt(
        job_id: str,
        caller: CallerIdentity = Depends(get_caller_identity),
        store: JobStore = Depends(get_job_store),
    ) -> JobReceiptResponse:
        """The job's receipt; another user's job answers 404.
        # auth: verified
        """
        try:
            job = store.get_job(job_id)
        except JobNotFoundError:
            raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
        _enforce_job_access(caller, job, action="receipt")
        return build_receipt(store, job)
