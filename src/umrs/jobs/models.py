"""
Job and Attempt models with enums.

These dataclasses mirror the database schema and provide type safety.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class JobType(Enum):
    """Types of jobs supported by UMRS."""

    INDEX_BUILD = "index_build"  # Build RAG index from dataset
    EMBEDDING_BATCH = "embedding_batch"  # Batch embedding computation
    PIPELINE_RUN = "pipeline_run"  # Execute ingestion pipeline
    WORKFLOW_RUN = "workflow_run"  # Execute registered user workflow
    ENDPOINT_PROVISION = "endpoint_provision"  # Provision Mini-RiVault
    MODEL_DOWNLOAD = "model_download"  # Download model weights to approved path
    CLEANUP = "cleanup"  # Delete resources
    DATA_INGESTION = "data_ingestion"  # Catalog + text extract after upload
    KNOWLEDGE_INGEST = "knowledge_ingest"  # Ingest sources → S3 artifacts
    KNOWLEDGE_UNDERSTAND = "knowledge_understand"  # Parse artifacts → KnowledgeIR
    # Chunk artifact text → canonical chunk nodes + knowledge_node_embeddings
    # vectors (audit B3 — the durable-ingest lane previously produced no
    # embeddings, leaving the vector retrieval plane permanently blind).
    KNOWLEDGE_EMBED = "knowledge_embed"
    KNOWLEDGE_VERIFY = "knowledge_verify"  # Run verifiers → confidence report
    KNOWLEDGE_EXPORT = "knowledge_export"  # Export knowledge bundle (.kb)
    ENDPOINT_UPGRADE = "endpoint_upgrade"  # Rolling model-version flip (Q-13)
    # Reserved (U3 S4a, D6): the worker surface is retired; one historical row.
    COMPANION_WORKER = "companion_worker"
    # ADR-046 A2 (2026-09-21): remote companion session sandbox (one attempt =
    # the sandbox's life; venue column = the claiming site).
    FRONTEND_SESSION = "frontend_session"
    # Server-hosted autonomous research loop (ADR-036 D1): one job per loop,
    # attempt = one hosted run; iterations checkpoint into the loop store.
    RESEARCH_LOOP = "research_loop_job"
    KNOWLEDGE_REINDEX = (
        "knowledge_reindex"  # Re-embed stale artifacts (S10 pattern; INDEX_BUILD seam)
    )
    # Vision inference calls wrapped request-driven (G-P4-2 / WP-09, ADR-044):
    # one durable job per /vision/infer/submit execution, attempt transitions
    # driven by the HTTP handlers (never scheduler-requeued — NEVER policy).
    VISION_INFER = "vision_infer"
    # ADR-047 (WP-09 round 2, 2026-09-12): new executor-driven classes land
    # registered in the enum IMMEDIATELY but dispatch-blocked with a typed
    # "not yet implemented" at submit-time until the executor side lands
    # (_UNDISPATCHABLE_JOB_TYPES in api/jobs.py). Phenoms stay honest: a type
    # exists (documented POST 400), and no durable attempt gets born that
    # can never finish.
    BATCH_INFER = "batch_infer"
    FINE_TUNE = "fine_tune"
    MODEL_EVAL = "model_eval"
    # Ops lane (2026-09-12): archive-aged companion research-session rows via
    # the ADR-035 archive cascade (never DELETE — mirror-aware delete is
    # r4's own lane; the server only archives what it owns).
    SESSION_GC = "session_gc"
    # ROADMAP 3.3 / D-37 scheduler leg: the durable path for companion
    # sbatch scripts — the client hands the script to UMRS, the server
    # submits via the SSH ControlMaster (the client never runs sbatch).
    HPC_SCRIPT = "hpc_script"
    # D-22 first lane: a durable accounting row per MCP server INSTANCE
    # (attempt = the instance's life; the registry + health probe own
    # the lifecycle truth; the start-on-front-end executor is the named
    # tail gated on the mcp-trusted manifest format).
    MCP_SERVER = "mcp_server"
    # D-44 catalog quality measurement: run a domain benchmark suite against
    # the project's knowledge catalog and record scores over time. ADR-047
    # phenom — registered now, dispatch-blocked with a typed 400 at submit
    # until the benchmark executor (and the ground-truth suite format) lands.
    DOMAIN_BENCHMARK = "domain_benchmark"
    # ADR-115 D-5 (MB-S2c, 2026-11-27): re-read one object inside UMRS and
    # record its SHA-256 verdict (verified | mismatch) on object_provenance.
    OBJECT_VERIFY = "object_verify"
    # ADR-110 I2d: inspect one registered step-image archive off the request path.
    STEP_IMAGE_CHECK = "step_image_check"
    # ADR-131 D-4 (S-5, 2026-12-24): one file from an external data source,
    # fetched by the transfer worker into the intake.
    SOURCE_IMPORT = "source_import"
    # ADR-141 slice 4 (gate v6): one signed native build under the person's
    # own account, made only by the build commit route.
    NATIVE_BUILD = "native_build"
    # Note: CONTEXT_RETENTION and CONVERSATION_SUMMARIZE excluded from selective merge


class JobStatus(Enum):
    """Job-level status (user intent)."""

    PLANNED = "planned"  # Created but not yet queued
    QUEUED = "queued"  # Ready to schedule
    RUNNING = "running"  # Has active attempt
    COMPLETED = "completed"  # Successfully finished
    ALL_COMPLETE = "all_complete"  # Fan-out parent completed all children
    FAILED = "failed"  # All retries exhausted
    CANCELLED = "cancelled"  # User cancelled


class AttemptStatus(Enum):
    """Attempt-level status (execution try)."""

    CREATED = "created"  # Attempt record created
    SUBMITTED = "submitted"  # Submitted to backend (Slurm/K8s/Compose)
    RUNNING = "running"  # Backend reports running
    SUCCEEDED = "succeeded"  # Completed successfully
    FAILED = "failed"  # Attempt failed (may retry)
    LOST = "lost"  # UMRS crashed, attempt orphaned


class RestartPolicy(Enum):
    """When to retry failed/lost attempts."""

    ON_CRASH = "on_crash"  # Retry on UMRS crash (default)
    ON_FAILURE = "on_failure"  # Retry on any failure
    NEVER = "never"  # No retry (destructive ops)


# Default backoff settings per job type
DEFAULT_BACKOFFS: dict[JobType, dict[str, Any]] = {
    JobType.VISION_INFER: {
        "delays": [30, 60, 120],  # never requeued (NEVER policy); table entry required
        "max_attempts": 1,
    },
    JobType.ENDPOINT_PROVISION: {
        "delays": [5, 10, 20],  # Fast retry
        "max_attempts": 3,
    },
    JobType.ENDPOINT_UPGRADE: {
        "delays": [10, 30, 60],  # Upgrade: replacement provision → flip
        "max_attempts": 2,  # Conservative: flip is non-idempotent
    },
    JobType.INDEX_BUILD: {
        "delays": [30, 60, 120],  # Slow retry
        "max_attempts": 5,
    },
    JobType.BATCH_INFER: {
        "delays": [30, 60, 120],  # Long input chunks tolerate patient requeue
        "max_attempts": 3,
    },
    JobType.MODEL_EVAL: {
        "delays": [20, 40, 80],  # Bench-run retry; never auto-restart on infra stall
        "max_attempts": 2,
    },
    JobType.DOMAIN_BENCHMARK: {
        # Phenom (ADR-047): table entry required for every kind; benchmark
        # runs are read-only scoring — patient retry, never auto-restart.
        "delays": [30, 60, 120],
        "max_attempts": 2,
    },
    JobType.HPC_SCRIPT: {
        # User sbatch scripts: the script's own semantics govern retries —
        # default requeue policy mirrors the Slurm default modestly.
        "delays": [30, 60, 120],
        "max_attempts": 2,
    },
    JobType.MCP_SERVER: {
        # Long-lived instance (attempt = its life): restart-on-death is
        # the hatch bridge's own lane client-side; a dead instance job
        # fails once, named — never an auto-restart loop.
        "delays": [30, 60, 120],
        "max_attempts": 1,
    },
    JobType.FINE_TUNE: {
        "delays": [300, 900, 1800],  # Heavyweight training; safer manual retry path
        "max_attempts": 1,
    },
    JobType.SESSION_GC: {
        "delays": [60, 300, 900],  # Archive sweeps; rarely needs a re-run
        "max_attempts": 1,
    },
    JobType.EMBEDDING_BATCH: {
        "delays": [30, 60, 120],
        "max_attempts": 5,
    },
    JobType.PIPELINE_RUN: {
        "delays": [15, 30, 60],  # Medium
        "max_attempts": 4,
    },
    JobType.WORKFLOW_RUN: {
        "delays": [15, 30, 60],
        "max_attempts": 4,
    },
    JobType.MODEL_DOWNLOAD: {
        "delays": [60, 120],  # Slow retry for downloads
        "max_attempts": 2,  # Limited retries (network issues)
    },
    JobType.CLEANUP: {
        "delays": [],
        "max_attempts": 1,  # No retry for cleanup
    },
    JobType.DATA_INGESTION: {
        "delays": [10, 30, 60],
        "max_attempts": 4,
    },
    JobType.OBJECT_VERIFY: {
        # A re-read that found no verdict (store hiccup, object changed while
        # read) retries; a verdict (verified or mismatch) completes the job.
        "delays": [10, 30, 60],
        "max_attempts": 3,
    },
    JobType.STEP_IMAGE_CHECK: {
        # A temporary object-store outage retries; a verdict is terminal.
        "delays": [10, 30, 60],
        "max_attempts": 3,
    },
    JobType.SOURCE_IMPORT: {
        # A dropped or busy remote: patient retries of this one file.
        "delays": [30, 120, 300],
        "max_attempts": 3,
    },
    JobType.NATIVE_BUILD: {
        # One signature, one build: a failed build is never tried again. A
        # server restart re-attaches to the gate's job (``jobs.tries``).
        "delays": [],
        "max_attempts": 1,
    },
    JobType.KNOWLEDGE_INGEST: {
        "delays": [30, 60, 120],
        "max_attempts": 3,
    },
    JobType.KNOWLEDGE_UNDERSTAND: {
        "delays": [30, 60, 120],
        "max_attempts": 3,
    },
    JobType.KNOWLEDGE_EMBED: {
        "delays": [30, 60, 120],
        "max_attempts": 3,
    },
    JobType.KNOWLEDGE_REINDEX: {
        "delays": [60, 120, 240],  # Re-index is expensive; few, slow retries
        "max_attempts": 3,
    },
    JobType.KNOWLEDGE_VERIFY: {
        "delays": [10, 30, 60],
        "max_attempts": 2,
    },
    JobType.KNOWLEDGE_EXPORT: {
        "delays": [30, 60, 120],
        "max_attempts": 3,
    },
    # Companion worker is a supervised long-lived venue: bounded restarts
    # with slow backoff, not infinite respawn (design doc T3 §4). Delays in
    # seconds mirror the idle-TTL loop so reconnect churn doesn't beat up minio.
    JobType.COMPANION_WORKER: {
        "delays": [30, 60, 300, 600],
        "max_attempts": 6,
    },
    # Research loop: a LOST attempt resumes the campaign at its last
    # iteration checkpoint (ADR-036 (b)) — retries are cheap, so short
    # delays and few tries; ERROR loops are terminal (not re-driven).
    JobType.RESEARCH_LOOP: {
        "delays": [5, 30, 60],
        "max_attempts": 4,
    },
    # Frontend session: provisioning failures are terminal by policy
    # (restart_policy=never at submit); the entry only names the lane.
    JobType.FRONTEND_SESSION: {
        "delays": [30],
        "max_attempts": 1,
    },
    # Note: CONTEXT_RETENTION and CONVERSATION_SUMMARIZE backoffs excluded
}


def generate_job_id() -> str:
    """Generate a unique job ID."""
    return f"job-{uuid.uuid4().hex[:12]}"


def generate_attempt_id() -> str:
    """Generate a unique attempt ID."""
    return f"att-{uuid.uuid4().hex[:12]}"


def compute_idempotency_key(
    project_id: str,
    user_id: str,
    job_type: JobType,
    spec: dict[str, Any],
) -> str:
    """
    Compute stable idempotency key from job parameters.

    This prevents duplicate jobs from client retries.
    """
    spec_json = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    combined = f"{project_id}:{user_id}:{job_type.value}:{spec_json}"
    return hashlib.sha256(combined.encode()).hexdigest()[:32]


#: Job types whose identical spec is new work each time, not a client retry:
#: a KNOWLEDGE_REINDEX is a pass over whatever is stale when it runs (ADR-093
#: D-11, wave F). Hashing its spec made an identical repeat 409 for ever (the
#: unique index on (project_id, idempotency_key) is not partial on status)
#: and, over ZMQ, silently return the old completed job.
#: Job types deduplicated ONLY while an identical job is in flight (N3,
#: 2026-10-21): a KNOWLEDGE_INGEST of the same sources is double-click
#: protected (409 naming the live job), but once that job is terminal the
#: same spec is a fresh pass, so a git repo or URL can be re-ingested to pick
#: up new content. Their keys are fresh-pass keys (below);
#: ``JobStore.create_job`` refuses while a job of the same spec hash is live.
INFLIGHT_DEDUPE_JOB_TYPES = frozenset({JobType.KNOWLEDGE_INGEST})
FRESH_PASS_JOB_TYPES = (
    frozenset({JobType.KNOWLEDGE_REINDEX}) | INFLIGHT_DEDUPE_JOB_TYPES
)

#: Statuses after which a job does no more work.
TERMINAL_JOB_STATUSES = frozenset(
    {JobStatus.COMPLETED, JobStatus.ALL_COMPLETE, JobStatus.FAILED, JobStatus.CANCELLED}
)

#: Attempt states that may still own a backend resource. Drain/recovery reads
#: include CREATED as well as the monitor's SUBMITTED/RUNNING pair.
ACTIVE_ATTEMPT_STATUSES = frozenset(
    {AttemptStatus.CREATED, AttemptStatus.SUBMITTED, AttemptStatus.RUNNING}
)


@dataclass(frozen=True)
class VerifyJobs:
    """The caller's ``OBJECT_VERIFY`` jobs of one object version."""

    #: The newest one, a queued or running one first; "" when there is none.
    job_id: str = ""
    is_open: bool = False
    #: The jobs that named this version and ended without a verdict.
    failures: int = 0
    failed_job_id: str = ""
    #: Why the last of them failed.
    failed_reason: str = ""


def default_idempotency_key(
    project_id: str,
    user_id: str,
    job_type: JobType,
    spec: dict[str, Any],
) -> str:
    """The key a job submitted without one gets: the spec hash, plus a fresh
    16-hex suffix for :data:`FRESH_PASS_JOB_TYPES` (49 chars, within the
    column's 64). A caller's own key still deduplicates as before."""
    key = compute_idempotency_key(project_id, user_id, job_type, spec)
    if job_type in FRESH_PASS_JOB_TYPES:
        return f"{key}:{uuid.uuid4().hex[:16]}"
    return key


@dataclass
class Job:
    """
    Job record (user intent).

    Immutable after creation except for:
    - status transitions
    - active_attempt_id / commit_attempt_id updates
    - timestamp updates
    """

    job_id: str
    project_id: str
    user_id: str
    job_type: JobType
    spec: dict[str, Any]  # JSONB - job-specific parameters
    idempotency_key: str

    status: JobStatus = JobStatus.PLANNED
    priority: int = 0  # Higher = more urgent

    desired_max_attempts: int = 3
    restart_policy: RestartPolicy = RestartPolicy.ON_CRASH

    # Job TTL — how long the job container stays alive after completion
    # None = terminate immediately (default)
    # > 0 = seconds to keep alive
    # -1 = until partition walltime limit
    ttl_seconds: int | None = None

    # Fan-out/fan-in job orchestration (GitHub Issue #87, TASK-015-005)
    # Child job IDs spawned by this parent job
    fan_out_child_job_ids: list[str] = field(default_factory=list)

    # WP-14 claim-side cluster scoping: the site this job belongs to.
    # Empty string = shared/global (pre-venue rows; deliberately global jobs).
    venue: str = ""

    next_run_at: datetime | None = None
    active_attempt_id: str | None = None
    commit_attempt_id: str | None = None

    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    last_state_change_at: datetime | None = None
    last_heartbeat_at: datetime | None = None

    def can_retry(self, current_attempt_no: int) -> bool:
        """Check if job can be retried given current attempt number."""
        if self.restart_policy == RestartPolicy.NEVER:
            return False
        return current_attempt_no < self.desired_max_attempts

    def get_backoff_delay(self, attempt_no: int) -> int:
        """Get backoff delay in seconds for retry."""
        backoff = DEFAULT_BACKOFFS.get(self.job_type, {"delays": [30, 60, 120]})
        delays = backoff["delays"]
        if not delays:
            return 0
        # Use last delay for attempts beyond array length
        idx = min(attempt_no - 1, len(delays) - 1)
        return delays[idx] if idx >= 0 else delays[0]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "job_id": self.job_id,
            "project_id": self.project_id,
            "user_id": self.user_id,
            "job_type": self.job_type.value,
            "spec": self.spec,
            "idempotency_key": self.idempotency_key,
            "status": self.status.value,
            "priority": self.priority,
            "desired_max_attempts": self.desired_max_attempts,
            "restart_policy": self.restart_policy.value,
            "ttl_seconds": self.ttl_seconds,
            "fan_out_child_job_ids": self.fan_out_child_job_ids,
            "venue": self.venue,
            "next_run_at": self.next_run_at.isoformat() if self.next_run_at else None,
            "active_attempt_id": self.active_attempt_id,
            "commit_attempt_id": self.commit_attempt_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_state_change_at": self.last_state_change_at.isoformat()
            if self.last_state_change_at
            else None,
            "last_heartbeat_at": self.last_heartbeat_at.isoformat()
            if self.last_heartbeat_at
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Job:
        """Create from dictionary."""
        return cls(
            job_id=data["job_id"],
            project_id=data["project_id"],
            user_id=data["user_id"],
            job_type=JobType(data["job_type"]),
            spec=data["spec"],
            idempotency_key=data["idempotency_key"],
            status=JobStatus(data["status"]),
            priority=data.get("priority", 0),
            desired_max_attempts=data.get("desired_max_attempts", 3),
            restart_policy=RestartPolicy(data.get("restart_policy", "on_crash")),
            ttl_seconds=data.get("ttl_seconds"),
            fan_out_child_job_ids=data.get("fan_out_child_job_ids", []),
            venue=str(data.get("venue") or ""),
            next_run_at=_parse_datetime(data.get("next_run_at")),
            active_attempt_id=data.get("active_attempt_id"),
            commit_attempt_id=data.get("commit_attempt_id"),
            created_at=_parse_datetime(data.get("created_at"))
            or datetime.now(timezone.utc).replace(tzinfo=None),
            updated_at=_parse_datetime(data.get("updated_at"))
            or datetime.now(timezone.utc).replace(tzinfo=None),
            last_state_change_at=_parse_datetime(data.get("last_state_change_at")),
            last_heartbeat_at=_parse_datetime(data.get("last_heartbeat_at")),
        )


@dataclass
class JobAttempt:
    """
    Attempt record (one execution try).

    Multiple attempts per job on retries.
    """

    attempt_id: str
    job_id: str
    attempt_no: int  # 1-based

    backend: str  # "slurm", "kubernetes", "compose"
    backend_ref: str | None = None  # Slurm job ID, K8s Job name, etc.

    status: AttemptStatus = AttemptStatus.CREATED

    started_at: datetime | None = None
    ended_at: datetime | None = None

    exit_reason: str | None = None  # Error message or success detail
    log_uri: str | None = None  # s3://…/jobs/<job_id>/attempt_<n>/logs

    # Operational fields
    metrics: dict[str, Any] = field(default_factory=dict)  # JSONB
    umrs_instance_id: str | None = None  # Which UMRS started this
    scheduler_claimed_at: datetime | None = None
    status_detail: str | None = None  # e.g., "polling readiness"

    # Ignored attempt tracking
    ignored_at: datetime | None = None
    ignore_reason: str | None = None

    created_at: datetime = field(default_factory=datetime.utcnow)

    @property
    def output_prefix(self) -> str:
        """S3 path prefix for this attempt's outputs."""
        return f"jobs/{self.job_id}/attempt_{self.attempt_no}"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "attempt_id": self.attempt_id,
            "job_id": self.job_id,
            "attempt_no": self.attempt_no,
            "backend": self.backend,
            "backend_ref": self.backend_ref,
            "status": self.status.value,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "exit_reason": self.exit_reason,
            "log_uri": self.log_uri,
            "metrics": self.metrics,
            "umrs_instance_id": self.umrs_instance_id,
            "scheduler_claimed_at": self.scheduler_claimed_at.isoformat()
            if self.scheduler_claimed_at
            else None,
            "status_detail": self.status_detail,
            "ignored_at": self.ignored_at.isoformat() if self.ignored_at else None,
            "ignore_reason": self.ignore_reason,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobAttempt:
        """Create from dictionary."""
        return cls(
            attempt_id=data["attempt_id"],
            job_id=data["job_id"],
            attempt_no=data["attempt_no"],
            backend=data["backend"],
            backend_ref=data.get("backend_ref"),
            status=AttemptStatus(data["status"]),
            started_at=_parse_datetime(data.get("started_at")),
            ended_at=_parse_datetime(data.get("ended_at")),
            exit_reason=data.get("exit_reason"),
            log_uri=data.get("log_uri"),
            metrics=data.get("metrics", {}),
            umrs_instance_id=data.get("umrs_instance_id"),
            scheduler_claimed_at=_parse_datetime(data.get("scheduler_claimed_at")),
            status_detail=data.get("status_detail"),
            ignored_at=_parse_datetime(data.get("ignored_at")),
            ignore_reason=data.get("ignore_reason"),
            created_at=_parse_datetime(data.get("created_at"))
            or datetime.now(timezone.utc).replace(tzinfo=None),
        )


def _parse_datetime(value: str | None) -> datetime | None:
    """Parse ISO format datetime string."""
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    # Handle both with and without 'Z' suffix
    value = value.removesuffix("Z")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None
