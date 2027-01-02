"""
Job REST API (U-731 ~ U-735).

Provides:
- POST /umrs/jobs - Submit a new job
- GET /umrs/jobs - List jobs with filters; ``fields=`` projection, an
  opaque ``cursor``, ``summary=true`` aggregates (ADR-105 D-6, S6a)
- GET /umrs/jobs/{job_id} - Get job details with attempts
- POST /umrs/jobs/{job_id}/cancel - Cancel a job
- POST /umrs/jobs/{job_id}/retry - Force retry a job
- POST /umrs/jobs/plan, /umrs/jobs/commit - Plan, then start, a script job
  (ADR-105 D-4, ``job_plans``)
- GET /umrs/jobs/events - The caller's job-terminal events after a cursor
  (ADR-105 D-5)
"""

import asyncio
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, NoReturn

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..api.endpoint_policy import (
    _check_endpoint_spec,
    _deny_unless,
    _spec_targets,
)
from ..jobs.cancel_gateway import register_store_getter as _register_store_getter
from ..jobs.job_events import (
    JOB_EVENT_KIND_PREFIX,
    stamp_origin_session,
    valid_session_id,
)
from ..jobs.manifest import without_host_name
from ..jobs.models import (
    Job,
    JobAttempt,
    JobStatus,
    JobType,
    RestartPolicy,
)
from ..jobs.read_query import (
    JobKeysetPosition,
    JobReadFilters,
    position_from_fields,
    position_to_fields,
)
from ..jobs.read_summary import fold_summary
from ..jobs.service import validate_embedding_batch_spec
from ..jobs.store import (
    DuplicateJobError,
    InvalidTransitionError,
    JobNotFoundError,
    JobStore,
    cross_site_venue_refusal,
)
from .job_plans import refuse_unplanned, rerun_jobs
from .job_plans import register as _register_plan_routes
from .read_cursor import decode_cursor, encode_cursor, scope_key
from .read_fields import FieldsError, parse_fields, project
from .read_shaping_models import ReadSummary
from .request_headers import caller_actor, session_id_header
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/jobs", tags=["jobs"])


# =============================================================================
# Dependency Injection
# =============================================================================

# Global job store instance (set during app startup)
_job_store: JobStore | None = None


def set_job_store(store: JobStore) -> None:
    """Set the global job store instance."""
    global _job_store
    _job_store = store


def get_job_store() -> JobStore:
    """Get the global job store instance."""
    if _job_store is None:
        raise_typed(PlatformError.jobs("unavailable", "Job store not initialized"))
    return _job_store


def get_optional_job_store() -> JobStore | None:
    """Return the configured job store, if this process owns one."""
    return _job_store


# ADR-058/WP-22: hand the orchestrator/janitor layers a jobs-layer cancel
# seam without ever importing them from api/. See jobs.cancel_gateway.
_register_store_getter(get_optional_job_store)


def _strict_auth_mode() -> bool:
    # Default strict (audit B12): mvp is an explicit dev opt-in, never the
    # silent default — an unconfigured process must not run wide open.
    return os.environ.get("UMRS_AUTH_MODE", "strict").strip().lower() == "strict"


def _header_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


@dataclass
class CallerIdentity:
    """Identity of the API caller, extracted from request parameters.

    In production this will come from JWT claims via Gateway.
    For now, accept as query params (matching the models API MVP pattern).
    """

    user_id: str
    project_id: str
    is_admin: bool = False

    def can_access_job(self, job: "Job") -> bool:
        """Check if caller can access a job (owner or admin)."""
        if self.is_admin:
            return True
        return job.project_id == self.project_id and job.user_id == self.user_id

    @property
    def is_anonymous(self) -> bool:
        """No verified project identity (anonymous scope, R1 parity)."""
        return not bool(self.project_id)

    @property
    def personal_project(self) -> str:
        """Personal three-tier namespace (``user:<uid>``, R1 parity)."""
        return f"user:{self.user_id}"


def get_caller_identity(
    caller_user_id: str | None = Query(None, description="Caller's user ID"),
    caller_project_id: str | None = Query(None, description="Caller's project ID"),
    is_admin: bool = Query(
        False, description="Admin flag (legacy, ignored in strict mode)"
    ),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
) -> CallerIdentity:
    """Build caller identity from request params.

    Production: extract from Gateway-verified headers only.
    ``is_admin`` is derived from the ``X-Verified-Is-Admin`` header
    when present; the query-param ``is_admin`` is only used in
    non-strict MVP/testing mode when no verified headers are sent.

    Strict mode honors verified headers only with a valid gateway HMAC
    signature (shared-secret class closure, live-spoof-proof).
    """
    verified_user_id = _header_str(x_user_id)
    verified_project_id = _header_str(x_verified_project_id)
    if verified_user_id and verified_project_id:
        from ._verified_headers import handshake_secret, verified_headers_trusted

        admin = _header_str(x_verified_is_admin) in ("true", "1")
        if not verified_headers_trusted(
            strict=_strict_auth_mode(),
            secret=handshake_secret(),
            presented_hmac=_header_str(x_verified_hmac),
            user_id=verified_user_id,
            project_id=verified_project_id,
            is_admin=admin,
        ):
            raise_typed(
                PlatformError.auth(
                    "gateway_signature_rejected",
                    "Gateway-verified identity signature rejected",
                )
            )
        return CallerIdentity(
            user_id=verified_user_id,
            project_id=verified_project_id,
            is_admin=admin,
        )

    if _strict_auth_mode():
        raise_typed(
            PlatformError.auth(
                "gateway_identity_required", "Missing Gateway-verified caller identity"
            )
        )

    from ._identity import warn_legacy_params_once

    warn_legacy_params_once("jobs.get_caller_identity")
    if not caller_user_id or not caller_project_id:
        raise_typed(
            PlatformError.auth(
                "caller_identity_required",
                "caller_user_id and caller_project_id are required",
            )
        )

    return CallerIdentity(
        user_id=caller_user_id.strip(),
        project_id=caller_project_id.strip(),
        is_admin=is_admin,
    )


def _enforce_job_scope_policy(
    job_type: "JobType",
    spec: dict[str, Any],
    user_id: str,
    project_id: str,
    is_admin: bool,
) -> None:
    """Content-scope authorization for durable-job submission.

    Pre-fix (M10 HIGH): create_job gated only on job_type dispatchability.
    A MODEL_DOWNLOAD job with ``spec.scope="system"`` auto-registers the
    downloaded model SYSTEM-scope with no ACL context at all, and provision
    resolution sorts system scope first — one raw durable job poisoned the
    tenant-wide model registry and re-homed incompatible-provision requests.
    This guard applies the same rules as the direct ``stage_model`` route
    so the durable path can no longer bypass them.

    Debug/trace-dumpers (workers reading job state) out of scope here — this
    covers job types with model-registry side effects only.
    """
    if job_type != JobType.MODEL_DOWNLOAD:
        return
    scope = str(spec.get("scope") or "user")
    metadata = spec.get("metadata") or {}
    if scope == "system":
        _deny_unless(is_admin, "system-scope model registration requires admin role")
        return
    _check_scope_target(scope, metadata, user_id, project_id, is_admin)


def _enforce_spec_resources(
    job_type: "JobType",
    spec: dict[str, Any],
    user_id: str,
    is_admin: bool,
    fan_out_jobs: list[dict[str, Any]] | None,
) -> None:
    """A data_ingestion bucket / index_build (database, table) the caller may
    use — the parent and every fan-out child (shared with the ZMQ submit,
    ``job_tracking_handler.spec_resource_refusal``; review 2026-10-04)."""
    from ..server.job_tracking_handler import spec_resource_refusal

    for target_type, target_spec in _spec_targets(job_type, spec, fan_out_jobs):
        refusal = spec_resource_refusal(target_type, target_spec, user_id, is_admin)
        _deny_unless(refusal is None, refusal or "")


def _enforce_cleanup_target(
    job_type: "JobType",
    spec: dict[str, Any],
    caller: tuple[str, str, bool],
    fan_out_jobs: list[dict[str, Any]] | None,
    store: Any,
) -> None:
    """403 for a ``cleanup`` job (parent or fan-out child) whose endpoint the
    caller may not manage (ADR-122 D-4; shared with the ZMQ submit,
    ``jobs.cleanup_admission.cleanup_target_refusal``). ``caller`` is
    (user_id, project_id, is_admin). The refusal is the same whether the
    endpoint exists."""
    from ..jobs.cleanup_admission import cleanup_target_refusal

    for target_type, target_spec in _spec_targets(job_type, spec, fan_out_jobs):
        refusal = cleanup_target_refusal(
            target_type, target_spec, caller=caller, job_store=store
        )
        _deny_unless(refusal is None, refusal or "")


def _enforce_spec_shape(
    job_type: "JobType",
    spec: dict[str, Any],
    fan_out_jobs: list[dict[str, Any]] | None,
) -> None:
    """400 for a spec (parent or fan-out child) its lane would refuse anyway."""
    from ..jobs.object_verify import validate_spec

    for target_type, target_spec in _spec_targets(job_type, spec, fan_out_jobs):
        if target_type == JobType.EMBEDDING_BATCH:
            try:
                validate_embedding_batch_spec(target_spec)
            except (TypeError, ValueError) as exc:
                raise_typed(PlatformError.jobs("bad_request", str(exc)), cause=exc)
            continue
        if target_type != JobType.OBJECT_VERIFY:
            continue
        try:
            validate_spec(target_spec if isinstance(target_spec, dict) else {})
        except ValueError as exc:
            raise_typed(PlatformError.jobs("bad_request", str(exc)), cause=exc)


def _enforce_spec_project(
    job_type: "JobType",
    spec: dict[str, Any],
    project_id: str,
    fan_out_jobs: list[dict[str, Any]] | None,
) -> None:
    """403 for a project-scoped spec (parent or fan-out child) naming a
    project other than the verified one the job is stored under (shared
    with the ZMQ submit, ``job_tracking_handler.spec_project_refusal``;
    cycle-3 memfix N7). The refusal is the same whether that project exists."""
    from ..server.job_tracking_handler import spec_project_refusal

    for target_type, target_spec in _spec_targets(job_type, spec, fan_out_jobs):
        refusal = spec_project_refusal(target_type, target_spec, project_id)
        _deny_unless(refusal is None, refusal or "")


def _enforce_endpoint_host_paths(
    job_type: "JobType",
    spec: dict[str, Any],
    caller: tuple[str, str, bool],
    fan_out_jobs: list[dict[str, Any]] | None,
) -> None:
    """An endpoint_provision spec (parent or fan-out child) follows the rule of
    POST /umrs/endpoints/provision: a non-admin may name only a catalog model
    it may provision, may not set env_vars, container_image or tier=system,
    and its mount sources and a host model_path it names must lie under its
    own roots (``jobs/endpoint_policy.py`` shared home, 2026-10-19). Both
    seams honor it (ZMQ submit enforces identically); ``caller`` is
    (user_id, project_id, is_admin)."""
    if caller[2]:  # is_admin
        return
    for target_type, target_spec in _spec_targets(job_type, spec, fan_out_jobs):
        if target_type == JobType.ENDPOINT_PROVISION and isinstance(target_spec, dict):
            _check_endpoint_spec(target_spec, caller[0], caller[1])


def _check_scope_target(
    scope: str,
    metadata: dict[str, Any],
    user_id: str,
    project_id: str,
    is_admin: bool,
) -> None:
    """Validate project/user scope targets (keeps the gate ≤ 9 branches)."""
    if scope == "project":
        target = metadata.get("project_id") or project_id
        _deny_unless(
            target == project_id or is_admin,
            "cannot register a project-scope model into another project",
        )
        return
    _deny_unless(
        not metadata.get("owner_id") or metadata["owner_id"] == user_id or is_admin,
        "cannot register a user-scope model under another user",
    )


def _resolve_job_create_identity_primitive(
    x_user_id: str | None,
    x_project_id_from_body: str | None,
    x_user_id_from_body: str | None,
    x_verified_project_id: str | None,
    x_verified_is_admin: str | None,
    x_verified_hmac: str | None,
) -> tuple[str, str, bool]:
    """Strict-mode identity + admin tuple for durable-job submission.

    Pre-fix this resolver trusted X-User-ID + X-Verified-Project-ID alone —
    the same plain-header spoof class as wave-3's endpoints resolver (live
    PoC exploited on create_job specifically). Verification via the shared
    gateway HMAC handshake is MANDATORY in strict mode.
    """
    exists_identifier_handshake = _header_str(x_verified_hmac)
    verified_user_id = _header_str(x_user_id)
    verified_project_id = _header_str(x_verified_project_id)
    if _strict_auth_mode():
        from ._verified_headers import handshake_secret, verified_headers_trusted

        admin = _header_str(x_verified_is_admin) in ("true", "1")
        trusted = verified_headers_trusted(
            strict=True,
            secret=handshake_secret(),
            presented_hmac=exists_identifier_handshake,
            user_id=verified_user_id,
            project_id=verified_project_id,
            is_admin=admin,
        )
        if not trusted:
            raise_typed(
                PlatformError.auth(
                    "gateway_signature_rejected",
                    "Gateway-verified identity signature rejected",
                )
            )
        return verified_project_id, verified_user_id, admin
    if verified_user_id and verified_project_id:
        admin = _header_str(x_verified_is_admin) in ("true", "1")
        return verified_project_id, verified_user_id, admin
    # mvp compatibility: fall back to the request body identity the way the
    # pre-fix resolver did; strict mode never reaches here.
    pid = x_project_id_from_body
    uid = x_user_id_from_body
    if pid and uid:
        return pid, uid, False
    raise_typed(
        PlatformError.auth(
            "gateway_identity_required", "Missing Gateway-verified caller identity"
        )
    )


# =============================================================================
# Request/Response Models
# =============================================================================


class JobSpec(BaseModel):
    """Job specification - parameters for the job."""

    # Common fields
    # EMBEDDING_BATCH also accepts model_name; its shared validator owns the
    # type check so malformed specs receive the API's typed 400 response.
    model: Any = Field(None, description="Model name for inference jobs")
    model_path: str | None = Field(None, description="Path to model files")

    # Data job fields
    dataset: str | None = Field(None, description="Dataset name/path for data jobs")
    # The embedding backend accepts {path: ...} and {file: ...} path forms.
    output_path: Any = Field(None, description="Output path for results")

    # Additional params (extensible)
    extra: dict[str, Any] | None = Field(
        default_factory=dict, description="Additional job-specific parameters"
    )

    model_config = ConfigDict(extra="allow")


class JobCreateRequest(BaseModel):
    """Request to create a new job."""

    project_id: str = Field(..., description="Project/tenant identifier")
    user_id: str = Field(..., description="User who created the job")
    job_type: str = Field(
        ...,
        description="Job type: index_build, embedding_batch, pipeline_run, endpoint_provision, cleanup",
    )
    spec: JobSpec = Field(..., description="Job specification")

    idempotency_key: str | None = Field(
        None, description="Idempotency key (auto-generated if not provided)"
    )
    priority: int = Field(0, ge=-100, le=100, description="Priority (-100 to 100)")
    max_attempts: int = Field(3, ge=1, le=10, description="Max retry attempts")
    restart_policy: str = Field(
        "on_crash", description="Restart policy: on_crash, on_failure, never"
    )

    # Job TTL — how long the job stays alive after completion
    # None = terminate immediately (default)
    # > 0 = seconds to keep alive
    # -1 = until partition walltime limit
    ttl_seconds: int | None = Field(
        None,
        description=(
            "Time-to-live in seconds after job completion. "
            "None=terminate immediately, >0=keep alive N seconds, "
            "-1=keep alive until partition walltime limit."
        ),
    )

    # Fan-out job orchestration (GitHub Issue #87, TASK-015-005)
    fan_out_jobs: list[dict[str, Any]] | None = Field(
        None,
        description=(
            "Child jobs to create via fan-out. Each child spec contains "
            "job_type, spec, and optional depends_on (job IDs to wait for)."
        ),
    )

    enqueue_immediately: bool = Field(
        True, description="Immediately queue for scheduling"
    )

    @field_validator("ttl_seconds")
    @classmethod
    def validate_ttl_seconds(cls, value: int | None) -> int | None:
        if value is not None and value != -1 and value <= 0:
            raise ValueError("ttl_seconds must be null, -1, or a positive integer")
        return value

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "project_id": "proj-123",
                "user_id": "user-456",
                "job_type": "endpoint_provision",
                "spec": {
                    "model": "rivault-gpt-oss-static",
                    "model_path": "/models/rivault-gpt-oss",
                },
                "priority": 0,
                "max_attempts": 3,
                "restart_policy": "on_crash",
                "enqueue_immediately": True,
            }
        }
    )


class AttemptResponse(BaseModel):
    """Attempt data for API responses."""

    attempt_id: str
    job_id: str
    attempt_no: int
    backend: str
    backend_ref: str | None
    status: str
    started_at: str | None
    ended_at: str | None
    exit_reason: str | None
    log_uri: str | None
    status_detail: str | None
    metrics: dict[str, Any]
    created_at: str


class JobResponse(BaseModel):
    """Job data for API responses."""

    job_id: str
    project_id: str
    user_id: str
    job_type: str
    spec: dict[str, Any]
    status: str
    priority: int
    desired_max_attempts: int
    restart_policy: str
    ttl_seconds: int | None = None
    remaining_alive_seconds: int | None = None
    fan_out_child_job_ids: list[str] = Field(default_factory=list)
    # Multi-HPC plan S3 (2026-10-24): the site that claims this row (the
    # jobs table is shared by every umrs-front; "" = pre-venue/shared row).
    venue: str = ""
    next_run_at: str | None
    active_attempt_id: str | None
    commit_attempt_id: str | None
    created_at: str
    updated_at: str
    last_state_change_at: str | None

    # Included in detail view
    attempts: list[AttemptResponse] | None = None
    cancel_state: str | None = Field(
        default=None,
        description=(
            "For a cancelled job (ADR-139 D-5), how far its cancel got: "
            "cancel_requested (the work may still run), cancel_acknowledged "
            "(the scheduler accepted the cancel; the end is not confirmed) or "
            "cancelled (the scheduler's accounting reports the job cancelled, "
            "or the work never reached a scheduler). Null for a job that was "
            "not cancelled and when it is not known. Only the read of one job "
            "fills it; the rows of a job list leave it null."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "job_id": "job-abc123",
                "project_id": "proj-123",
                "user_id": "user-456",
                "job_type": "endpoint_provision",
                "spec": {"model": "rivault-gpt-oss-static"},
                "status": "running",
                "priority": 0,
                "desired_max_attempts": 3,
                "restart_policy": "on_crash",
                "ttl_seconds": 300,
                "next_run_at": None,
                "active_attempt_id": "att-xyz789",
                "commit_attempt_id": None,
                "created_at": "2024-01-15T10:30:00Z",
                "updated_at": "2024-01-15T10:31:00Z",
                "last_state_change_at": "2024-01-15T10:31:00Z",
            }
        }
    )


class JobListResponse(BaseModel):
    """Response for job listing.

    ADR-105 D-6 (S6a) read shaping, additive: ``items`` carries the
    ``fields=`` projection (``jobs`` is then empty), ``next_cursor`` the
    position after this page, ``summary`` the ``summary=true`` aggregates
    (``jobs`` empty, ``total`` = every matching job).
    """

    jobs: list[JobResponse]
    total: int
    limit: int
    offset: int
    items: list[dict[str, Any]] | None = Field(
        default=None,
        description="With fields=: the projected rows (job_id plus the asked fields)",
    )
    next_cursor: str | None = Field(
        default=None,
        description="Pass as cursor= for the next page; null on the last page",
    )
    summary: ReadSummary | None = Field(
        default=None, description="Present with summary=true"
    )


class JobEvent(BaseModel):
    """One job-terminal event (a ``platform_notifications`` row, ADR-105 D-5)."""

    id: int = Field(..., description="Row id; the cursor for the next read")
    kind: str = Field(
        ..., description="job.succeeded|job.failed|job.cancelled|job.lost"
    )
    title: str = Field("", description="One-line summary")
    detail: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "job_id, job_type, status, execution_id, session_id, "
            "exit_reason, finished_at"
        ),
    )
    created_at: str | None = None
    project_id: str = ""


class JobEventsResponse(BaseModel):
    """A cursor page of the caller's job events (ascending by id)."""

    events: list[JobEvent]
    cursor: int = Field(
        ..., description="Last returned id (or `after` when none): the next `after`"
    )


class JobCreateResponse(BaseModel):
    """Response for job creation."""

    job_id: str
    status: str
    message: str


class JobActionResponse(BaseModel):
    """Response for job actions (cancel, retry)."""

    job_id: str
    action: str
    success: bool
    message: str
    cancel_state: str | None = Field(
        default=None,
        description=(
            "For a cancel (ADR-139 D-5), what is known at answer time: "
            "cancel_requested (the work may still run), cancel_acknowledged "
            "(the scheduler accepted the cancel; the end is not confirmed) or "
            "cancelled (the scheduler's accounting reports the job cancelled, "
            "or the work never reached a scheduler). Of several jobs "
            "cancelled together, the one furthest from the end."
        ),
    )


# =============================================================================
# Helper Functions
# =============================================================================


def _job_to_response(job: Job, include_attempts: bool = False) -> JobResponse:
    """Convert Job model to response."""
    return JobResponse(
        job_id=job.job_id,
        project_id=job.project_id,
        user_id=job.user_id,
        job_type=job.job_type.value,
        spec=job.spec,
        status=job.status.value,
        priority=job.priority,
        desired_max_attempts=job.desired_max_attempts,
        restart_policy=job.restart_policy.value,
        ttl_seconds=job.ttl_seconds,
        remaining_alive_seconds=(
            max(
                0,
                job.ttl_seconds
                - int(
                    (
                        datetime.now(timezone.utc)
                        - job.updated_at.replace(tzinfo=timezone.utc)
                    ).total_seconds()
                ),
            )
            if job.ttl_seconds
            and job.ttl_seconds > 0
            and job.status == JobStatus.COMPLETED
            else job.ttl_seconds
            if job.ttl_seconds == -1 and job.status == JobStatus.COMPLETED
            else None
        ),
        fan_out_child_job_ids=job.fan_out_child_job_ids,
        venue=job.venue,
        next_run_at=job.next_run_at.isoformat() if job.next_run_at else None,
        active_attempt_id=job.active_attempt_id,
        commit_attempt_id=job.commit_attempt_id,
        created_at=job.created_at.isoformat(),
        updated_at=job.updated_at.isoformat(),
        last_state_change_at=job.last_state_change_at.isoformat()
        if job.last_state_change_at
        else None,
        attempts=None,  # Set separately if needed
    )


def _job_cancel_state(job: Job, attempts: list[JobAttempt]) -> str | None:
    """How far the cancel of *job* got (ADR-139 D-5), from the cancel record
    in the metrics of the attempt the cancel ended; None for a job that is
    not cancelled, and for one whose attempt holds no record (it was
    cancelled before records were kept, or the record could not be written).
    A job that had no attempt to end has no stored record: it is what the
    record rule says of its attempts (``cancel_record.for_job``)."""
    from ..jobs.cancel_record import CANCEL_KEY, STATES, at_cancel, for_job

    if job.status != JobStatus.CANCELLED:
        return None
    seen = at_cancel(job, attempts)
    record = for_job(job, None, seen)
    if seen.ended is not None:
        record = (seen.ended.metrics or {}).get(CANCEL_KEY)
    state = record.get("state") if isinstance(record, dict) else None
    return state if state in STATES else None


def _attempt_to_response(attempt: JobAttempt) -> AttemptResponse:
    """Convert JobAttempt model to response."""
    return AttemptResponse(
        attempt_id=attempt.attempt_id,
        job_id=attempt.job_id,
        attempt_no=attempt.attempt_no,
        backend=attempt.backend,
        backend_ref=attempt.backend_ref,
        status=attempt.status.value,
        started_at=attempt.started_at.isoformat() if attempt.started_at else None,
        ended_at=attempt.ended_at.isoformat() if attempt.ended_at else None,
        exit_reason=attempt.exit_reason,
        log_uri=attempt.log_uri,
        status_detail=attempt.status_detail,
        # An older stored manifest holds the server's host name: not served.
        metrics=without_host_name(attempt.metrics),
        created_at=attempt.created_at.isoformat(),
    )


def _enforce_job_access(
    caller: CallerIdentity,
    job: Job,
    action: str = "access",
) -> None:
    """404 unless the caller owns the job or is admin.

    Another user's job answers exactly like an unknown id (same status and
    body), so a caller cannot probe which job ids exist (H-1 / ADR-086
    existence hiding; 2026-10-21: it was a 403, an existence oracle).
    """
    if not caller.can_access_job(job):
        logger.warning(
            "User %s/%s denied %s on job %s (owner: %s/%s)",
            caller.project_id,
            caller.user_id,
            action,
            job.job_id,
            job.project_id,
            job.user_id,
        )
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job.job_id}"))


# =============================================================================
# API Endpoints
# =============================================================================


@router.post(
    "",
    response_model=JobCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new job",
    description="Submit a new job for processing. Returns 409 if idempotency key already exists.",
)
async def create_job(
    request: JobCreateRequest,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    x_r4_session_id: str | None = Depends(session_id_header),  # either name (U3 S6b)
    origin_actor: str = Depends(caller_actor),
    store: JobStore = Depends(get_job_store),
) -> JobCreateResponse:
    """
    Create a new job (U-731).

    If idempotency_key is provided and already exists, returns the existing job_id.
    """
    try:
        # Parse job type
        try:
            job_type = JobType(request.job_type)
        except ValueError:
            raise_typed(
                PlatformError.jobs(
                    "bad_request",
                    f"Invalid job_type: {request.job_type}. "
                    f"Valid types: {[t.value for t in JobType]}",
                )
            )

        # #216 + extension availability: the parent and every fan-out child
        # are checked together after the spec exists and BEFORE any row insert.
        _enforce_client_job_types(job_type, request.fan_out_jobs)

        # Parse restart policy
        try:
            restart_policy = RestartPolicy(request.restart_policy)
        except ValueError:
            raise_typed(
                PlatformError.jobs(
                    "bad_request",
                    f"Invalid restart_policy: {request.restart_policy}. "
                    f"Valid policies: {[p.value for p in RestartPolicy]}",
                )
            )

        # Build spec dict. For embedding jobs, retain explicitly supplied nulls
        # so the shared validator sees the same contract as the backend; unset
        # declared fields must not mask model_name or input/output aliases.
        spec = request.spec.model_dump(
            exclude_none=job_type != JobType.EMBEDDING_BATCH,
            exclude_unset=job_type == JobType.EMBEDDING_BATCH,
        )
        _enforce_dispatchable_targets(
            job_type,
            spec,
            request.fan_out_jobs,
            getattr(store, "db_pool", None),
        )
        # ADR-105 D-5: the calling session tags its own job (client-asserted
        # lineage; event reads stay scoped to the verified caller).
        stamp_origin_session(spec, x_r4_session_id)
        _stamp_origin_actors(job_type, spec, request.fan_out_jobs, origin_actor)
        project_id, user_id, is_admin = _resolve_job_create_identity_primitive(
            x_user_id,
            request.project_id,
            request.user_id,
            x_verified_project_id,
            x_verified_is_admin,
            x_verified_hmac,
        )
        _enforce_job_scope_policy(job_type, spec, user_id, project_id, is_admin)
        _enforce_spec_shape(job_type, spec, request.fan_out_jobs)
        _enforce_spec_resources(job_type, spec, user_id, is_admin, request.fan_out_jobs)
        _enforce_spec_project(job_type, spec, project_id, request.fan_out_jobs)
        _enforce_cleanup_target(
            job_type, spec, (user_id, project_id, is_admin), request.fan_out_jobs, store
        )
        _enforce_endpoint_host_paths(
            job_type, spec, (user_id, project_id, is_admin), request.fan_out_jobs
        )
        _enforce_hpc_user_work(
            job_type,
            spec,
            (user_id, _header_str(x_verified_project_id)),
            request.fan_out_jobs,
        )
        refuse_unplanned(
            store, project_id, _spec_targets(job_type, spec, request.fan_out_jobs)
        )
        _enforce_export_release(job_type, spec, request.fan_out_jobs)
        _enforce_spec_save(job_type, spec, request.fan_out_jobs)
        _enforce_own_site_venue(
            job_type, spec, request.fan_out_jobs, getattr(store, "site_name", "")
        )
        _refuse_plan_key(request.idempotency_key)

        create_method = (
            store.create_fan_out_graph if request.fan_out_jobs else store.create_job
        )
        create_kwargs = {
            "project_id": project_id,
            "user_id": user_id,
            "priority": request.priority,
            "max_attempts": request.max_attempts,
            "restart_policy": restart_policy,
            "ttl_seconds": request.ttl_seconds,
        }
        if request.fan_out_jobs:
            job_id = _create_fan_out_job(store, request, job_type, spec, create_kwargs)
            return JobCreateResponse(
                job_id=job_id,
                status="running",
                message="Fan-out parent and child jobs created",
            )

        job_id = create_method(
            job_type=job_type,
            spec=spec,
            idempotency_key=request.idempotency_key,
            **create_kwargs,
        )
        _autopin_catalog(store, project_id, job_id)

        # Optionally enqueue immediately
        if request.enqueue_immediately:
            store.enqueue_job(job_id)
            return JobCreateResponse(
                job_id=job_id,
                status="queued",
                message="Job created and queued for scheduling",
            )
        else:
            return JobCreateResponse(
                job_id=job_id,
                status="planned",
                message="Job created (not yet queued)",
            )

    except DuplicateJobError as e:
        # Return existing job ID with 409 Conflict
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "Job with this idempotency key already exists",
                "existing_job_id": e.existing_job_id,
            },
        ) from e


def _autopin_catalog(store: JobStore, project_id: str, job_id: str) -> None:
    """D-43 auto-pin: when a project has exactly ONE active scientific
    catalog, every new durable job is pinned onto it (kind=job, ref=job_id).

    Zero catalogs → nothing to associate against; several → the choice is
    ambiguous and never silently guessed (pin by hand with `r4 catalog pin`).
    Best-effort: a store hiccup never blocks job submission.
    """
    try:
        from umrs.scientific_catalogs.store import ScientificCatalogStore

        with store._get_conn() as conn:
            catalogs = ScientificCatalogStore(conn).list(project_id=project_id)
            if len(catalogs) != 1:
                return
            ScientificCatalogStore(conn).add_pin(
                catalogs[0]["catalog_id"], kind="job", ref=job_id
            )
    except Exception as exc:  # noqa: BLE001 — pin is best-effort, never a gate
        logger.warning("catalog autopin skipped for job %s: %s", job_id, exc)


def _create_fan_out_job(
    store: JobStore,
    request: JobCreateRequest,
    job_type: JobType,
    spec: dict[str, Any],
    create_kwargs: dict[str, Any],
) -> str:
    """Create fan-out parent+children graph; map store errors to 422."""
    try:
        return store.create_fan_out_graph(
            parent_job_type=job_type,
            parent_spec=spec,
            children=request.fan_out_jobs,
            **create_kwargs,
        )
    except (KeyError, ValueError) as exc:
        raise_typed(PlatformError.jobs("unprocessable", str(exc)), cause=exc)


def _parse_status_filter(status_filter: str | None) -> JobStatus | None:
    """Parse and validate a job status filter value."""
    if not status_filter:
        return None
    try:
        return JobStatus(status_filter)
    except ValueError:
        raise_typed(
            PlatformError.jobs("bad_request", f"Invalid status: {status_filter}")
        )


# #216: job types accepted by JobType enum but with no dispatch backend on the
# REST/scheduler path. Remove entries as backends land.
_UNDISPATCHABLE_JOB_TYPES = {
    JobType.PIPELINE_RUN,
    # ADR-047 wave: executor classes that have no shipped backend YET.
    # BATCH_INFER graduated 2026-09-12 (c5061d43).
    # MODEL_EVAL graduated 2026-09-12 (this wave).
    JobType.FINE_TUNE,
    # U3 S4a (D6): the companion worker surface is retired; the value stays
    # reserved for its one historical row and is never dispatched again.
    JobType.COMPANION_WORKER,
    # SESSION_GC: dispatchable, admin-only at submission (it archives every
    # project's sessions: job_tracking_handler.ADMIN_ONLY_JOB_TYPES, enforced by
    # _enforce_spec_resources for the parent and every fan-out child; review
    # 2026-10-23). Not in this set.
    # D-44 domain benchmark GRADUATED 2026-09-23: the executor
    # (DomainBenchmarkBackend, node-existence scoring) + the suite format
    # (spec.benchmark: [{question, expected_node_ids}]) landed — removed
    # from this set like BATCH_INFER/MODEL_EVAL before it.
}


def _enforce_dispatchable_job_type(
    job_type: JobType, db_pool: Any = None, extension_context: Any = None
) -> None:
    """Reject unimplemented/unavailable lanes before durable rows exist.

    An unregistered extension is a client/deployment mismatch (400).  A
    registered lane that is disabled or cannot construct is retryable (503).
    The successful build enters the same pool/context cache dispatch uses.
    """
    from ..jobs.extension_job_types import build_job_type_lane, registered_job_type
    from ..jobs.lanes import ExtensionJobUnavailableError, is_extension_job_type

    if is_extension_job_type(job_type):
        registered = registered_job_type(job_type.value, extension_context)
        if registered is None:
            raise_typed(
                PlatformError.jobs(
                    "bad_request",
                    f"job_type {job_type.value!r}: extension_not_enabled "
                    "(lane not implemented on this deployment)",
                )
            )
        try:
            build_job_type_lane(job_type.value, db_pool, ctx=extension_context)
        except ExtensionJobUnavailableError as exc:
            raise_typed(
                PlatformError.jobs(
                    "unavailable",
                    f"job_type {job_type.value!r}: extension_not_enabled; "
                    "the registered lane is not currently constructible",
                ),
                cause=exc,
            )
    if job_type in _UNDISPATCHABLE_JOB_TYPES:
        raise_typed(
            PlatformError.jobs(
                "bad_request",
                (
                    f"job_type '{job_type.value}' is not implemented on this "
                    "deployment (no durable dispatch backend). Remove from "
                    "_UNDISPATCHABLE_JOB_TYPES in api/jobs.py when the backend lands."
                ),
            )
        )


def _enforce_dispatchable_targets(
    job_type: JobType,
    spec: dict[str, Any],
    fan_out_jobs: list[dict[str, Any]] | None,
    db_pool: Any,
) -> None:
    """Apply admission to a parent and every child before any row is created."""
    for target_type, _target_spec in _spec_targets(job_type, spec, fan_out_jobs):
        _enforce_dispatchable_job_type(target_type, db_pool)


def _enforce_client_job_types(
    job_type: JobType, fan_out_jobs: list[dict[str, Any]] | None
) -> None:
    """``workflow_run`` jobs only come from the server's own trigger path,
    which resolves the workflow for the caller (ADR-074 D-8); a client-built
    spec picked another owner's workflow and a live run's execution_id."""
    from ..server.job_tracking_handler import WORKFLOW_RUN_SERVER_ONLY

    children = [
        str((child or {}).get("job_type") or "") for child in fan_out_jobs or []
    ]
    if job_type == JobType.WORKFLOW_RUN or JobType.WORKFLOW_RUN.value in children:
        raise_typed(PlatformError.jobs("bad_request", WORKFLOW_RUN_SERVER_ONLY))


def _enforce_hpc_user_work(
    job_type: JobType,
    spec: dict[str, Any],
    caller: tuple[str, str | None],
    fan_out_jobs: list[dict[str, Any]] | None,
) -> None:
    """Typed 403 ``hpcaccess.*`` for user work on the site's login (an
    ``hpc_script``, a ``fine_tune``, or a ``research_loop_job`` on a
    ``cluster:`` venue; parent or fan-out child) the site does not admit
    (ADR-112 A.3.2/A.3.3).

    *caller* is ``(user_id, verified project)``: the project is the
    gateway-verified header, never the body's claim, so an identity-less
    mvp caller is refused unless an admin. The admin bit is the user record,
    the same source the durable submit reads (one admin source)."""
    from ..orchestrator.hpc_identity import platform_error
    from ..shared.hpc_user_work_access import is_user_work_job, user_work_refusal

    targets = _spec_targets(job_type, spec, fan_out_jobs)
    if not any(is_user_work_job(kind, body) for kind, body in targets):
        return

    user_id, project_id = caller
    refused = user_work_refusal(user_id=user_id, project_id=project_id)
    if refused is not None:
        raise_typed(platform_error(refused))


def _refuse_rerun(
    request: Request, caller: CallerIdentity, store: JobStore, job: Job
) -> None:
    """The checks of a first start, for *job* and all that its retry can run."""
    from ..orchestrator.hpc_identity import platform_error
    from ..server.hpc_user_work import job_user_work_refusal

    jobs = rerun_jobs(store, job)
    refuse_unplanned(store, job.project_id, [(j.job_type, j.spec) for j in jobs])
    for one in {_start_key(j): j for j in jobs}.values():  # a batch is many alike
        _refuse_unscoped_rerun(request, caller, one)
        refused = job_user_work_refusal(one)
        if refused is not None:
            raise_typed(platform_error(refused))


def _start_key(job: Job) -> tuple[Any, ...]:
    """What the checks of :func:`_refuse_rerun` read of *job*."""
    names = ("workflow_name", "source_path", "workflow_version", "venue")
    read = [str(job.spec.get(name) or "") for name in names]
    verified = str(job.spec.get("verified_project_id") or "")
    return (job.job_type, job.user_id, job.project_id, verified, *read)


def _refuse_unscoped_rerun(request: Request, caller: CallerIdentity, job: Job) -> None:
    """A work level's request needs its ``workflow:<name>`` grant, as trigger."""
    from .scope_tokens import require_grant, scope_of

    if job.job_type != JobType.WORKFLOW_RUN:
        return
    claims = scope_of(request, user=caller.user_id or "", project=job.project_id)
    require_grant(claims, f"workflow:{job.spec.get('workflow_name')}")


# Data releases a knowledge export carries only through POST /knowledge/export,
# which gates them on the verified caller (owner, data class, licence) and
# audits them; a raw spec here skipped both (review chunk-data-2, 2026-10-10).
_EXPORT_RELEASE_FIELDS = ("chunk_text", "include_raw")


def _enforce_export_release(
    job_type: JobType, spec: dict[str, Any], fan_out_jobs: list[dict[str, Any]] | None
) -> None:
    """Refuse a knowledge_export spec (or fan-out child) asking for chunk
    text or raw bytes: those go through POST /knowledge/export only."""
    specs = [
        target_spec
        for target_type, target_spec in _spec_targets(job_type, spec, fan_out_jobs)
        if target_type == JobType.KNOWLEDGE_EXPORT
    ]
    asked = sorted({f for s in specs for f in _EXPORT_RELEASE_FIELDS if s.get(f)})
    if asked:
        raise_typed(
            PlatformError.jobs(
                "bad_request",
                f"knowledge_export with {', '.join(asked)} is submitted through "
                "POST /knowledge/export, which gates and audits the release",
            )
        )


def _enforce_spec_save(
    job_type: JobType, spec: dict[str, Any], fan_out_jobs: list[dict[str, Any]] | None
) -> None:
    """400 for a knowledge_ingest / knowledge_understand spec (parent or
    fan-out child) carrying a /save's tier fields or a ``session_turns``
    source: only POST /umrs/k2/ingest builds a save (shared with the ZMQ
    submit, ``job_tracking_handler.spec_save_refusal``; review of K1 part B,
    2026-10-24)."""
    from ..server.job_tracking_handler import spec_save_refusal

    for target_type, target_spec in _spec_targets(job_type, spec, fan_out_jobs):
        refusal = spec_save_refusal(target_type, target_spec)
        if refusal:
            raise_typed(PlatformError.jobs("bad_request", refusal))


def _stamp_origin_actors(
    job_type: JobType,
    spec: dict[str, Any],
    fan_out_jobs: list[dict[str, Any]] | None,
    actor: str,
) -> None:
    """``job_tracking_handler.stamp_origin_actor`` on the parent's spec and on
    every fan-out child's (ADR-118 D-7), after ``strip_commit_stamps``: what
    only a plan commit writes (the approver, the commit's seal) never comes
    from a request body (ADR-139 D-6). A child's spec must be an object: the
    store also turned a list of pairs into one, past every spec check."""
    from ..server.job_tracking_handler import stamp_origin_actor, strip_commit_stamps

    strip_commit_stamps(spec)
    stamp_origin_actor(job_type, spec, actor)
    for child in fan_out_jobs or []:
        child["spec"] = child.get("spec") or {}
        if not isinstance(child["spec"], dict):
            raise_typed(
                PlatformError.jobs("bad_request", "a fan-out child's spec is an object")
            )
        strip_commit_stamps(child["spec"])
        stamp_origin_actor(str(child.get("job_type") or ""), child["spec"], actor)


def _refuse_plan_key(idempotency_key: str | None) -> None:
    """A direct create may not key its job like a plan id: the later commit
    of that plan would adopt the row and queue it (ADR-139 D-6). Fan-out
    children carry no key of their own; the store computes theirs."""
    from ..server.job_tracking_handler import PLAN_KEY_REFUSAL, is_plan_key

    if is_plan_key(idempotency_key):
        raise_typed(PlatformError.jobs("bad_request", PLAN_KEY_REFUSAL))


def _enforce_own_site_venue(
    job_type: JobType,
    spec: dict[str, Any],
    fan_out_jobs: list[dict[str, Any]] | None,
    site_name: str,
) -> None:
    """403 ``cross_site_venue_refused`` for a spec (parent or any fan-out
    child) whose ``venue`` names another site (S1a, Y-1): ``JobSpec`` keeps
    extra fields, and a ``cluster:<other site>`` row in the shared jobs table
    is claimed and run by that site's server without its own gateway or user
    gate. Allowed: empty, ``frontend``, this site's name and
    ``cluster:<this site>``; no site name configured, nothing is refused."""
    for _target_type, target_spec in _spec_targets(job_type, spec, fan_out_jobs):
        venue = target_spec.get("venue") if isinstance(target_spec, dict) else None
        refusal = cross_site_venue_refusal(venue, site_name)
        _deny_unless(refusal is None, refusal or "")


def _enforce_own_site_row(job: Job, store: Any) -> None:
    """409 ``cross_site_venue_refused`` when retry/reproduce would requeue a
    row another site claims (multi-HPC review, 2026-10-24): the requeued row
    is run by that site's server without its own gateway being asked. Rows
    with no venue (shared) and this site's own rows stay retryable; with no
    site name configured nothing changes. Route the retry through the
    gateway of the row's site (``r4 hpc retry`` does)."""
    own = str(getattr(store, "site_name", "") or "")
    venue = str(getattr(job, "venue", "") or "")
    if own and venue and venue != own:
        raise_typed(
            PlatformError.jobs(
                "conflict",
                f"cross_site_venue_refused: job {job.job_id} runs at {venue!r}, "
                f"not this site ({own!r}); retry it through that site's gateway",
            )
        )


def _parse_job_type_filter(job_type: str | None) -> JobType | None:
    """Parse and validate a job type filter value."""
    if not job_type:
        return None
    try:
        return JobType(job_type)
    except ValueError:
        raise_typed(PlatformError.jobs("bad_request", f"Invalid job_type: {job_type}"))


#: ``fields=`` names on ``job_list`` (every ``JobResponse`` key but the
#: detail-only ``attempts`` and ``cancel_state``, which is read from the
#: attempts); ``job_id`` is always kept.
JOB_LIST_FIELDS = frozenset(JobResponse.model_fields) - {"attempts", "cancel_state"}
_JOB_LIST_KEY_FIELDS = ("job_id",)


def _job_list_filters(
    caller: CallerIdentity,
    project_id: str | None,
    parsed_status: JobStatus | None,
    parsed_type: JobType | None,
) -> JobReadFilters:
    """The effective filters: the scope comes from the verified caller.

    project_id defaults to the caller's project when not explicitly given,
    so that callers who accidentally pass an admin flag (or are behind a
    misconfigured proxy) never see jobs from unrelated projects. The
    gateway sends "caller_project_id" as a query param, not "project_id",
    so an admin caller would otherwise see ALL jobs across ALL projects.
    Non-admin callers cannot override project_id and see only their own
    jobs: the owner filter goes into the query (applied after LIMIT it
    paged over the whole project, so colleagues' newer jobs hid the
    caller's own; 2026-10-21: limit=3 -> 0 of alice's 2 jobs).
    """
    if project_id is None or not caller.is_admin:
        project_id = caller.project_id
    return JobReadFilters(
        project_id=project_id,
        user_id=None if caller.is_admin else caller.user_id,
        status=parsed_status.value if parsed_status else None,
        job_type=parsed_type.value if parsed_type else None,
    )


def _job_list_scope(caller: CallerIdentity, filters: JobReadFilters) -> str:
    """The cursor binding: the caller and every effective filter (S6a)."""
    return scope_key(
        {
            "op": "job_list",
            "caller": caller.user_id,
            "caller_project": caller.project_id,
            "admin": "1" if caller.is_admin else "0",
            "project_id": filters.project_id,
            "user_id": filters.user_id,
            "status": filters.status,
            "job_type": filters.job_type,
        }
    )


def _job_list_bad_request(message: str, exc: Exception | None = None) -> NoReturn:
    raise_typed(PlatformError.jobs("bad_request", message), cause=exc)


def _job_list_after(
    cursor: str | None, offset: int, scope: Callable[[], str]
) -> JobKeysetPosition | None:
    """The keyset position of ``cursor`` (None without one); typed 400s."""
    if not cursor:
        return None
    if offset:
        _job_list_bad_request("cursor and offset cannot be combined")
    try:
        return position_from_fields(decode_cursor(cursor, scope()))
    except ValueError as exc:  # CursorError is a ValueError
        _job_list_bad_request(str(exc), exc)


def _job_list_fields(raw: str | None) -> tuple[str, ...] | None:
    if not raw:
        return None
    try:
        return parse_fields(raw, JOB_LIST_FIELDS, _JOB_LIST_KEY_FIELDS)
    except FieldsError as exc:
        _job_list_bad_request(str(exc), exc)


def _job_list_rows(
    store: JobStore,
    filters: JobReadFilters,
    after: JobKeysetPosition | None,
    page: tuple[int, int],
) -> list[Job]:
    """``limit + 1`` rows (the extra one says a next page exists).

    Without a cursor this stays ``store.list_jobs`` (same order since
    S6a: ``created_at DESC, job_id DESC``); with one, the keyset page.
    """
    limit, offset = page
    if after is not None:
        return store.list_jobs_page(filters, after=after, limit=limit + 1)
    return store.list_jobs(
        project_id=filters.project_id,
        status=JobStatus(filters.status) if filters.status else None,
        job_type=JobType(filters.job_type) if filters.job_type else None,
        limit=limit + 1,
        offset=offset,
        user_id=filters.user_id,
    )


def _job_list_next_cursor(
    rows: list[Job], limit: int, scope: Callable[[], str]
) -> str | None:
    if len(rows) <= limit:
        return None
    last = rows[limit - 1]
    position = JobKeysetPosition(created_at=last.created_at, job_id=last.job_id)
    return encode_cursor(position_to_fields(position), scope())


def _job_list_page_response(
    jobs: list[Job],
    page: tuple[int, int],
    fields: tuple[str, ...] | None,
    next_cursor: str | None,
) -> JobListResponse:
    limit, offset = page
    rows = [_job_to_response(j) for j in jobs]
    if fields is None:
        return JobListResponse(
            jobs=rows,
            total=len(rows),
            limit=limit,
            offset=offset,
            next_cursor=next_cursor,
        )
    items = [project(r.model_dump(mode="json"), fields) for r in rows]
    return JobListResponse(
        jobs=[],
        total=len(items),
        limit=limit,
        offset=offset,
        items=items,
        next_cursor=next_cursor,
    )


def _job_list_summary(
    store: JobStore, filters: JobReadFilters, page: tuple[int, int]
) -> JobListResponse:
    summary = ReadSummary(**fold_summary(store.summarize_jobs(filters)))
    limit, offset = page
    return JobListResponse(
        jobs=[], total=summary.total, limit=limit, offset=offset, summary=summary
    )


@router.get(
    "",
    operation_id="job_list",
    response_model=JobListResponse,
    summary="List jobs",
    description=(
        "List jobs with optional filters by project, status, and type, newest "
        "first. Read shaping (ADR-105 D-6): `fields=` returns only those "
        "columns in `items`; `next_cursor` is passed back as `cursor=` for the "
        "next page; `summary=true` returns counts by status and type instead "
        "of rows."
    ),
)
async def list_jobs(
    project_id: str | None = Query(None, description="Filter by project ID"),
    status_filter: str | None = Query(
        None, alias="status", description="Filter by status"
    ),
    job_type: str | None = Query(None, description="Filter by job type"),
    limit: int = Query(100, ge=1, le=1000, description="Max results to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    cursor: str | None = Query(
        None, description="next_cursor of the previous page (not with offset)"
    ),
    fields: str | None = Query(
        None, description="Comma-separated columns to return (job_id always kept)"
    ),
    summary: bool = Query(
        False, description="Counts by status and type instead of rows"
    ),
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> JobListResponse:
    """
    List jobs (U-732; read shaping ADR-105 D-6, S6a).

    Non-admin callers are restricted to their own jobs in their own
    project (``_job_list_filters``). A cursor carries a position only and
    is bound to the caller and the effective filters: it never widens the
    scope.
    """
    filters = _job_list_filters(
        caller,
        project_id,
        _parse_status_filter(status_filter),
        _parse_job_type_filter(job_type),
    )
    page = (limit, offset)
    if summary:
        return _job_list_summary(store, filters, page)
    scope = partial(_job_list_scope, caller, filters)  # only when a cursor is used
    after = _job_list_after(cursor, offset, scope)
    projection = _job_list_fields(fields)
    rows = _job_list_rows(store, filters, after, page)
    next_cursor = _job_list_next_cursor(rows, limit, scope)
    # Defence in depth: the query already pins a non-admin's owner.
    jobs = [j for j in rows[:limit] if caller.is_admin or j.user_id == caller.user_id]
    return _job_list_page_response(jobs, page, projection, next_cursor)


_events_unwired_logged = False


def _job_events_pool(request: Request) -> Any:
    """The umrs_db pool, or None (logged once) when this process has none."""
    global _events_unwired_logged
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None and not _events_unwired_logged:
        _events_unwired_logged = True
        logger.warning("GET /umrs/jobs/events: no umrs_db pool; answering empty")
    return pool


def _job_event_session_filter(kind_prefix: str, session_id: str | None) -> str | None:
    """Validate the read filters; the session id filter, or None."""
    if not kind_prefix.startswith(JOB_EVENT_KIND_PREFIX):
        raise_typed(
            PlatformError.jobs(
                "bad_request", f"kind_prefix must start with {JOB_EVENT_KIND_PREFIX!r}"
            )
        )
    if session_id is None:
        return None
    sid = valid_session_id(session_id)
    if sid is None:
        raise_typed(PlatformError.jobs("bad_request", "malformed session_id"))
    return sid


def _read_job_events(
    pool: Any, caller: CallerIdentity, query: dict[str, Any]
) -> tuple[list[dict[str, Any]], int]:
    """One cursor page (or, with ``tail``, the scope's newest id)."""
    from ..platform_notifications import NotificationStore

    scope = {
        "user_id": caller.user_id,
        "project_id": caller.project_id,
        "kind_prefix": query["kind_prefix"],
    }
    conn = pool.getconn()
    try:
        store = NotificationStore(conn)
        if query["tail"]:
            return [], store.max_id(**scope)
        rows = store.list_after(
            **scope,
            after=query["after"],
            session_id=query["session_id"],
            limit=query["limit"],
        )
        return rows, (int(rows[-1]["id"]) if rows else query["after"])
    finally:
        _end_read(conn)
        pool.putconn(conn)


def _end_read(conn: Any) -> None:
    """Close the read transaction before the connection goes back."""
    try:
        conn.rollback()
    except Exception:  # a dead connection is the pool's to replace
        logger.debug("job events: rollback after read failed", exc_info=True)


def _job_event(row: dict[str, Any]) -> JobEvent:
    return JobEvent(
        id=int(row["id"]),
        kind=str(row.get("kind") or ""),
        title=str(row.get("title") or ""),
        detail=dict(row.get("detail") or {}),
        created_at=row.get("created_at"),
        project_id=str(row.get("project_id") or ""),
    )


@router.get(
    "/events",
    operation_id="job_events",
    response_model=JobEventsResponse,
    summary="The caller's job-terminal events after a cursor",
    description=(
        "ADR-105 D-5: durable job.succeeded|failed|cancelled|lost events for "
        "the verified caller in the verified project, ascending by id. Pass the "
        "returned cursor as the next `after`; `tail=true` returns no events and "
        "the current newest id, so a new watcher starts at now."
    ),
)
async def job_events(
    request: Request,
    after: int = Query(0, ge=0, description="Return events with id > after"),
    limit: int = Query(50, ge=1, le=100, description="Max events to return"),
    session_id: str | None = Query(
        None, max_length=128, description="Only events of jobs this session started"
    ),
    kind_prefix: str = Query(
        JOB_EVENT_KIND_PREFIX, max_length=64, description="Kind prefix (job.*)"
    ),
    tail: bool = Query(False, description="Return the newest id, no events"),
    caller: CallerIdentity = Depends(get_caller_identity),
) -> JobEventsResponse:
    """Cursor read of the caller's own job events (never another user's).
    # auth: verified
    """
    sid = _job_event_session_filter(kind_prefix, session_id)
    pool = _job_events_pool(request)
    if pool is None:
        return JobEventsResponse(events=[], cursor=after)
    query = {
        "after": after,
        "limit": limit,
        "session_id": sid,
        "kind_prefix": kind_prefix,
        "tail": tail,
    }
    try:
        rows, cursor = await asyncio.to_thread(_read_job_events, pool, caller, query)
    except Exception as exc:  # noqa: BLE001 — a store fault is a typed 503
        logger.warning("job events read failed: %s", exc)
        raise_typed(
            PlatformError.jobs("unavailable", "Job events unavailable"), cause=exc
        )
    return JobEventsResponse(events=[_job_event(r) for r in rows], cursor=cursor)


@router.get(
    "/{job_id}",
    operation_id="job_status",
    response_model=JobResponse,
    summary="Get job details",
    description="Get detailed information about a job including all attempts.",
)
async def get_job(
    job_id: str,
    include_attempts: bool = Query(True, description="Include attempt history"),
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> JobResponse:
    """
    Get job details (U-733).

    Another user's job answers 404, like an unknown id.
    """
    try:
        job = store.get_job(job_id)
        _enforce_job_access(caller, job, action="read")

        response = _job_to_response(job)

        # A cancelled job's attempts are read also when they are not asked
        # for: its cancel record is in their metrics.
        attempts = None
        if include_attempts or job.status == JobStatus.CANCELLED:
            attempts = store.get_attempts_for_job(job_id)
            response.cancel_state = _job_cancel_state(job, attempts)
        if include_attempts:
            response.attempts = [_attempt_to_response(a) for a in attempts]

        return response

    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))


@router.get(
    "/{job_id}/manifest",
    summary="Get the latest execution manifest for a job",
    description=(
        "P7a: the execution manifest persisted at attempt completion "
        "(environment, code version, provenance). Commit attempt preferred."
    ),
)
async def get_job_manifest(
    job_id: str,
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Latest ExecutionManifest for one job (404 when none is persisted yet).
    # auth: verified
    """
    # auth: verified
    try:
        job = store.get_job(job_id)
    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
    _enforce_job_access(caller, job, action="read")
    manifest = store.get_latest_attempt_manifest(job_id)
    if manifest is None:
        raise_typed(
            PlatformError.jobs(
                "manifest_missing",
                f"No execution manifest persisted for job {job_id} yet "
                "(recorded at attempt completion)",
            )
        )
    return {"job_id": job_id, "manifest": manifest}


@router.get(
    "/{job_id}/manifests",
    summary="List per-attempt execution manifests for a job",
    description="P7a: manifests persisted per attempt (subset may be empty for older attempts).",
)
async def list_job_manifests(
    job_id: str,
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Per-attempt manifests for one job (older attempts pre-manifest = omitted).
    # auth: verified
    """
    try:
        job = store.get_job(job_id)
    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
    _enforce_job_access(caller, job, action="read")
    manifests = []
    for attempt in store.get_attempts_for_job(job_id):
        manifest = store.get_attempt_manifest(attempt.attempt_id)
        if manifest is not None:
            manifests.append({"attempt_id": attempt.attempt_id, "manifest": manifest})
    return {"job_id": job_id, "manifests": manifests, "count": len(manifests)}


@router.post(
    "/{job_id}/cancel",
    operation_id="job_cancel",
    response_model=JobActionResponse,
    summary="Cancel a job",
    description=(
        "Cancel a job and stop scheduling further attempts. A script job that "
        "runs on Slurm is cancelled there too; the message says when it may still "
        "run. Work on other backends is asked to stop; an endpoint is stopped "
        "with its own stop call. The answer means the cancel was requested: "
        "`cancel_state` says whether the scheduler confirmed the end."
    ),
)
async def cancel_job(
    job_id: str,
    request: Request = None,  # type: ignore[assignment]  # absent in direct calls
    reason: str = Query("user_cancelled", description="Cancellation reason"),
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> JobActionResponse:
    """
    Cancel a job (U-734).

    Another user's job answers 404, like an unknown id.
    The durable flip ALSO broadcasts to in-process listener classes (6b-3b):
    model-download backends interrupt mid-flight chunk loops — the loop's
    progress callback is where a cancel currently shakes open; for
    uninterruptible sub-passes (the HF single-snapshot opacity, named
    6b-3a) the interrupt lands at pass boundary, never silently dropped.
    A fan-out parent takes the children that have not ended with it, and
    each of them is broadcast. A script job is cancelled on Slurm as well,
    and the message says what Slurm answered.
    """
    try:
        job = store.get_job(job_id)
        _enforce_job_access(caller, job, action="cancel")

        from ..jobs.cancel_record import cancel_requester, least_advanced
        from ..jobs.hpc_script_cancel import stop_and_record
        from ..jobs.workflow_run import cancel_job_and_run

        # A workflow_run's run is cancelled too, also when the durable job had
        # ended (the 409 below); never after another store error (F2). Off
        # the event loop: a parent may take a thousand jobs with it.
        cancelled = await asyncio.to_thread(
            cancel_job_and_run, store, job, reason=reason
        )
        stopped = await asyncio.to_thread(
            stop_and_record,
            store,
            cancelled,
            requester=cancel_requester(
                caller.user_id, getattr(request, "headers", None), reason
            ),
        )
        return JobActionResponse(
            job_id=job_id,
            action="cancel",
            success=True,
            message=". ".join(
                filter(None, [f"Job cancelled: {reason}", stopped.note])
            ),
            cancel_state=least_advanced(r["state"] for r in stopped.records),
        )

    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
    except InvalidTransitionError as e:
        raise_typed(PlatformError.jobs("conflict", str(e)), cause=e)


def _drift_window(store: JobStore, job_id: str) -> dict[str, Any]:
    """Drift honesty (P7b): recorded vs current code version.

    Pinned when the prior attempt's manifest carries a code SHA (P7a);
    otherwise the drift window is declared undeclared, never hidden.
    """
    recorded: str = ""
    latest = store.get_latest_attempt_manifest(job_id)
    if latest:
        versions = latest.get("code_versions") or []
        if versions:
            recorded = str(versions[0].get("commit_sha") or "")
    from ..jobs.manifest import code_version_ref

    current = code_version_ref().get("commit_sha") or ""
    pinned = bool(recorded)
    return {
        "pinned": pinned,
        "same_code": (recorded == current) if pinned else None,
        "recorded_code_sha": recorded or None,
        "current_code_sha": current or None,
        "note": (
            ""
            if pinned
            else "prior attempt carries no recorded code version — drift window undeclared"
        ),
    }


# ---------------------------------------------------------------------------
# Attempt-scoped short-lived S3 credentials (WP-11, G-P5-3)
# ---------------------------------------------------------------------------


def _attempt_for_job(store: JobStore, job_id: str, attempt_id: str) -> Any:
    """Resolve one attempt belonging to the job (404 when absent)."""
    for attempt in store.get_attempts_for_job(job_id):
        if attempt.attempt_id == attempt_id:
            return attempt
    raise_typed(
        PlatformError.jobs(
            "attempt_not_found", f"Attempt not found on job {job_id}: {attempt_id}"
        )
    )


def _reject_user_jwt_for_attempt_credentials(
    authorization: str | None = Header(None),
) -> None:
    """Keep user JWTs away from the compute-only credential routes.

    The gateway authenticates venue/attempt credentials before forwarding the
    request. Those credentials are opaque bearer tokens (unlike a user's
    three-part JWT), so an opaque token remains on the existing compute path.
    Injected test callers and in-process callers have no bearer header and
    retain the route's normal job-access check.
    """
    if not authorization:
        return
    scheme, _, token = authorization.strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return
    parts = token.split(".")
    if len(parts) == 3 and all(parts):
        raise_typed(
            PlatformError.jobs(
                "forbidden",
                "Attempt credentials are available only to venue/attempt-token callers",
            )
        )


def _load_or_mint_credentials(
    store: JobStore, job_id: str, attempt_id: str, attempt_no: int
) -> dict[str, Any]:
    """Existing live record, else mint + persist a new one (idempotent)."""
    from ..jobs.attempt_credentials import (
        DEFAULT_ATTEMPT_TTL_SEC,
        AttemptCredentials,
        mint_attempt_credentials,
    )

    existing = store.get_attempt_credentials(attempt_id)
    if existing:
        record = AttemptCredentials.from_dict(existing)
        try:
            expires = datetime.fromisoformat(record.expires_at)
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) < expires:
                return record.to_dict()
        except ValueError:
            pass  # malformed expiry → re-mint
    record = mint_attempt_credentials(
        job_id, attempt_id, attempt_no, ttl_sec=DEFAULT_ATTEMPT_TTL_SEC
    )
    store.record_attempt_credentials(attempt_id, record.to_dict())
    return record.to_dict()


def _attempt_s3_config(project_id: str) -> Any:
    """Resolve the job project's store, refusing an unreadable binding."""
    from ..shared.storage.project_storage import (
        ProjectStorageUnavailable,
        project_s3_config,
    )
    from ..shared.storage.s3_config import get_s3_config

    try:
        bound = project_s3_config(project_id)
    except ProjectStorageUnavailable as exc:
        raise_typed(
            PlatformError.jobs("unavailable", "Project storage unavailable"),
            cause=exc,
        )
    return bound if bound is not None else get_s3_config()


@router.post(
    "/{job_id}/attempts/{attempt_id}/credentials",
    summary="Mint attempt-scoped S3 credentials (WP-11)",
    description=(
        "Attempt-keyed short-lived credential record: key-space scoped to "
        "jobs/<job_id>/attempt_<n>/, short TTL, auditable mint trail. No secret "
        "material is stored. Round 1 = scoped presign + mint trail; STS round 2."
    ),
)
async def mint_attempt_credentials_route(
    job_id: str,
    attempt_id: str,
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Mint (idempotent) the attempt's credential record.
    # auth: verified
    """
    try:
        job = store.get_job(job_id)
    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
    _enforce_job_access(caller, job, action="mint credentials")
    attempt = _attempt_for_job(store, job_id, attempt_id)
    record = _load_or_mint_credentials(store, job_id, attempt_id, attempt.attempt_no)
    return {"status": "minted", "credentials": record}


@router.post(
    "/{job_id}/attempts/{attempt_id}/credentials/sts",
    summary="Per-attempt STS credentials (WP-11 round 2)",
    description=(
        "Federates the attempt's minted credential record into real STS "
        "temporary credentials (MinIO AssumeRole, prefix-scoped inline "
        "policy, capped TTL 3600s). Fail-closed: an STS venue failure is a "
        "503, never an ambient-credential fallback. The token itself is never "
        "persisted or logged (round-1 mint record is the audit trail)."
    ),
    dependencies=[Depends(_reject_user_jwt_for_attempt_credentials)],
)
async def mint_attempt_sts_credentials(
    job_id: str,
    attempt_id: str,
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Mint real per-attempt identity via STS AssumeRole.
    # auth: verified
    """
    from ..jobs.attempt_credentials import AttemptCredentials
    from ..jobs.sts_federation import STSFederationError, assume_role_for_attempt

    try:
        job = store.get_job(job_id)
    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
    _enforce_job_access(caller, job, action="mint sts credentials")
    attempt = _attempt_for_job(store, job_id, attempt_id)

    raw = store.get_attempt_credentials(attempt_id)
    if not raw:
        raise_typed(
            PlatformError.presign(
                "not_minted",
                "No attempt credentials minted yet — POST .../credentials first",
            )
        )
    record = AttemptCredentials.from_dict(raw)

    config = _attempt_s3_config(job.project_id)
    try:
        creds = assume_role_for_attempt(
            record,
            bucket=config.bucket,
            endpoint_url=config.endpoint_url,
            access_key=config.access_key,
            secret_key=config.secret_key,
            role_arn=config.sts_role_arn,
        )
    except STSFederationError as exc:
        raise_typed(
            PlatformError.jobs("unavailable", f"STS federation unavailable: {exc}"),
            cause=exc,
        )

    # Re-mint the record with the capped STS TTL so downstream presign verbs
    # bound their URLs by the session lifetime (never wider).
    _ = attempt  # attempt_no already folded into the record; keep route pure
    return {
        "status": "federated",
        "scope_prefixes": list(record.scope_prefixes),
        "bucket": config.bucket,
        "endpoint_url": config.endpoint_url,
        "credentials": creds,
    }


class AttemptPresignBody(BaseModel):
    """Request for an attempt-scoped presigned URL."""

    key: str = Field(min_length=1, max_length=1024)
    method: str = Field(default="get", pattern="^(get|put)$")
    ttl_sec: int | None = None


@router.post(
    "/{job_id}/attempts/{attempt_id}/presign",
    summary="Attempt-scoped presigned URL (WP-11)",
    description=(
        "Presigns GET/PUT ONLY for keys under the attempt's recorded scope "
        "(403 outside). TTL is bounded by the minted credential TTL "
        "(default 900s — not the ambient one-hour flat TTL)."
    ),
    dependencies=[Depends(_reject_user_jwt_for_attempt_credentials)],
)
async def presign_for_attempt(
    job_id: str,
    attempt_id: str,
    body: AttemptPresignBody,
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Attempt-scoped presign; refuses outside the recorded prefix/expiry.
    # auth: verified
    """
    from ..jobs.attempt_credentials import AttemptCredentials, key_in_scope

    try:
        job = store.get_job(job_id)
    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
    _enforce_job_access(caller, job, action="presign")
    _attempt_for_job(store, job_id, attempt_id)

    raw = store.get_attempt_credentials(attempt_id)
    if not raw:
        raise_typed(
            PlatformError.presign(
                "not_minted",
                "No attempt credentials minted yet — POST .../credentials first",
            )
        )
    record = AttemptCredentials.from_dict(raw)
    key = body.key.lstrip("/")
    if not key_in_scope(key, record):
        raise_typed(
            PlatformError.presign(
                "out_of_scope", "key outside attempt scope or credentials expired"
            )
        )

    ttl = min(body.ttl_sec or record.ttl_sec, record.ttl_sec)
    config = _attempt_s3_config(job.project_id)
    client = config.get_client()
    from ..shared.storage.s3_presign import (
        generate_presigned_get,
        generate_presigned_put,
    )

    if body.method == "get":
        url = generate_presigned_get(client, config.bucket, key, ttl=ttl)
    else:
        url = generate_presigned_put(client, config.bucket, key, ttl=ttl)
    return {
        "url": url,
        "method": body.method,
        "expires_in_sec": ttl,
        "scope": list(record.scope_prefixes),
    }


def _reproduce_completed(store: JobStore, job_id: str) -> None:
    """Requeue a completed job under the same lock as an ordinary retry."""
    from ..jobs import fan_out

    with store._get_conn() as conn, store._advisory_lock(conn, job_id):
        refusal = fan_out.retry_family(conn, job_id, include_completed=True)
        if refusal:
            raise InvalidTransitionError(f"Cannot reproduce job {job_id} ({refusal})")
        conn.commit()


@router.post(
    "/{job_id}/reproduce",
    summary="Reproduce a job (executor-backed replay, P7b)",
    description=(
        "Executor-backed replay: requeues the job's spec so the durable runtime "
        "executes it again with the SAME inputs, and reports the drift window "
        "(recorded vs current code version) honestly."
    ),
)
async def reproduce_job(
    job_id: str,
    request: Request,
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Reproduce (replay) one job through the durable runtime (G-P7-2). It
    starts work, so the checks of a first start apply again: the project's plan
    policy, the work level's grant for a workflow, and HPC admission.
    # auth: verified
    """
    # auth: verified
    try:
        job = store.get_job(job_id)
    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
    _enforce_job_access(caller, job, action="reproduce")
    _enforce_own_site_row(job, store)
    _refuse_rerun(request, caller, store, job)
    drift = _drift_window(store, job_id)
    try:
        if getattr(job, "status", None) in (
            JobStatus.COMPLETED,
            JobStatus.ALL_COMPLETE,
        ):
            await asyncio.to_thread(_reproduce_completed, store, job_id)
        else:
            await asyncio.to_thread(store.retry_job, job_id)
    except InvalidTransitionError as exc:
        raise_typed(PlatformError.jobs("conflict", str(exc)), cause=exc)
    return {
        "job_id": job_id,
        "action": "reproduce",
        "success": True,
        "message": "job requeued; the durable runtime will execute it with the same spec",
        "drift": drift,
    }


@router.post(
    "/{job_id}/retry",
    operation_id="job_retry",
    response_model=JobActionResponse,
    summary="Retry a job",
    description="Force retry a failed or cancelled job. Admin operation.",
)
async def retry_job(
    job_id: str,
    caller: CallerIdentity = Depends(get_caller_identity),
    store: JobStore = Depends(get_job_store),
) -> JobActionResponse:
    """
    Retry a job (U-735).

    Admin-only operation - force requeues a failed/cancelled job.
    Returns 403 for non-admin callers.
    """
    if not caller.is_admin:
        raise_typed(PlatformError.jobs("forbidden", "Retry is an admin-only operation"))

    try:
        _enforce_own_site_row(store.get_job(job_id), store)
        await asyncio.to_thread(store.retry_job, job_id)
        return JobActionResponse(
            job_id=job_id,
            action="retry",
            success=True,
            message="Job requeued for retry",
        )

    except JobNotFoundError:
        raise_typed(PlatformError.jobs("not_found", f"Job not found: {job_id}"))
    except InvalidTransitionError as e:
        raise_typed(PlatformError.jobs("conflict", str(e)), cause=e)


# H-1 (2026-10-18): GET /stats was deleted. It took ?project_id with no
# identity, and GET /{job_id} (registered first) shadowed it, so it never
# ran; /umrs/jobs/stats is a job lookup that needs identity.


# ADR-105 D-10 (A105-S7): GET /{job_id}/receipt, a read-time join over the
# job's outputs, registry, a2l and knowledge rows (``job_receipt``).
from .job_receipt import register as _register_receipt_route

_register_receipt_route(router)
_register_plan_routes(router)
