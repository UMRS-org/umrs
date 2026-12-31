"""Plan -> commit for script jobs (ADR-105 D-4, gap row D-66).

``POST /umrs/jobs/plan`` resolves what an ``hpc_script`` job would use and
signs it; ``POST /umrs/jobs/commit`` verifies the signature, resolves and
checks again, and enqueues the job with the plan id as its idempotency key,
so a repeated commit starts one job. Nothing is stored in between. The
signature is the workflow plans' (:mod:`umrs.workflow_plans`) under a key of
its own: neither kind commits as the other.

A project with ``require_plan`` starts script jobs only by a commit
(:func:`refuse_unplanned`). Other projects keep ``POST /umrs/jobs`` as it is.
The same refusal covers a reproduce that would start a workflow run again:
a second start is new work, and new work needs a new plan (ADR-139 D-4).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from typing import Any, Literal, NamedTuple, NoReturn

from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..jobs.job_events import stamp_origin_session, valid_session_id
from ..jobs.models import Job, JobStatus, JobType, RestartPolicy
from ..jobs.store import DuplicateJobError, JobStore, JobStoreError
from ..knowledge.actors import AGENT_ACTOR, HUMAN_ACTOR
from ..server.job_tracking_handler import COMMIT_SEAL_KEY, planned_spec
from .request_headers import caller_actor, require_person, session_id_header
from .typed_errors import PlatformError, raise_typed
from .workflow_models import WorkflowPlanQuota

logger = logging.getLogger(__name__)

#: The key label of job plans (``workflow_plans.server_key``).
JOB_PLAN_KEY_LABEL = b"umrs-job-plan-v1"


class JobPlanSpec(BaseModel):
    """The script a job runs. Unknown fields are refused, never dropped."""

    script_path: str = Field(..., min_length=1, description="Path at the site")
    sbatch_args: list[str] = Field(
        default_factory=list, description="Arguments given to sbatch"
    )

    model_config = ConfigDict(extra="forbid")


class JobPlanRequest(BaseModel):
    """``POST /umrs/jobs/plan`` body."""

    job_type: Literal["hpc_script"] = Field(
        "hpc_script", description="The kind of job; only script jobs have plans"
    )
    spec: JobPlanSpec
    max_attempts: int = Field(
        1, ge=1, le=10, description="How often the script may run; all are quoted"
    )
    priority: int = Field(0, ge=-100, le=100)
    restart_policy: Literal["on_crash", "on_failure", "never"] = "on_crash"

    model_config = ConfigDict(extra="forbid")


class PlanApproval(BaseModel):
    """Evidence that a person approved one exact agent-originated plan.

    The approver is the verified request identity, never a body field.  No
    approval id or durable approval record is involved.
    """

    digest: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    expires_at: str = Field(..., min_length=1)
    scope: dict[str, Any] | None = None

    model_config = ConfigDict(extra="forbid")


class JobPlanResponse(BaseModel):
    """``POST /umrs/jobs/plan`` (operation ``job_plan``). Send ``signed`` and
    ``digest`` back unchanged to ``/umrs/jobs/commit`` before ``expires_at``.
    The plan covers the script's path and arguments, not its content."""

    status: str = Field(..., description="'ok'")
    plan_id: str = Field(
        ..., description="'plan-' + digest[:24]; the job's idempotency key"
    )
    digest: str = Field(
        ..., description="Server HMAC-SHA256 over the canonical `signed`"
    )
    expires_at: str = Field(..., description="UTC ISO-8601; commit refuses after it")
    signed: dict[str, Any] = Field(..., description="The exact dict the digest covers")
    job_type: str
    spec: JobPlanSpec
    site: str = Field(..., description="The site the script runs at")
    lane: str = Field(..., description="'hpc_script'")
    partition: str | None = Field(
        default=None,
        description="Slurm partition the arguments name; null = the script or Slurm decides",
    )
    account: str | None = Field(
        default=None,
        description="Slurm account the arguments name; null = the script or Slurm decides",
    )
    cpus: int | None = Field(
        ...,
        description=(
            "CPUs of one attempt: --cpus-per-task x --ntasks, at least one task "
            "per node; null = the arguments do not determine them"
        ),
    )
    gpus: int = Field(
        ...,
        description=(
            "GPUs of one attempt; every GPU of its nodes where the partition "
            "allocates whole nodes"
        ),
    )
    max_attempts: int = Field(..., description="How often the script may run")
    attempt_seconds: int = Field(
        ..., description="Wall bound of one attempt (--time; 0 = not named)"
    )
    max_wall_seconds: int = Field(..., description="attempt_seconds x max_attempts")
    max_gpu_hours: float = Field(
        ..., description="max_wall_seconds x gpus / 3600; signed, re-checked on commit"
    )
    estimate_complete: bool = Field(
        ...,
        description=(
            "Whether the arguments bound the GPU hours: they name --time, "
            "a --partition the site has a profile of, "
            "one GPU request with its count (--gpus=0 for none) and, on a "
            "partition that allocates whole nodes, --nodes. False: "
            "max_gpu_hours may be too low and an `auto` commit is refused. "
            "UMRS never reads the script's own #SBATCH lines"
        ),
    )
    quota: WorkflowPlanQuota
    auto_commit_max_gpu_hours: float | None = Field(
        default=None, description="The project's auto-commit threshold (null = none)"
    )
    require_plan: bool = Field(
        ..., description="Whether the project refuses script jobs without a plan"
    )
    auto_commit_allowed: bool = Field(
        ...,
        description="estimate_complete, threshold set and max_gpu_hours <= threshold",
    )


class JobCommitRequest(BaseModel):
    """``POST /umrs/jobs/commit`` body: a plan's ``signed`` and ``digest``."""

    signed: dict[str, Any] = Field(..., description="The plan's signed dict, unchanged")
    digest: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
        description="The plan's digest (64 lowercase hex characters)",
    )
    auto: bool = Field(
        False,
        description="True when no person approved this commit: the project's threshold decides",
    )
    approval: PlanApproval | None = Field(
        default=None,
        description="Human approval of this exact digest, expiry and scope (agent plans)",
    )

    @model_validator(mode="before")
    @classmethod
    def _no_body_approver(cls, value: Any) -> Any:
        if isinstance(value, dict) and any(
            key in value for key in ("approved_by", "approver")
        ):
            raise ValueError("approver identity comes from verified headers")
        return value


class JobCommitResponse(BaseModel):
    """``POST /umrs/jobs/commit`` (operation ``job_commit``)."""

    job_id: str
    status: str
    message: str
    plan_id: str
    existing_job: bool = Field(
        ..., description="True when this plan was already committed: that job"
    )


class PlanCaller(NamedTuple):
    """The verified project, user and request attribution of a plan or commit."""

    project_id: str
    user_id: str
    origin_actor: str = HUMAN_ACTOR
    origin_session_id: str | None = None


def _refuse(name: str, message: str) -> NoReturn:
    raise_typed(PlatformError.jobs(name, message))


# ── the project's policy ──────────────────────────────────────────────────


def _plan_policy(store: Any, project_id: str) -> Any:
    """The project's plan policy; an unreadable one is a typed 503."""
    from ..workflow_plans import PlanPolicyUnavailable, read_project_plan_policy

    try:
        return read_project_plan_policy(getattr(store, "db_pool", None), project_id)
    except PlanPolicyUnavailable as exc:  # a generic text; the log has the error
        raise_typed(PlatformError.jobs("policy_unavailable", str(exc)), cause=exc)


def refuse_unplanned(
    store: Any, project_id: str, targets: list[tuple[Any, Any]]
) -> None:
    """403 ``jobs.plan_required`` for a script job or a workflow run
    (*targets* are the job and its fan-out children) started without a plan
    where the project requires one. A workflow run reaches this only through
    a reproduce (clients cannot create one), and is refused for a person and
    an agent alike: a second start is new work (ADR-139 D-4). Other kinds
    have no plan, so the policy does not reach them."""
    message = _unplanned_message(project_id, targets)
    if message and _plan_policy(store, project_id).require_plan:
        _refuse("plan_required", message)


def _unplanned_message(project_id: str, targets: list[tuple[Any, Any]]) -> str:
    """What to do instead of the unplanned start; empty when no target is of
    a kind that has plans. The text names the plan route of the kind found,
    so a refused reproduce of a run does not point at the script routes."""
    if any(kind == JobType.HPC_SCRIPT for kind, _spec in targets):
        return (
            f"project '{project_id}' requires a plan for script jobs: use POST "
            "/umrs/jobs/plan then POST /umrs/jobs/commit"
        )
    runs = [spec for kind, spec in targets if kind == JobType.WORKFLOW_RUN]
    if not runs:
        return ""
    name = str((runs[0] or {}).get("workflow_name") or "{workflow_name}")
    return (
        f"project '{project_id}' requires a plan for workflow runs, and a "
        f"reproduce starts the run again without one: use POST "
        f"/umrs/workflows/{name}/plan then POST /umrs/workflows/{name}/commit"
    )


def _siblings(store: Any, job: Job) -> list[str]:
    """The children of *job*'s fan-out parent, itself included; none when it
    has no parent. A submitted spec may name any parent, so the parent's own
    list decides, as in ``fan_out.lock_family``."""
    block = (job.spec or {}).get("_fan_out")
    parent_id = str(block.get("parent_job_id")) if isinstance(block, dict) else ""
    parent = store.get_jobs_batch([parent_id]).get(parent_id) if parent_id else None
    if parent is None or job.job_id not in parent.fan_out_child_job_ids:
        return []
    return list(parent.fan_out_child_job_ids)


def rerun_jobs(store: Any, job: Job) -> list[Job]:
    """*job* and all that its retry can run."""
    return [job, *_rerun_children(store, job)]


def _rerun_children(store: Any, job: Job) -> list[Job]:
    """The fan-out children that a retry of *job* can run: a parent's, or
    those that wait for the child *job*. One that completed never runs again."""
    from ..jobs.fan_out import retry_reach

    reached = job.fan_out_child_job_ids
    family = reached or _siblings(store, job)
    if not family:
        return []
    children = store.get_jobs_batch(family)
    if not reached:
        rows = {i: {"fan_out": c.spec.get("_fan_out")} for i, c in children.items()}
        reached = retry_reach(rows, job.job_id)
    done = (JobStatus.COMPLETED, JobStatus.ALL_COMPLETE)
    found = [children[i] for i in reached if i in children]
    return [child for child in found if child.status not in done]


def _refuse_auto(policy: Any, fields: dict[str, Any]) -> None:
    """Fail closed: an ``auto`` commit needs a threshold and a bounded quote
    within it."""
    hours = fields["max_gpu_hours"]
    if not fields["estimate_complete"]:
        why = (
            "the sbatch arguments do not bound its GPU hours (name --time, "
            "a --partition the site has a profile of, "
            "one GPU request with its count, --gpus=0 for none, and --nodes on "
            "a partition that allocates whole nodes)"
        )
    elif policy.auto_commit_max_gpu_hours is None:
        why = "the project has no auto-commit threshold"
    elif not policy.auto_commit_allows(hours):
        limit = policy.auto_commit_max_gpu_hours
        why = f"its max_gpu_hours is {hours:g}, the project's threshold {limit:g}"
    else:
        return
    _refuse("auto_commit_refused", f"auto commit refused: {why}")


# ── resolution and checks, the same for plan and commit ───────────────────


def _checked_spec(request: JobPlanRequest) -> dict[str, Any]:
    from ..jobs.hpc_script import validate_hpc_script_spec

    try:
        return validate_hpc_script_spec(request.spec.model_dump())
    except ValueError as exc:
        raise_typed(PlatformError.jobs("bad_request", str(exc)), cause=exc)


def _quote(args: list[str], attempts: int) -> dict[str, Any]:
    from ..jobs.script_quote import quote_script

    try:
        return quote_script(args, attempts)
    except (OverflowError, ValueError) as exc:  # a number too long to compute
        message = "sbatch_args name an amount that cannot be counted"
        raise_typed(PlatformError.jobs("bad_request", message), cause=exc)


def _user_work_site(caller: PlanCaller) -> str:
    """This site's name once it admits the caller's script (typed 403
    ``hpcaccess.*``): the rule of ``POST /umrs/jobs`` and of the submit."""
    from ..orchestrator.hpc_identity import HpcAccessRefused, platform_error
    from ..shared.hpc_user_work_access import resolve_user_work

    try:
        identity = resolve_user_work(
            user_id=caller.user_id, project_id=caller.project_id
        )
    except HpcAccessRefused as refused:
        raise_typed(platform_error(refused), cause=refused)
    return str(identity.site)


def _resolve(request: JobPlanRequest, caller: PlanCaller) -> dict[str, Any]:
    """Everything a plan signs but its expiry."""
    spec = _checked_spec(request)
    return {
        "project_id": caller.project_id,
        "user_id": caller.user_id,
        "origin_actor": caller.origin_actor,
        "origin_session_id": caller.origin_session_id,
        "job_type": request.job_type,
        "spec": spec,
        "max_attempts": request.max_attempts,
        "priority": request.priority,
        "restart_policy": request.restart_policy,
        "site": _user_work_site(caller),
        "lane": request.job_type,
        **_quote(spec["sbatch_args"], request.max_attempts),
    }


def _refuse_over_budget(fields: dict[str, Any]) -> None:
    """The project's GPU-hour budget for all attempts together. It reserves
    nothing: the ledger's write before ``sbatch`` is the binding check."""
    from ..hpc_accounts.usage_ledger import (
        BudgetExceeded,
        check_budget,
        get_usage_ledger,
    )
    from ..jobs.hpc_ledger import script_estimate_complete

    try:
        check_budget(
            get_usage_ledger(),
            fields["project_id"],
            fields["gpus"] * fields["max_wall_seconds"],
            estimate_complete=script_estimate_complete(fields["spec"]["sbatch_args"]),
        )
    except BudgetExceeded as exc:
        raise_typed(PlatformError.hpcaccess("budget_exceeded", str(exc)), cause=exc)
    except Exception as exc:  # an unreadable ledger fails closed
        logger.warning("job plan: the usage ledger is unreadable", exc_info=True)
        message = "the project's GPU-hour budget cannot be read; try again"
        raise_typed(PlatformError.hpcaccess("ledger_unavailable", message), cause=exc)


# ── commit ────────────────────────────────────────────────────────────────


def _verified(body: JobCommitRequest, caller: PlanCaller) -> JobPlanRequest:
    """The request a plan was made from, once its digest, expiry, user and
    project hold. A plan from before attribution was signed remains valid only
    for its original session-less human caller."""
    from ..workflow_plans import plan_expired, verify_plan

    signed = body.signed
    if not verify_plan(signed, body.digest, JOB_PLAN_KEY_LABEL):
        _refuse("plan_invalid", "plan signature does not verify")
    if plan_expired(signed):
        _refuse(
            "plan_expired", f"plan expired at {signed.get('expires_at')}; plan again"
        )
    if body.approval is None or signed.get("origin_actor") != AGENT_ACTOR:
        _refuse_attribution_mismatch(signed, caller)
    else:
        # Approval changes who decides, never who owns or originates the job.
        if signed.get("user_id") != caller.user_id:
            _refuse("plan_mismatch", "the plan was made for another user")
        if signed.get("project_id") != caller.project_id:
            _refuse("plan_mismatch", "the plan was made for another project")
    return JobPlanRequest(**{k: signed[k] for k in JobPlanRequest.model_fields})


def _refuse_attribution_mismatch(signed: dict[str, Any], caller: PlanCaller) -> None:
    legacy_human = (
        caller.origin_actor == HUMAN_ACTOR
        and caller.origin_session_id is None
        and "origin_actor" not in signed
        and "origin_session_id" not in signed
    )
    for name, theirs in caller._asdict().items():
        if legacy_human and name in ("origin_actor", "origin_session_id"):
            continue
        if signed.get(name) != theirs:
            kind = name.removesuffix("_id")
            _refuse("plan_mismatch", f"the plan was made for another {kind}")


def _approval_scope(signed: dict[str, Any]) -> dict[str, Any] | None:
    scope = signed.get("scope")
    return scope if isinstance(scope, dict) and scope else None


def _approval_refuse(family: str, name: str, message: str) -> NoReturn:
    error_family = PlatformError.jobs if family == "jobs" else PlatformError.workflows
    raise_typed(error_family(name, message))


def _verify_approval_binding(
    signed: dict[str, Any], digest: str, approval: PlanApproval, family: str
) -> None:
    """The approval names this plan, not merely some plan by the same caller."""
    if approval.digest != digest:
        _approval_refuse(family, "plan_mismatch", "approval is for another plan digest")
    if approval.expires_at != signed.get("expires_at"):
        _approval_refuse(family, "plan_mismatch", "approval is for another plan expiry")
    if approval.scope != _approval_scope(signed):
        _approval_refuse(family, "plan_mismatch", "approval is for another plan scope")


def verify_plan_approval(
    signed: dict[str, Any],
    digest: str,
    approval: PlanApproval | None,
    *,
    auto: bool,
    http_request: Any,
    approver: str,
    family: str,
) -> str | None:
    """Verify the one human decision an agent plan needs, without storing it.

    The approver's name, or None when no person's approval is part of this
    commit: a person's own plan, or an ``auto`` commit of an agent's plan.
    The latter is not decided here (ADR-139 D-4, ADR-105 D-4): the caller
    has already compared the asker and session with the signed ones, because
    no approval is sent, and refuses it afterwards unless the project's
    auto-commit threshold admits the plan. ``auto`` says that no person
    approved, so an approval beside it is refused instead of being ignored.
    """
    if signed.get("origin_actor") != AGENT_ACTOR:
        return None
    if auto:
        if approval is not None:
            _approval_refuse(
                family,
                "auto_commit_refused",
                "an auto commit carries no approval: send one or the other",
            )
        return None
    if approval is None:
        _approval_refuse(
            family,
            "plan_required",
            "an agent plan needs a person's approval, or an auto commit within "
            "the project's auto-commit threshold",
        )
    # Neither an explicit agent actor nor a work-level scope is a person.
    error_family = PlatformError.jobs if family == "jobs" else PlatformError.workflows
    require_person(http_request, error_family, "approving an agent plan")
    _verify_approval_binding(signed, digest, approval, family)
    from ..workflow_plans import plan_expired

    if plan_expired({"expires_at": approval.expires_at}):
        _approval_refuse(family, "plan_expired", "the human approval has expired")
    if not approver.strip():
        _approval_refuse(family, "forbidden", "a verified human approver is required")
    return approver.strip()


def _refuse_stale(signed: dict[str, Any], fresh: dict[str, Any]) -> None:
    changed = [
        name
        for name, value in fresh.items()
        if signed.get(name, HUMAN_ACTOR if name == "origin_actor" else None) != value
    ]
    if changed:
        _refuse(
            "plan_stale",
            f"the plan no longer matches ({', '.join(changed)} changed); plan again",
        )


def _enqueue(store: JobStore, job_id: str) -> None:
    """Enqueue; a commit running at the same time may have done it."""
    try:
        store.enqueue_job(job_id)
    except JobStoreError as exc:
        if store.get_job(job_id).status != JobStatus.PLANNED:
            return
        raise_typed(
            PlatformError.jobs(
                "unavailable", f"job {job_id} is not queued yet; commit again"
            ),
            cause=exc,
        )


def _same_job(job: Job, fields: dict[str, Any]) -> bool:
    # Exactly the planned spec: a row that holds more than the plan signed
    # (made before plan ids were refused as a client's key) is not its job.
    return (
        job.job_type == JobType.HPC_SCRIPT
        and job.user_id == fields["user_id"]
        and planned_spec(job.spec or {}) == fields["spec"]
    )


def _answer(
    store: JobStore, job_id: str, plan_id: str, *, existing: bool
) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "status": store.get_job(job_id).status.value,
        "message": (
            "This plan was already committed; this is its job"
            if existing
            else "Job created and queued for scheduling"
        ),
        "plan_id": plan_id,
        "existing_job": existing,
    }


def _answer_existing(
    store: JobStore, job: Job, fields: dict[str, Any], plan_id: str
) -> dict[str, Any]:
    """The job an earlier commit made; one it left unqueued is queued now."""
    if not _same_job(job, fields):
        _refuse("conflict", "another job already uses this plan's id")
    if job.status == JobStatus.PLANNED:
        _enqueue(store, job.job_id)
    return _answer(store, job.job_id, plan_id, existing=True)


_COMMIT_SEAL_LABEL = b"umrs-job-commit-seal-v1"


def commit_seal(
    project_id: str, user_id: str, plan_id: str, spec: dict[str, Any]
) -> str:
    """The server's seal on a script job a plan commit started: an HMAC,
    under a key only the server holds, of the job's project, user and plan
    id, of the attribution the commit stamped on *spec* (actor, session,
    approver) and of a digest of the spec as the plan described it
    (``planned_spec``). The job receipt recomputes it from the stored row
    (ADR-139 D-6): a job created in another way cannot carry a valid one,
    whatever its body said and whenever it was stored, and a row whose
    attribution or planned spec was changed no longer matches."""
    from ..knowledge.actors import normalize_actor
    from ..workflow_plans import canonical_json, server_key

    origin = spec.get("origin")
    session = origin.get("session_id") if isinstance(origin, dict) else None
    planned = canonical_json(planned_spec(spec)).encode("utf-8")
    sealed = [
        project_id,
        user_id,
        plan_id,
        normalize_actor(spec.get("origin_actor")),
        str(session or ""),
        str(spec.get("approved_by") or ""),
        hashlib.sha256(planned).hexdigest(),
    ]
    body = canonical_json(sealed).encode("utf-8")
    return hmac.new(server_key(_COMMIT_SEAL_LABEL), body, hashlib.sha256).hexdigest()


def _start(
    store: JobStore,
    fields: dict[str, Any],
    plan_id: str,
    approved_by: str | None = None,
) -> dict[str, Any]:
    """Create and enqueue the job; a commit that lost the race answers the
    winner's job."""
    from .jobs import _autopin_catalog

    project_id = fields["project_id"]
    spec = dict(fields["spec"])
    # Direct script jobs keep their actor-independent idempotency key. A plan
    # already has its own signed key, so its verified actor can be retained.
    if fields["origin_actor"] == AGENT_ACTOR:
        spec["origin_actor"] = AGENT_ACTOR
    stamp_origin_session(spec, fields["origin_session_id"])
    if approved_by is not None:
        spec["approved_by"] = approved_by
    # Last, over the stamps above: the receipt's proof that a commit made this.
    spec[COMMIT_SEAL_KEY] = commit_seal(project_id, fields["user_id"], plan_id, spec)
    try:
        job_id = store.create_job(
            project_id=project_id,
            user_id=fields["user_id"],
            job_type=JobType.HPC_SCRIPT,
            spec=spec,
            idempotency_key=plan_id,
            priority=fields["priority"],
            max_attempts=fields["max_attempts"],
            restart_policy=RestartPolicy(fields["restart_policy"]),
        )
    except DuplicateJobError as exc:
        winner = store.get_job(exc.existing_job_id)
        return _answer_existing(store, winner, fields, plan_id)
    _autopin_catalog(store, project_id, job_id)
    _enqueue(store, job_id)
    return _answer(store, job_id, plan_id, existing=False)


# ── routes ────────────────────────────────────────────────────────────────


def _plan_caller(
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    origin_actor: str = Depends(caller_actor),
    origin_session_id: str | None = Depends(session_id_header),
) -> PlanCaller:
    """The gateway-verified caller; a body never names one."""
    from .jobs import _resolve_job_create_identity_primitive

    project_id, user_id, _admin = _resolve_job_create_identity_primitive(
        x_user_id,
        None,
        None,
        x_verified_project_id,
        x_verified_is_admin,
        x_verified_hmac,
    )
    return PlanCaller(
        project_id,
        user_id,
        origin_actor,
        valid_session_id(origin_session_id),
    )


def register(router: APIRouter) -> None:
    """Add both routes to ``api.jobs``' router, at that module's end (as
    ``job_receipt.register``, so neither module needs the other to load)."""
    from .jobs import get_job_store

    @router.post(
        "/plan",
        operation_id="job_plan",
        response_model=JobPlanResponse,
        summary="Plan a script job",
    )
    def plan_job(
        request: JobPlanRequest,
        caller: PlanCaller = Depends(_plan_caller),
        store: JobStore = Depends(get_job_store),
    ) -> dict[str, Any]:
        """Resolve and sign what a script job would use (ADR-105 D-4).
        Nothing is written. Commit before ``expires_at``.
        # auth: verified
        """
        from ..workflow_plans import expires_at_iso, plan_digest, plan_id_for
        from .workflows import _plan_quota

        fields = _resolve(request, caller)
        _refuse_over_budget(fields)
        policy = _plan_policy(store, caller.project_id)
        signed = {**fields, "expires_at": expires_at_iso(time.time())}
        digest = plan_digest(signed, JOB_PLAN_KEY_LABEL)
        within = policy.auto_commit_allows(fields["max_gpu_hours"])
        return {
            **signed,
            "status": "ok",
            "plan_id": plan_id_for(digest),
            "digest": digest,
            "signed": signed,
            "quota": _plan_quota(caller.user_id),
            "auto_commit_max_gpu_hours": policy.auto_commit_max_gpu_hours,
            "require_plan": policy.require_plan,
            "auto_commit_allowed": within and fields["estimate_complete"],
        }

    @router.post(
        "/commit",
        operation_id="job_commit",
        response_model=JobCommitResponse,
        summary="Start a planned script job",
    )
    def commit_job(
        request: JobCommitRequest,
        http_request: Request,
        caller: PlanCaller = Depends(_plan_caller),
        store: JobStore = Depends(get_job_store),
    ) -> dict[str, Any]:
        """Start the job a plan describes (ADR-105 D-4): verify the plan,
        resolve and check again, then enqueue with the plan id as the
        idempotency key. A second commit answers the job already started.
        # auth: verified
        """
        from ..workflow_plans import plan_id_for

        planned = _verified(request, caller)
        approved_by = verify_plan_approval(
            request.signed,
            request.digest,
            request.approval,
            auto=request.auto,
            http_request=http_request,
            approver=caller.user_id,
            family="jobs",
        )
        plan_id = plan_id_for(request.digest)
        job = store.get_job_by_idempotency_key(caller.project_id, plan_id)
        # Before the checks: a caller told to plan again would run it twice.
        # A job that was never queued has not run and passes them first.
        if job is not None and job.status != JobStatus.PLANNED:
            return _answer_existing(store, job, request.signed, plan_id)
        resolution_caller = caller
        if approved_by is not None:
            resolution_caller = caller._replace(
                origin_actor=str(request.signed["origin_actor"]),
                origin_session_id=request.signed.get("origin_session_id"),
            )
        fields = _resolve(planned, resolution_caller)
        _refuse_stale(request.signed, fields)
        if request.auto:
            _refuse_auto(_plan_policy(store, caller.project_id), fields)
        if job is not None:
            return _answer_existing(store, job, fields, plan_id)
        _refuse_over_budget(fields)
        return _start(store, fields, plan_id, approved_by)


__all__ = [
    "JOB_PLAN_KEY_LABEL",
    "commit_seal",
    "refuse_unplanned",
    "register",
    "rerun_jobs",
]
