"""Response models for the agent-exposed workflow routes (ADR-105 D-1).

"Type before expose": an operation enters the R4 agent-tool manifest only
with a request *and* a response model. These models describe the payloads
the six workflow routes (list, describe, trigger, execution status, results,
cancel) already return; they do not change them:

- ``extra="allow"`` keeps every key a handler returns, declared or not;
- every field a branch can leave out is optional with a default, and the
  routes set ``response_model_exclude_unset=True``, so a default is never
  added to a payload that did not carry the key;
- numeric fields are ``int | float`` (pydantic's smart union keeps an int an
  int), and free-form JSON stays ``Any`` / ``dict[str, Any]``.

Tightening a type here is a contract change, made with the r4 SDK in step.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

Number = int | float


class _OpenModel(BaseModel):
    """Base for payload models: undeclared keys pass through unchanged."""

    model_config = ConfigDict(extra="allow")


class WorkflowListResponse(_OpenModel):
    """``GET /umrs/workflows`` (operation ``workflow_list``)."""

    status: str = Field(..., description="'ok'")
    count: int | None = Field(default=None, description="Number of rows")
    workflows: list[dict[str, Any]] | None = Field(
        default=None, description="Catalog rows (own, shared, system)"
    )


class WorkflowDescribeResponse(_OpenModel):
    """``GET /umrs/workflows/{workflow_name}`` (operation ``workflow_describe``)."""

    status: str = Field(..., description="'ok'")
    contract_version: str | None = None
    workflow_name: str | None = None
    version: Any = None
    versions: list[str] | None = Field(
        default=None, description="Every registered version, highest first (ADR-113)"
    )
    source_sha256: str | None = Field(
        default=None, description="Digest of this version's files (ADR-113 D-2)"
    )
    description: Any = None
    scope: str | None = None
    user_id: Any = None
    parameter_schema: dict[str, Any] | None = Field(
        default=None,
        description="Free-form JSON Schema the trigger parameters must satisfy",
    )
    steps: list[Any] | None = None
    # Passed through from the uploaded workflow.json unvalidated: a malformed
    # upload ("triggers": {}) must not turn describe into a 500.
    requirements: Any = None
    triggers: Any = None


class WorkflowChunk(_OpenModel):
    """One run of a chunked selection (ADR-115 D-7)."""

    index: int = Field(..., description="0-based place in the selection")
    execution_id: str = Field(..., description="The chunk's own run")
    durable_job_id: str
    status: str
    items: int = Field(..., description="Objects this chunk takes")
    input_manifest_digest: str | None = Field(
        default=None, description="sha256 of this chunk's own input manifest"
    )


class WorkflowTriggerResponse(_OpenModel):
    """``POST /umrs/workflows/{workflow_name}/trigger`` (operation ``workflow_run``)."""

    status: str = Field(..., description="'ok'")
    action: str | None = None
    workflow_name: str | None = None
    workflow_version: str | None = Field(
        default=None, description="The version the run pinned (ADR-113 D-4)"
    )
    source_sha256: str | None = Field(
        default=None, description="Digest of the files the run pinned"
    )
    input_manifest_digest: str | None = Field(
        default=None,
        description=(
            "sha256 of the input manifest the run is pinned to (ADR-115 D-7); "
            "the manifest itself is params._input_manifest"
        ),
    )
    source_path: str | None = None
    steps: Number | None = Field(default=None, description="Declared step count")
    params: dict[str, Any] | None = None
    execution_id: str | None = None
    durable_job_id: str | None = None
    durable_job: dict[str, Any] | None = None
    message: str | None = None
    chunks: list[WorkflowChunk] | None = Field(
        default=None,
        description=(
            "The runs of a chunked selection (ADR-115 D-7); `execution_id` then "
            "names their parent. Absent for one run"
        ),
    )
    intent_id: str | None = Field(
        default=None,
        description="sha256 of the signed intent of a run under your own HPC account (ADR-112)",
    )
    grant_id: str | None = Field(
        default=None,
        description="The standing grant the run executes under (ADR-112 wave C)",
    )
    run_spec_id: str | None = Field(
        default=None,
        description="sha256 of the run spec the server composed under the grant",
    )


class ServingEndpoint(_OpenModel):
    """One endpoint a run's steps use (slice 5a), as the run may see it.

    ``hidden`` rows carry key, model, origin, visibility and steps only;
    ``shared`` rows add status and remaining time; ``full`` rows add the
    endpoint id and the run's keep / release facts."""

    key: str = Field(..., description="Stable row key: e1, e2, ... (plan order)")
    model: str | None = None
    variant: str | None = None
    origin: str | None = Field(
        default=None,
        description="started | reused | planned | refused | external | gone | unknown",
    )
    visibility: str | None = Field(default=None, description="full | shared | hidden")
    status: str | None = Field(default=None, description="Registry status, lowercase")
    job_id: str | None = Field(default=None, description="Endpoint id (full rows only)")
    keep: str | None = Field(default=None, description="run | window | service")
    keep_source: str | None = Field(
        default=None,
        description="policy | default | trigger | kept | service | other_run",
    )
    start: str | None = Field(
        default=None, description="at_trigger | after_gate | before_step"
    )
    lead_sec: int | None = None
    hard_deadline: bool | None = None
    serve_remaining_sec: int | None = Field(
        default=None, description="Hard-deadline rows once READY (server clock)"
    )
    serve_ceiling_at: str | None = None
    expires_in_sec: int | None = Field(
        default=None, description="Idle-TTL rows (server clock)"
    )
    release: str | None = Field(default=None, description="pending | releasing")
    error: str | None = Field(default=None, description="Cleaned, at most 160 chars")
    steps: list[str] | None = None


class StepServing(_OpenModel):
    """Where one serving step stands (slice 5a)."""

    endpoint: str | None = Field(default=None, description="ServingEndpoint.key")
    phase: str | None = Field(
        default=None,
        description=(
            "planned | deferred | waiting | routed | routing_error | gave_up | not_run"
        ),
    )
    wait: dict[str, Any] | None = Field(
        default=None, description="{status, since, gives_up_in_sec} while waiting"
    )
    start: str | None = None
    waits_for: list[str] | None = Field(
        default=None, description="Upstream gates not passed yet (deferred)"
    )
    model: str | None = None
    requires: list[str] | None = None


class WorkflowServing(_OpenModel):
    """``execution.serving`` v1: absent on older servers; ``unavailable``
    when the run record is not in memory; else endpoints and steps."""

    v: int = 1
    unavailable: str | None = Field(
        default=None, description="record_not_in_memory | error"
    )
    run_terminal: bool | None = None
    endpoints: list[ServingEndpoint] | None = None
    steps: dict[str, StepServing] | None = None


class WorkflowExecution(_OpenModel):
    """One execution row (registry record, or derived from the durable job)."""

    execution_id: str | None = None
    workflow_name: str | None = None
    workflow_version: str | None = None
    source_sha256: str | None = None
    input_manifest_digest: str | None = Field(
        default=None,
        description=(
            "sha256 of the input manifest the server froze for the run's "
            "selection (ADR-115 D-7); null when the run selected nothing"
        ),
    )
    user_id: str | None = None
    status: str | None = None
    submitted_at: Number | None = None
    started_at: Number | None = None
    finished_at: Number | None = None
    error: Any = None
    progress: Number | None = None
    params: dict[str, Any] | None = None
    steps: list[Any] | None = None
    artifacts: list[Any] | None = None
    durable_job_id: str | None = None
    durable_job: dict[str, Any] | None = None
    cancel_requested: bool | None = None
    cancel_state: str | None = Field(
        default=None,
        description=(
            "In the answer to a cancel and in the status of a run whose "
            "cancel was requested (ADR-139 D-5), what is known at answer "
            "time: cancel_requested (work of the run may still run), "
            "cancel_acknowledged (the scheduler accepted the cancel; the end "
            "is not confirmed) or cancelled (the scheduler reports the jobs "
            "cancelled, or none reached a scheduler). Absent from the status "
            "of a run that only its durable job still describes"
        ),
    )
    identity_provenance: str | None = None
    gates: dict[str, Any] | None = None
    chunks: list[WorkflowChunk] | None = Field(
        default=None,
        description=(
            "The runs of a chunked selection's parent; `progress` is the share "
            "that succeeded (status route only)"
        ),
    )
    serving: WorkflowServing | None = Field(
        default=None, description="The run's serving status (status routes only)"
    )


class WorkflowExecutionResponse(_OpenModel):
    """Execution status and cancel (``workflow_status``, ``workflow_cancel``)."""

    status: str = Field(..., description="'ok'")
    execution: WorkflowExecution | None = None


class WorkflowLogRecord(_OpenModel):
    """One workflow lifecycle or step event, matching ``WORKFLOW_LOGS``."""

    timestamp: str
    level: str
    source: str
    message: str


class WorkflowLogsResponse(_OpenModel):
    """Bounded diagnostic events for one visible workflow execution."""

    status: str = Field(..., description="'ok'")
    execution: dict[str, Any]
    logs: list[WorkflowLogRecord]
    count: int


class WorkflowResultsBody(_OpenModel):
    """Per-step and final outputs gathered so far."""

    steps: dict[str, Any] | None = None
    final: Any = None


class WorkflowResultsResponse(_OpenModel):
    """``GET …/executions/{execution_id}/results`` (operation ``workflow_results``)."""

    status: str = Field(..., description="'ok'")
    execution_id: str | None = None
    execution_status: str | None = None
    progress: Number | None = None
    error: Any = None
    workflow_version: str | None = None
    source_sha256: str | None = None
    results: WorkflowResultsBody | None = None
    artifacts: list[Any] | None = None
    durable_job_id: str | None = None
    durable_job: dict[str, Any] | None = None


# ── ADR-105 D-4: plan -> commit ────────────────────────────────────────────


class WorkflowPlanStep(_OpenModel):
    """One step as the plan resolved it."""

    name: str = Field(..., description="Step name")
    lane: str = Field(..., description="Executor lane the step runs on")
    gate: bool = Field(..., description="Manual-approval gate (runs no code)")
    gpu: bool = Field(..., description="Whether the step gets a GPU")
    gpus: int = Field(..., description="GPUs per attempt (0 without a GPU)")
    attempt_seconds: int = Field(
        ...,
        description="Wall bound of one attempt (the HPC --time, else the step timeout)",
    )
    attempts: int = Field(
        ...,
        description=(
            "1 + the step's max_retries. On an HPC lane each attempt is a new "
            "allocation: the bounds below and the project budget check count "
            "the step this many times"
        ),
    )
    max_wall_seconds: int = Field(..., description="attempt_seconds x attempts")
    topology: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The step's typed resources as resolved (ADR-139 D-3): node_count, "
            "gpus_per_node, ranks_per_node, cpus_per_task, launcher, parallelism "
            "and the calculated total_gpus and world_size; absent for a "
            "single-node request. Signed in `signed.step_topology`"
        ),
    )
    image: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The container image the step runs in (ADR-139 D-3): `ref`, the "
            "reference as resolved (the step's routing_hints.image, else the "
            "site's platform step image), and `digest`, what the site records "
            "for it by node architecture ({arch: {image_id, archive_sha256}}), "
            "null when it records none; absent for a step the server resolves "
            "no image for. Signed in `signed.step_images`: a commit resolves "
            "both again and is refused as stale when either differs. A step "
            "the run starts as a staged Slurm job under the service account "
            "runs only when the image its node loaded has the signed "
            "`image_id` for that node's architecture; with a null `digest` "
            "the image is bound by its reference only"
        ),
    )


class WorkflowPlanQuota(_OpenModel):
    """The caller's agent-unit budget (``api/agent_quota``); reported, not
    charged: a workflow run is not an agent unit."""

    active_units: int | None = Field(
        default=None, description="Live agent units now (null when unreadable)"
    )
    max_units: int = Field(..., description="Per-user ceiling (0 = uncapped)")


class WorkflowPlanResponse(_OpenModel):
    """``POST /umrs/workflows/{workflow_name}/plan`` (operation ``workflow_plan``).

    Nothing is stored: send ``signed`` and ``digest`` back unchanged to
    ``.../commit`` before ``expires_at``.
    """

    status: str = Field(..., description="'ok'")
    plan_id: str = Field(
        ..., description="'plan-' + digest[:24]; the run's idempotency key"
    )
    digest: str = Field(
        ..., description="Server HMAC-SHA256 over the canonical `signed`"
    )
    expires_at: str = Field(..., description="UTC ISO-8601; commit refuses after it")
    signed: dict[str, Any] = Field(..., description="The exact dict the digest covers")
    workflow_name: str
    version: Any = None
    input_manifest_digest: str | None = Field(
        default=None,
        description=(
            "sha256 of `input_manifest`, signed with the plan (ADR-115 D-7); "
            "null when the run selects nothing"
        ),
    )
    input_manifest: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The objects the run is pinned to, read by the server: "
            "{version, param, form, digest, items: [{bucket, key, etag, "
            "sha256, bytes}]}; a chunked selection adds `chunks`, how many "
            "consecutive items each of its runs takes"
        ),
    )
    steps: list[WorkflowPlanStep]
    lane: str = Field(
        ..., description="The run's lane (the uploaded-code lane when any)"
    )
    partition: str | None = Field(
        default=None, description="Slurm partition when a step runs on an HPC lane"
    )
    account: str | None = Field(
        default=None, description="Slurm account when a step runs on an HPC lane"
    )
    gpu_steps: int = Field(..., description="Steps that get a GPU")
    max_wall_seconds: int = Field(
        ...,
        description=(
            "Upper bound: the sum of every step's attempt bound x attempts, as "
            "if the steps ran one after another; queue wait and a crash "
            "re-dispatch of the whole run are not counted. A chunked selection: "
            "of all its runs together"
        ),
    )
    max_gpu_hours: float = Field(
        ...,
        description=(
            "Upper bound: sum over GPU steps of max_wall_seconds x gpus / 3600; "
            "signed, and re-checked on commit. A chunked selection: of all its "
            "runs together"
        ),
    )
    quota: WorkflowPlanQuota
    auto_commit_max_gpu_hours: float | None = Field(
        default=None, description="The project's auto-commit threshold (null = none)"
    )
    require_plan: bool = Field(
        ..., description="Whether the project refuses direct triggers"
    )
    auto_commit_allowed: bool = Field(
        ..., description="Threshold set and max_gpu_hours <= threshold"
    )
    requires_intent: bool = Field(
        default=False,
        description=(
            "The run executes under your own HPC account (ADR-112): it starts "
            "only from a signed intent (r4 workflow trigger --site), never "
            "from a commit"
        ),
    )
    grant_id: str | None = Field(
        default=None,
        description=(
            "The one standing grant of yours that covers this run (ADR-112 wave "
            "C), else null; a grant is not a per-run approval: plan and commit still apply"
        ),
    )


class WorkflowCommitResponse(WorkflowTriggerResponse):
    """``POST /umrs/workflows/{workflow_name}/commit`` (operation
    ``workflow_commit``): the trigger payload plus the plan it committed."""

    plan_id: str | None = None
    existing_run: bool | None = Field(
        default=None,
        description="True when this plan was already committed: the payload names that run",
    )


# ── ADR-141 slice 4: a typed native build (gate v6) ────────────────────────


class BuildPlanResponse(_OpenModel):
    """``POST /umrs/workflows/{workflow_name}/build/plan`` (operation
    ``workflow_build_plan``): a signed build plan; nothing was written."""

    status: str = Field(..., description="'ok'")
    plan_id: str = Field(..., description="The id the build job will carry")
    digest: str = Field(
        ..., description="The plan's digest; the build message signs it"
    )
    expires_at: str = Field(..., description="Propose and commit before this time")
    signed: dict[str, Any] = Field(
        ...,
        description="Send back unchanged to .../build/proposal and .../build/commit",
    )
    workflow_name: str | None = None
    version: str | None = None
    source_sha256: str | None = None
    site: str | None = None
    login: str | None = None
    account: str | None = None
    build: dict[str, Any] | None = Field(
        default=None, description="The typed build, every key of the build message"
    )
    resources: dict[str, Any] | None = Field(
        default=None, description="partition, cpus, mem, time as the build would ask"
    )
    record_digest: str | None = Field(
        default=None,
        description="The site capability record the build was checked against",
    )
    record_measured_at: str | None = None
    site_profile_sha256: str | None = None


class BuildProposalResponse(_OpenModel):
    """``.../build/proposal`` (operation ``workflow_build_proposal``): the
    build message a person signs; nothing ran."""

    build_b64: str = Field(..., description="base64 of the canonical build message")
    build_id: str = Field(..., description="sha256 of those bytes")
    site_profile_sha256: str
    summary: dict[str, Any] = Field(
        ..., description="Advisory: read the message itself"
    )
    registered_by: str = Field(..., description="Who registered this workflow version")
    registered_at: str = Field(..., description="When it was registered")


class BuildCommitResponse(_OpenModel):
    """``.../build/commit`` (operation ``workflow_build_commit``)."""

    status: str = Field(..., description="'ok'")
    job_id: str = Field(..., description="The build job; its receipt is the result")
    plan_id: str
    build_id: str
    run_id: str
    existing_build: bool = Field(
        ...,
        description="True when this plan was already committed: job_id names that job",
    )
