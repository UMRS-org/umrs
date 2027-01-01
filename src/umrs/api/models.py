"""
Model Registry REST API (U-811 ~ U-820).

Provides:
- GET /umrs/models - List models visible to user
- GET /umrs/models/system - List system models (U-817)
- GET /umrs/models/{model_id} - Get model details
- POST /umrs/models - Register a new model
- POST /umrs/models/stage - Request model download (creates job)
- POST /umrs/models/{model_id}/workflow - The workflow that runs a script model
- POST /umrs/models/{name}/download - Download to user space (U-818)
- DELETE /umrs/models/{model_id} - Delete model entry

Policy endpoints:
- GET /umrs/models/policies - List policies (U-819)
- POST /umrs/models/policies - Create policy (U-820)
- GET /umrs/models/policies/{policy_id} - Get policy
- PATCH /umrs/models/policies/{policy_id} - Update policy
- DELETE /umrs/models/policies/{policy_id} - Delete policy

See DEVELOPMENT_OBJECTIVES.md Section 1.9.2 for design details.
"""

import json
import logging
import math
import os
import shlex
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import psycopg2
from fastapi import APIRouter, Depends, Header, Query, status
from fastapi.concurrency import run_in_threadpool
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ..jobs.models import JobType, RestartPolicy
from ..jobs.store import DuplicateJobError, JobStore
from ..knowledge.access_scope import CallerScope, project_writable, writable_project_for
from ..model_registry.certification import CertificationResult
from ..model_registry.models import (
    MODEL_TYPE_VALUES,
    ModelCapabilities,
    ModelEntry,
    ModelPolicy,
    ModelRef,
    ModelRefType,
    ModelScope,
    ModelStatus,
    ModelType,
    ServingProfile,
)
from ..model_registry.script_contract import ModelScript, model_script_or_none
from ..model_registry.store import (
    AccessContext,
    DuplicateModelError,
    ModelNotFoundError,
    ModelStore,
    PathNotAllowedError,
    PermissionDeniedError,
)
from ..shared.config import get_resolved_model_staging_root
from ._scope_identity import get_caller_scope
from ._verified_headers import get_verified_memberships
from .jobs import get_job_store
from .model_workflow import UploadClaims, folder_pool, recorded_folder, upload_claims
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/models", tags=["models"])


# =============================================================================
# Dependency Injection
# =============================================================================

# Global model store instance (set during app startup)
_model_store: ModelStore | None = None


def set_model_store(store: ModelStore) -> None:
    """Set the global model store instance."""
    global _model_store
    _model_store = store


def get_model_store() -> ModelStore:
    """Get the global model store instance."""
    if _model_store is None:
        raise_typed(
            PlatformError.models("unavailable", "Model store not initialized"),
        )
    return _model_store


def get_optional_model_store() -> ModelStore | None:
    """Return the configured model store, if available."""
    return _model_store


# =============================================================================
# Request/Response Models
# =============================================================================


class ServingProfileRequest(BaseModel):
    """Serving configuration for vLLM/LiteLLM or BentoML vision."""

    serving_backend: str | None = Field(
        None, description="Serving backend: vllm or bentoml"
    )
    service_kind: str | None = Field(
        None, description="Service API kind: openai or bentoml_vision"
    )
    launch_profiles: list[str] = Field(
        default_factory=list, description="Mini-RiVault profiles to activate"
    )
    container_image: str | None = Field(
        None, description="Container image override for this service"
    )
    service_port: int | None = Field(
        None, ge=1, le=65535, description="External service port"
    )
    readiness_probe: str | None = Field(
        None,
        description="Readiness probe kind: models, chat, http, or a role probe",
    )
    readiness_path: str | None = Field(
        None, description="HTTP readiness path for non-OpenAI services"
    )
    invoke_base_path: str | None = Field(
        None, description="Base path for invoking the service"
    )

    tensor_parallel_size: int = Field(
        1, ge=1, le=8, description="Number of GPUs for tensor parallelism"
    )
    max_model_len: int | None = Field(None, description="Maximum context length")
    max_output_tokens: int | None = Field(
        None,
        ge=1,
        description=(
            "Default output-token budget published in /v1/models "
            "(max_output_tokens); unset = generation_config default"
        ),
    )
    gpu_memory_utilization: float = Field(
        0.9, ge=0.1, le=1.0, description="GPU memory fraction"
    )
    dtype: str = Field("auto", description="Data type: auto, float16, bfloat16")
    quantization: str | None = Field(None, description="Quantization: awq, gptq, None")
    served_model_name: str | None = Field(
        None, description="Override model name in API"
    )
    min_gpu_memory_gb: float | None = Field(
        None, description="Minimum GPU memory required"
    )
    recommended_gpu_count: int = Field(
        1, ge=1, description="Recommended number of GPUs"
    )
    vision_adapter: str | None = Field(
        None, description="Vision adapter name, e.g. sam3 or hmae"
    )
    vision_task: str | None = Field(None, description="Default vision task")
    output_format: str | None = Field(
        None, description="Default output envelope/artifact format"
    )
    co_located: bool | None = Field(
        None, description="Whether this profile expects vLLM co-location"
    )


class CapabilitiesRequest(BaseModel):
    """Model capability metadata."""

    supports_tool_calling: bool = Field(
        False, description="Whether the model supports tool/function calling"
    )
    supports_vision: bool = Field(
        False, description="Whether the model supports vision/image input"
    )
    supports_structured_output: bool = Field(
        False, description="Whether the model supports structured (JSON) output"
    )
    supports_reasoning: bool = Field(
        False, description="Whether the model supports thinking/reasoning output"
    )
    max_output_tokens: int | None = Field(None, description="Maximum output tokens")
    max_position_embeddings: int | None = Field(
        None, description="Maximum context length (positions)"
    )
    model_family: str | None = Field(
        None, description="Model family: qwen, llama, mistral, etc."
    )
    reasoning_effort_levels: list[str] | None = Field(
        None, description="Allowed reasoning_effort values for this model"
    )
    reasoning_effort_default: str | None = Field(
        None, description="Default reasoning_effort for this model"
    )


MODEL_TYPE_HELP = f"Type: {', '.join(MODEL_TYPE_VALUES)}"
SCRIPT_HELP = (
    "Required for type science, refused for every other type. The model is one "
    "Python script that runs in a workflow step: {file, input: {prefix}, "
    "output: {globs}, image, resources: {gpu_count, timeout_seconds}, "
    "parameters}. file is a path inside the model folder"
)
MODEL_REF_HELP = (
    "Only for type science, in place of storage_ref: the bucket folder with the "
    'script and the model files, {"type": "s3_ref", "bucket": "<bucket>", '
    '"key": "<folder>/"}. The caller must be allowed to read the bucket'
)
LOCAL_SHA256_HELP = (
    "Only with model_ref: the SHA-256 the client computed for each file of the "
    "local folder it sent there, by name in the folder. A recorded SHA-256 of "
    "a file that another person uploaded is then taken when it is the same; "
    "otherwise registration reads the file. The folder must then hold exactly "
    "these files with these SHA-256, or registration is refused"
)


class ModelCreateRequest(BaseModel):
    """Request to register a new model."""

    name: str = Field(
        ..., min_length=1, max_length=256, description="Model name (unique per scope)"
    )
    scope: str = Field(..., description="Scope: system, project, user")
    storage_ref: str | None = Field(
        None,
        description="Filesystem path to model weights; required without model_ref",
    )
    model_ref: dict[str, Any] | None = Field(None, description=MODEL_REF_HELP)
    model_type: str = Field("llm", description=MODEL_TYPE_HELP)

    owner_id: str | None = Field(
        None, description="Owner user ID (required for user scope)"
    )
    project_id: str | None = Field(
        None, description="Project ID (required for project scope)"
    )

    huggingface_id: str | None = Field(None, description="Source HuggingFace model ID")
    description: str | None = Field(
        None, max_length=1000, description="Model description"
    )
    serving_profile: ServingProfileRequest | None = Field(
        None, description="Serving configuration"
    )
    capabilities: CapabilitiesRequest | None = Field(
        None, description="Model capabilities"
    )
    script: dict[str, Any] | None = Field(None, description=SCRIPT_HELP)
    local_sha256: dict[str, str] | None = Field(None, description=LOCAL_SHA256_HELP)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "qwen-7b-team",
                "scope": "project",
                "storage_ref": "/shared/projects/proj-123/models/qwen-7b-team",
                "model_type": "llm",
                "project_id": "proj-123",
                "huggingface_id": "Qwen/Qwen2.5-7B-Instruct",
                "description": "Team fine-tuned Qwen model for code review",
                "serving_profile": {
                    "tensor_parallel_size": 1,
                    "max_model_len": 4096,
                    "gpu_memory_utilization": 0.9,
                },
            }
        }
    )

    @model_validator(mode="after")
    def _names_a_place(self) -> "ModelCreateRequest":
        if self.storage_ref is None and self.model_ref is None:
            raise ValueError("storage_ref is required")
        return self


class ModelStageRequest(BaseModel):
    """Request to download/stage a model (creates a job)."""

    huggingface_id: str = Field(..., description="HuggingFace model ID to download")
    name: str = Field(
        ..., min_length=1, max_length=256, description="Name for the model"
    )
    scope: str = Field("user", description="Target scope: project or user")
    model_type: str = Field("llm", description=MODEL_TYPE_HELP)

    project_id: str | None = Field(None, description="Project ID (for project scope)")
    description: str | None = Field(None, description="Model description")
    serving_profile: ServingProfileRequest | None = Field(
        None, description="Serving configuration"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "huggingface_id": "Qwen/Qwen2.5-7B-Instruct",
                "name": "qwen-7b-myproject",
                "scope": "project",
                "model_type": "llm",
                "project_id": "proj-123",
                "description": "Qwen 7B for our project",
            }
        }
    )


class ModelUpdateRequest(BaseModel):
    """Request to update model metadata."""

    description: str | None = Field(None, description="New description")
    serving_profile: ServingProfileRequest | None = Field(
        None, description="Serving fields to change; a field left out is kept"
    )
    status: str | None = Field(None, description="New status: available, deprecated")
    capabilities: CapabilitiesRequest | None = Field(
        None, description="Model capabilities"
    )
    script: dict[str, Any] | None = Field(
        None,
        description=(
            "New script block of a science model; it replaces the whole block. "
            "Left out or null: the stored block stays"
        ),
    )
    model_ref: dict[str, Any] | None = Field(
        None,
        description=(
            f"{MODEL_REF_HELP}. It replaces the stored folder or path. "
            "Left out or null: the stored one stays"
        ),
    )


class ModelResponse(BaseModel):
    """Model data for API responses."""

    model_id: str
    name: str
    scope: str
    owner_id: str | None
    project_id: str | None
    storage_ref: str
    model_ref: dict[str, Any] | None = None
    model_type: str
    huggingface_id: str | None
    description: str | None
    serving_profile: dict[str, Any]
    capabilities: dict[str, Any] = {}
    script: dict[str, Any] | None = None
    execution_authority_default: str = "compose"
    status: str
    created_at: str | None
    updated_at: str | None
    # P10-C3 console badge source: "system"|"project"|"user"|"admin"|"grant"|None-when-uncomputed
    visibility_source: str | None = None

    @classmethod
    def from_entry(cls, entry: ModelEntry) -> "ModelResponse":
        """Create response from ModelEntry."""
        return cls(
            model_id=entry.model_id,
            name=entry.name,
            scope=entry.scope.value,
            owner_id=entry.owner_id,
            project_id=entry.project_id,
            storage_ref=entry.storage_ref,
            model_ref=entry.model_ref.to_dict() if entry.model_ref else None,
            model_type=entry.model_type.value,
            huggingface_id=entry.huggingface_id,
            description=entry.description,
            serving_profile=entry.serving_profile.to_dict(),
            capabilities=entry.capabilities.to_dict(),
            script=entry.script.to_dict() if entry.script else None,
            execution_authority_default=entry.execution_authority_default.value,
            status=entry.status.value,
            created_at=entry.created_at.isoformat() if entry.created_at else None,
            updated_at=entry.updated_at.isoformat() if entry.updated_at else None,
        )


class ModelListResponse(BaseModel):
    """Response for model list endpoint."""

    models: list[ModelResponse]
    total: int
    limit: int
    offset: int


class ModelStageResponse(BaseModel):
    """Response for model staging request."""

    job_id: str
    message: str
    model_name: str
    target_scope: str


class ModelDownloadRequest(BaseModel):
    """Request to download a system model to user space (U-818)."""

    target_scope: str = Field("user", description="Target scope: project or user")
    project_id: str | None = Field(
        None, description="Target project (for project scope)"
    )
    custom_name: str | None = Field(None, description="Custom name for the copy")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "target_scope": "project",
                "project_id": "proj-123",
                "custom_name": "qwen-7b-team-copy",
            }
        }
    )


class ModelDownloadResponse(BaseModel):
    """Response for model download request."""

    job_id: str
    message: str
    source_model: str
    target_name: str
    target_scope: str


# =============================================================================
# Policy Request/Response Models (U-819, U-820)
# =============================================================================


class PolicyCreateRequest(BaseModel):
    """Request to create a model policy."""

    model_name: str = Field(..., description="Model name this policy applies to")
    allowed_projects: list[str] = Field(
        default_factory=list, description="Allowed project IDs"
    )
    denied_projects: list[str] = Field(
        default_factory=list, description="Denied project IDs"
    )
    max_concurrent_endpoints: int | None = Field(
        None, description="Max concurrent endpoints"
    )
    max_tokens_per_day: int | None = Field(None, description="Daily token quota")
    priority: int = Field(0, description="Scheduling priority")
    warm_pool_min: int = Field(0, ge=0, description="Minimum warm endpoints")
    warm_pool_max: int = Field(0, ge=0, description="Maximum warm endpoints")
    warm_pool_ttl_seconds: int = Field(3600, ge=0, description="Warm endpoint TTL")
    enable_warm_pool: bool = Field(False, description="Enable warm pooling")
    is_system_model: bool = Field(False, description="Mark as system model")
    default_serving_profile: ServingProfileRequest | None = Field(None)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_name": "qwen-7b-instruct",
                "allowed_projects": [],
                "is_system_model": True,
                "enable_warm_pool": True,
                "warm_pool_min": 1,
                "warm_pool_max": 3,
            }
        }
    )

    @model_validator(mode="after")
    def _warm_pool_bounds_are_coherent(self) -> "PolicyCreateRequest":
        if self.warm_pool_min > self.warm_pool_max:
            raise ValueError("warm_pool_min must not exceed warm_pool_max")
        return self


class PolicyUpdateRequest(BaseModel):
    """Request to update a model policy."""

    allowed_projects: list[str] | None = Field(None)
    denied_projects: list[str] | None = Field(None)
    max_concurrent_endpoints: int | None = Field(None)
    enable_warm_pool: bool | None = Field(None)
    warm_pool_min: int | None = Field(None, ge=0)
    warm_pool_max: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _warm_pool_bounds_are_coherent(self) -> "PolicyUpdateRequest":
        if (
            self.warm_pool_min is not None
            and self.warm_pool_max is not None
            and self.warm_pool_min > self.warm_pool_max
        ):
            raise ValueError("warm_pool_min must not exceed warm_pool_max")
        return self


class PolicyResponse(BaseModel):
    """Policy data for API responses."""

    policy_id: str
    model_name: str
    allowed_projects: list[str]
    denied_projects: list[str]
    max_concurrent_endpoints: int | None
    max_tokens_per_day: int | None
    priority: int
    warm_pool_min: int
    warm_pool_max: int
    warm_pool_ttl_seconds: int
    enable_warm_pool: bool
    is_system_model: bool
    default_serving_profile: dict[str, Any]
    created_at: str | None
    updated_at: str | None

    @classmethod
    def from_policy(cls, policy: ModelPolicy) -> "PolicyResponse":
        """Create response from ModelPolicy."""
        return cls(
            policy_id=policy.policy_id,
            model_name=policy.model_name,
            allowed_projects=policy.allowed_projects,
            denied_projects=policy.denied_projects,
            max_concurrent_endpoints=policy.max_concurrent_endpoints,
            max_tokens_per_day=policy.max_tokens_per_day,
            priority=policy.priority,
            warm_pool_min=policy.warm_pool_min,
            warm_pool_max=policy.warm_pool_max,
            warm_pool_ttl_seconds=policy.warm_pool_ttl_seconds,
            enable_warm_pool=policy.enable_warm_pool,
            is_system_model=policy.is_system_model,
            default_serving_profile=policy.default_serving_profile.to_dict(),
            created_at=policy.created_at.isoformat() if policy.created_at else None,
            updated_at=policy.updated_at.isoformat() if policy.updated_at else None,
        )


class PolicyListResponse(BaseModel):
    """Response for policy list endpoint."""

    policies: list[PolicyResponse]
    total: int
    limit: int
    offset: int


class PolicyCheckResponse(BaseModel):
    """Response for policy access check."""

    allowed: bool
    reason: str | None = None


# =============================================================================
# Helper Functions
# =============================================================================


def _strict_auth_mode() -> bool:
    # Default strict (audit B12): mvp is an explicit dev opt-in, never the
    # silent default — an unconfigured process must not run wide open.
    return os.environ.get("UMRS_AUTH_MODE", "strict").strip().lower() == "strict"


def _context_from_verified_headers(
    header_user: str,
    header_admin: str,
    signed_memberships: frozenset[str],
    x_verified_project_id: str | None,
    x_verified_hmac: str | None,
) -> AccessContext:
    """Build access context from Gateway-verified headers (strict path).

    Memberships: the signed project plus ``signed_memberships``, which in
    strict mode holds the gateway list only when its own HMAC verified
    (H-1, 2026-10-18: the unsigned list widened the ACL)."""
    from ._verified_headers import handshake_secret, verified_headers_trusted

    admin = header_admin in ("true", "1")
    primary_project = (x_verified_project_id or "").strip() or None
    if not verified_headers_trusted(
        strict=_strict_auth_mode(),
        secret=handshake_secret(),
        presented_hmac=(x_verified_hmac or "").strip() or None,
        user_id=header_user,
        project_id=primary_project,
        is_admin=admin,
    ):
        raise_typed(
            PlatformError.auth(
                "gateway_signature_rejected",
                "Gateway-verified identity signature rejected",
            ),
        )
    memberships = set(signed_memberships) | (
        {primary_project} if primary_project else set()
    )
    return AccessContext(
        user_id=header_user,
        is_admin=admin,
        project_memberships=memberships,
    )


def _legacy_query_context(
    user_id: str,
    is_admin: bool,
    project_memberships: str | None,
) -> AccessContext:
    """MVP / testing fallback — build access context from query params."""
    from ._identity import warn_legacy_params_once

    warn_legacy_params_once("models.get_access_context")
    memberships_set: set[str] = set()
    if project_memberships:
        memberships_set = {
            p.strip() for p in project_memberships.split(",") if p.strip()
        }

    return AccessContext(
        user_id=user_id,
        is_admin=is_admin,
        project_memberships=memberships_set,
    )


def get_access_context(
    user_id: str = Query("", description="User ID (legacy, ignored in strict mode)"),
    is_admin: bool = Query(
        False, description="Admin flag (legacy, ignored in strict mode)"
    ),
    project_memberships: str | None = Query(
        None, description="Comma-separated project IDs (legacy)"
    ),
    x_user_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    signed_memberships: frozenset[str] = Depends(get_verified_memberships),
) -> AccessContext:
    """
    Build access context from Gateway-verified headers, falling back to
    query params in MVP/testing mode.

    In production (strict mode) the identity is derived entirely from
    ``X-User-ID``, ``X-Verified-Is-Admin`` and ``X-Verified-Project-ID``
    headers set by the Gateway after JWT validation, plus the
    ``X-Verified-Project-Memberships`` list when its own gateway HMAC
    verifies (``get_verified_memberships``).

    Strict mode honors verified headers only with a valid gateway HMAC
    signature over the full identity tuple (live-spoof class closure).
    """
    header_user = (x_user_id or "").strip() or None
    if header_user:
        return _context_from_verified_headers(
            header_user,
            (x_verified_is_admin or "").strip(),
            signed_memberships,
            x_verified_project_id,
            x_verified_hmac,
        )

    if _strict_auth_mode():
        raise_typed(
            PlatformError.auth(
                "gateway_identity_required",
                "Missing Gateway-verified caller identity for model access",
            ),
        )

    return _legacy_query_context(user_id, is_admin, project_memberships)


def serving_profile_from_request(
    req: ServingProfileRequest | None,
) -> ServingProfile | None:
    """Convert request to ServingProfile."""
    if req is None:
        return None
    return ServingProfile(
        serving_backend=req.serving_backend,
        service_kind=req.service_kind,
        launch_profiles=list(req.launch_profiles),
        container_image=req.container_image,
        service_port=req.service_port,
        readiness_probe=req.readiness_probe,
        readiness_path=req.readiness_path,
        invoke_base_path=req.invoke_base_path,
        tensor_parallel_size=req.tensor_parallel_size,
        max_model_len=req.max_model_len,
        max_output_tokens=req.max_output_tokens,
        gpu_memory_utilization=req.gpu_memory_utilization,
        dtype=req.dtype,
        quantization=req.quantization,
        served_model_name=req.served_model_name,
        min_gpu_memory_gb=req.min_gpu_memory_gb,
        recommended_gpu_count=req.recommended_gpu_count,
        vision_adapter=req.vision_adapter,
        vision_task=req.vision_task,
        output_format=req.output_format,
        co_located=req.co_located,
    )


def serving_profile_changes(
    req: ServingProfileRequest | None,
) -> dict[str, Any] | None:
    """The serving fields a PATCH names, and only those.

    A field the request leaves out is not reset to its default (2026-12-18):
    the request model does not even know ``pipeline_parallel_size``,
    ``api_base`` and ``recommended_node_count``, so every PATCH erased them.
    An explicit ``null`` still clears an optional field.
    """
    return None if req is None else req.model_dump(exclude_unset=True)


def capabilities_from_request(
    req: CapabilitiesRequest | None,
    current: ModelCapabilities | None = None,
) -> ModelCapabilities | None:
    """Convert request to ModelCapabilities, keeping unsent PATCH values."""
    if req is None:
        return None
    values = req.model_dump(exclude_unset=current is not None)
    if current is not None:
        values = current.to_dict() | values
    return ModelCapabilities.from_dict(values)


def _resolve_job_project_id(
    caller_project_id: str | None,
    requested_project_id: str | None,
    ctx: AccessContext,
) -> str:
    """Resolve the durable-job project partition used for job API access."""
    return requested_project_id or caller_project_id or ctx.user_id


def _caller_job_partition(caller_project_id: str | None, caller: CallerScope) -> str:
    """The ``?caller_project_id`` job partition, checked against the verified
    caller: the named project when the caller may write it (admins: any),
    the caller's verified project when none is named ("" for anonymous mvp
    callers), 403 otherwise. It was taken unchecked (H-1 Appendix A.1)."""
    partition = writable_project_for(caller_project_id or "", caller)
    if partition is None:
        raise_typed(
            PlatformError.models(
                "forbidden",
                f"caller_project_id '{caller_project_id}' is outside the caller's verified project",
            ),
        )
    return partition


def _member_may_write(project_id: str | None, ctx: AccessContext) -> bool:
    """May the caller put a project-scope model under ``project_id``?

    Admins may; others only for a member project (``ctx`` memberships are the
    signed project plus the gateway-signed list in strict mode) that
    ``project_writable`` admits as that member's project, so the ``system``
    and personal ``user:`` namespaces stay refused even when listed.
    """
    if ctx.is_admin:
        return True
    pid = (project_id or "").strip()
    if not pid or pid not in ctx.project_memberships:
        return False
    return project_writable(pid, CallerScope(user_id=ctx.user_id, project_id=pid))


def _submit_model_download_job(
    job_store: JobStore,
    *,
    project_id: str,
    ctx: AccessContext,
    spec: dict[str, Any],
) -> str:
    """Create and enqueue a durable model_download job."""
    try:
        job_id = job_store.create_job(
            project_id=project_id,
            user_id=ctx.user_id,
            job_type=JobType.MODEL_DOWNLOAD,
            spec=spec,
            priority=0,
            max_attempts=2,
            restart_policy=RestartPolicy.ON_CRASH,
        )
    except DuplicateJobError as exc:
        logger.info("Reusing existing model download job %s", exc.existing_job_id)
        return exc.existing_job_id

    job_store.enqueue_job(job_id)
    return job_id


def _build_stage_job_spec(model: ModelEntry) -> dict[str, Any]:
    """Build the durable job spec for Hugging Face model staging."""
    return {
        "source": "huggingface",
        "source_id": model.huggingface_id,
        "target_path": model.storage_ref,
        "model_name": model.name,
        "scope": model.scope.value,
        "model_id": model.model_id,
        "model_type": model.model_type.value,
        "metadata": {
            "model_id": model.model_id,
            "owner_id": model.owner_id,
            "project_id": model.project_id,
            "model_type": model.model_type.value,
            "description": model.description,
            "huggingface_id": model.huggingface_id,
            "serving_profile": model.serving_profile.to_dict(),
            "operation": "stage",
        },
    }


def _build_copy_job_spec(
    source_model: ModelEntry,
    target_model: ModelEntry,
) -> dict[str, Any]:
    """Build the durable job spec for system-model copy requests."""
    return {
        "source": "local",
        "source_id": source_model.storage_ref,
        "target_path": target_model.storage_ref,
        "model_name": target_model.name,
        "scope": target_model.scope.value,
        "model_id": target_model.model_id,
        "model_type": target_model.model_type.value,
        "metadata": {
            "model_id": target_model.model_id,
            "owner_id": target_model.owner_id,
            "project_id": target_model.project_id,
            "model_type": target_model.model_type.value,
            "description": target_model.description,
            "huggingface_id": target_model.huggingface_id,
            "serving_profile": target_model.serving_profile.to_dict(),
            "operation": "copy",
            "source_model_id": source_model.model_id,
            "source_model_name": source_model.name,
        },
    }


def _rollback_staged_model(
    store: ModelStore,
    model_id: str,
    ctx: AccessContext,
) -> None:
    """Best-effort cleanup when model job submission fails after catalog creation."""
    try:
        store.delete_model(model_id, ctx)
    except Exception:
        logger.exception(
            "Failed to roll back staged model %s after job submission error", model_id
        )


# =============================================================================
# Endpoints
# =============================================================================


_MODEL_SCAN_PAGE_SIZE = 1000


def _collect_model_pages(fetch_page: Callable[[int], list]) -> list:
    """Drain the store's ordered, authorized pages without a second unbounded query."""
    rows = []
    offset = 0
    while True:
        page = fetch_page(offset)
        rows.extend(page)
        if len(page) < _MODEL_SCAN_PAGE_SIZE:
            return rows
        offset += _MODEL_SCAN_PAGE_SIZE


@router.get("", response_model=ModelListResponse, operation_id="model_list")
async def list_models(
    scope: ModelScope | None = Query(None, description="Filter by scope"),
    model_type: ModelType | None = Query(None, description="Filter by type"),
    status: ModelStatus | None = Query(None, description="Filter by status"),
    project_id: str | None = Query(None, description="Filter by project"),
    limit: int = Query(100, ge=1, le=1000, description="Max results"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> ModelListResponse:
    """
    List models visible to the current user (U-811).

    Returns system models, user's project models, and user's own models.
    ``total`` counts the complete filtered, deployment-visible collection.
    """
    scope_enum = ModelScope(scope) if scope else None
    type_enum = ModelType(model_type) if model_type else None
    status_enum = ModelStatus(status) if status else None
    filters = {
        "scope": scope_enum,
        "model_type": type_enum,
        "status": status_enum,
        "project_id": project_id,
    }

    # P10-C3 (WP-06 r2): grant-aware listing with the visibility-reason chip.
    # System/project/user rows also get the chip; grant rows only when the
    # verified grant path pinned them (never decorative).
    try:
        all_models = _collect_model_pages(
            lambda page_offset: store.list_models_with_reasons(
                ctx,
                **filters,
                limit=_MODEL_SCAN_PAGE_SIZE,
                offset=page_offset,
            )
        )
    except (AttributeError, RuntimeError):
        # Conservative fallback: the classic scope-only listing (never fabricate)
        all_models = _collect_model_pages(
            lambda page_offset: [
                (model, None)
                for model in store.list_models(
                    ctx=ctx,
                    **filters,
                    limit=_MODEL_SCAN_PAGE_SIZE,
                    offset=page_offset,
                )
            ]
        )

    # Deployment visibility is part of the collection, not a post-page filter:
    # merged ACL/grant ordering and de-duplication stay with the store helper.
    from .model_visibility import is_model_visible

    visible_models = [
        (model, reason)
        for model, reason in all_models
        if is_model_visible(getattr(model, "name", None))
    ]
    page = visible_models[offset : offset + limit]
    responses: list[ModelResponse] = []
    for model, reason in page:
        resp = ModelResponse.from_entry(model)
        resp.visibility_source = reason
        responses.append(resp)
    return ModelListResponse(
        models=responses,
        total=len(visible_models),
        limit=limit,
        offset=offset,
    )


@router.get("/{model_id}", response_model=ModelResponse, operation_id="model_details")
async def get_model(
    model_id: str,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> ModelResponse:
    """
    Get model details by ID (U-812).

    Requires read access to the model.
    """
    try:
        model = store.get_model(model_id, ctx)
        return ModelResponse.from_entry(model)
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Model not found: {model_id}"),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


def _check_model_creation_quota(project_id: str | None) -> None:
    """Governance quota check (before creation)."""
    project_id_for_quota = project_id or ""
    if project_id_for_quota:
        from .governance import check_quota as _check_model_quota

        _check_model_quota(project_id_for_quota, "models")


def _requested_folder(
    raw: dict[str, Any] | None, owner_id: str | None, ctx: AccessContext, name: str
) -> ModelRef | None:
    """The bucket folder a new entry *name* names, if any. The caller must be
    allowed to read it, and cannot put it into the entry of another person:
    that person would then run a script from a bucket they never named."""
    from ..server.model_bucket import bucket_folder_or_none

    folder = bucket_folder_or_none(raw, ctx.user_id)
    if folder is not None and owner_id not in (None, ctx.user_id):
        raise PermissionDeniedError(
            ctx.user_id,
            name,
            "create",
            "Only the owner of a model can name a bucket folder for it",
        )
    return folder


def _check_may_change_code(stored: ModelEntry, ctx: AccessContext) -> None:
    """Who may change what an entry runs (its script or its folder): its owner,
    and an administrator for an entry without one, such as a published entry.
    Everyone who uses the entry runs that code."""
    if stored.owner_id is None and ctx.is_admin:
        return
    if stored.owner_id is None or stored.owner_id != ctx.user_id:
        who = "the owner" if stored.owner_id else "an administrator"
        raise PermissionDeniedError(
            ctx.user_id,
            stored.name,
            "update",
            f"Only {who} can change the script or the bucket folder of this model",
        )


@router.post("", response_model=ModelResponse, status_code=status.HTTP_201_CREATED)
async def create_model(
    request: ModelCreateRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
    claims: UploadClaims = Depends(upload_claims),
    pool: Any = Depends(folder_pool),
) -> ModelResponse:
    """
    Register a new model in the catalog (U-813).

    The model files must already exist at storage_ref, or in the bucket folder
    model_ref of a science model.
    For downloading models, use POST /umrs/models/stage instead.
    A model with a script needs the right to upload workflows on this site.
    """
    claims.check_may_register(ctx, request.scope, request.script)
    try:
        script = model_script_or_none(request.script)
        scope = ModelScope(request.scope)
        model_type = ModelType(request.model_type)
        serving_profile = serving_profile_from_request(request.serving_profile)
        capabilities = capabilities_from_request(request.capabilities)
        owner_id = request.owner_id or ctx.user_id

        _check_user_model_owner(scope, owner_id, ctx, request.name)

        if scope == ModelScope.SYSTEM:
            owner_id = None

        _check_model_creation_quota(request.project_id)
        folder = _requested_folder(request.model_ref, owner_id, ctx, request.name)
        folder = await run_in_threadpool(
            recorded_folder,
            folder,
            script,
            (ctx.user_id, claims.project_id),
            pool,
            request.local_sha256,
        )

        model = store.create_model(
            name=request.name,
            scope=scope,
            storage_ref=request.storage_ref or "",
            model_ref=folder,
            model_type=model_type,
            owner_id=owner_id,
            project_id=request.project_id,
            huggingface_id=request.huggingface_id,
            description=request.description,
            serving_profile=serving_profile,
            capabilities=capabilities,
            script=script,
            ctx=ctx,
        )

        # Governance tracking
        from .governance import record_resource_created

        record_resource_created(
            "models",
            model.model_id,
            ctx.user_id,
            project_id=request.project_id or "",
            tier=scope.value,
        )

        logger.info(
            "User %s created model %s (%s) in %s scope",
            ctx.user_id,
            model.model_id,
            model.name,
            scope.value,
        )

        return ModelResponse.from_entry(model)

    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )
    except PathNotAllowedError as e:
        raise_typed(
            PlatformError.models("bad_request", str(e)),
            cause=e,
        )
    except DuplicateModelError as e:
        raise_typed(
            PlatformError.models("conflict", str(e)),
            cause=e,
        )
    except ValueError as e:
        raise_typed(
            PlatformError.models("bad_request", str(e)),
            cause=e,
        )


def _check_user_model_owner(
    scope: ModelScope, owner_id: str | None, ctx: AccessContext, name: str
) -> None:
    """Only administrators may register a user model for another person."""
    if scope == ModelScope.USER and not ctx.is_admin and owner_id != ctx.user_id:
        raise PermissionDeniedError(
            ctx.user_id,
            name,
            "create",
            "A user model must be owned by the caller",
        )


def _validate_stage_scope(scope: ModelScope, request, ctx: AccessContext) -> None:
    """Validate stage request scope permissions (raises HTTPException)."""
    if scope == ModelScope.SYSTEM and not ctx.is_admin:
        raise_typed(
            PlatformError.auth(
                "admin_required", "Admin role required to stage system models"
            ),
        )

    if scope == ModelScope.PROJECT and not _member_may_write(request.project_id, ctx):
        raise_typed(
            PlatformError.models(
                "forbidden", f"Not a member of project {request.project_id}"
            ),
        )


_STAGE_ELSEWHERE_HINT = (
    "This site stages models outside the API: download the weights on the "
    "cluster into an allowed model directory, then run "
    "`r4 model register <name> --path <dir>`"
)


def _stage_storage_ref(scope: ModelScope, request, ctx: AccessContext) -> str:
    """Compute target storage path based on scope."""
    if scope == ModelScope.SYSTEM:
        return os.path.join(get_resolved_model_staging_root(), request.name)
    if scope == ModelScope.PROJECT:
        return f"/shared/projects/{request.project_id}/models/{request.name}"
    return f"/shared/users/{ctx.user_id}/models/{request.name}"


@router.post(
    "/stage", response_model=ModelStageResponse, status_code=status.HTTP_202_ACCEPTED
)
async def stage_model(
    request: ModelStageRequest,
    caller_project_id: str | None = Query(
        None,
        description="Caller active project ID for durable job scoping",
    ),
    ctx: AccessContext = Depends(get_access_context),
    caller: CallerScope = Depends(get_caller_scope),
    store: ModelStore = Depends(get_model_store),
    job_store: JobStore = Depends(get_job_store),
) -> ModelStageResponse:
    """
    Request model download/staging (U-814).

    Creates a model_download job to fetch the model from HuggingFace.
    Returns immediately with job_id for tracking.

    The model entry will be created with status='staging' and updated
    to 'available' when the download completes.
    """
    try:
        scope = ModelScope(request.scope)

        _validate_stage_scope(scope, request, ctx)
        job_partition = _caller_job_partition(caller_project_id, caller)
        storage_ref = _stage_storage_ref(scope, request, ctx)

        # Create model entry with staging status
        serving_profile = serving_profile_from_request(request.serving_profile)
        model = store.create_model(
            name=request.name,
            scope=scope,
            storage_ref=storage_ref,
            model_type=ModelType(request.model_type),
            owner_id=ctx.user_id if scope == ModelScope.USER else None,
            project_id=request.project_id if scope == ModelScope.PROJECT else None,
            huggingface_id=request.huggingface_id,
            description=request.description,
            serving_profile=serving_profile,
            status=ModelStatus.STAGING,
            ctx=ctx,
        )

        job_project_id = _resolve_job_project_id(
            caller_project_id=job_partition,
            requested_project_id=model.project_id,
            ctx=ctx,
        )

        try:
            job_id = _submit_model_download_job(
                job_store,
                project_id=job_project_id,
                ctx=ctx,
                spec=_build_stage_job_spec(model),
            )
        except Exception:
            _rollback_staged_model(store, model.model_id, ctx)
            raise

        logger.info(
            "User %s requested staging of %s as %s (job %s)",
            ctx.user_id,
            request.huggingface_id,
            model.name,
            job_id,
        )

        return ModelStageResponse(
            job_id=job_id,
            message=f"Model staging initiated. Track progress with: r4 job describe {job_id}",
            model_name=model.name,
            target_scope=scope.value,
        )

    except PathNotAllowedError as e:
        # Was an unhandled 500 (live rccs 2026-09-24). A site without a
        # server-side model cache (rccs-front: no Lustre on the front host)
        # stages on the cluster and registers the directory instead.
        raise_typed(
            PlatformError.models("bad_request", f"{e}. {_STAGE_ELSEWHERE_HINT}"),
            cause=e,
        )
    except DuplicateModelError as e:
        raise_typed(
            PlatformError.models("conflict", str(e)),
            cause=e,
        )
    except ValueError as e:
        raise_typed(
            PlatformError.models("bad_request", str(e)),
            cause=e,
        )


def _changes_of_entry(
    request: ModelUpdateRequest,
    model_id: str,
    ctx: AccessContext,
    store: ModelStore,
    script: ModelScript | None,
) -> tuple[ModelCapabilities | None, ModelRef | None, ModelScript | None]:
    """The new capabilities, and the bucket folder with the script that runs
    from it, when the request changes either: all depend on the stored entry."""
    from ..server.model_bucket import bucket_folder_or_none

    if request.capabilities is None and not _changes_code(request):
        return None, None, None
    stored = store.get_model(model_id, ctx)
    capabilities = capabilities_from_request(request.capabilities, stored.capabilities)
    if not _changes_code(request):
        return capabilities, None, None
    _check_may_change_code(stored, ctx)
    folder = bucket_folder_or_none(request.model_ref, ctx.user_id)
    return capabilities, folder or _bucket_folder(stored), script or stored.script


def _bucket_folder(entry: ModelEntry) -> ModelRef | None:
    ref = entry.model_ref
    return ref if ref is not None and ref.ref_type is ModelRefType.S3_REF else None


def _changes_code(request: ModelUpdateRequest) -> bool:
    return request.script is not None or request.model_ref is not None


@router.patch("/{model_id}", response_model=ModelResponse)
async def update_model(
    model_id: str,
    request: ModelUpdateRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
    claims: UploadClaims = Depends(upload_claims),
    pool: Any = Depends(folder_pool),
) -> ModelResponse:
    """
    Update model metadata.

    Only description, serving_profile, capabilities, status, script and
    model_ref can be updated. Inside ``serving_profile`` only the fields that
    are sent change; ``script`` and ``model_ref`` are replaced as a whole, and
    need the right to upload workflows on this site.
    """
    claims.check_may_register(
        ctx, ModelScope.USER.value, request.script, request.model_ref
    )
    try:
        status_enum = ModelStatus(request.status) if request.status else None
        script = model_script_or_none(request.script)
        capabilities, folder, runs = _changes_of_entry(
            request, model_id, ctx, store, script
        )
        model_ref = await run_in_threadpool(
            recorded_folder, folder, runs, (ctx.user_id, claims.project_id), pool
        )

        model = store.update_model(
            model_id=model_id,
            ctx=ctx,
            description=request.description,
            serving_profile_changes=serving_profile_changes(request.serving_profile),
            status=status_enum,
            capabilities=capabilities,
            script=script,
            model_ref=model_ref,
        )

        return ModelResponse.from_entry(model)

    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Model not found: {model_id}"),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )
    except ValueError as e:
        raise_typed(
            PlatformError.models("bad_request", str(e)),
            cause=e,
        )


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model(
    model_id: str,
    delete_files: bool = Query(False, description="Also remove model files from disk"),
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> None:
    """
    Delete a model entry (U-816).

    When delete_files=true, also removes the model directory from disk.
    """
    try:
        model = store.delete_model(model_id, ctx)

        # Governance tracking
        from .governance import record_resource_deleted

        record_resource_deleted("models", model_id)

        logger.info("User %s deleted model %s", ctx.user_id, model_id)

        if delete_files and model.storage_ref:
            import pathlib
            import shutil

            storage_path = pathlib.Path(model.storage_ref)
            if storage_path.is_dir():
                shutil.rmtree(storage_path)
                logger.info(
                    "Removed model files at %s for model %s",
                    model.storage_ref,
                    model_id,
                )
            elif storage_path.is_file():
                storage_path.unlink()
                logger.info(
                    "Removed model file at %s for model %s",
                    model.storage_ref,
                    model_id,
                )
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Model not found: {model_id}"),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


# =============================================================================
# Model Publish Endpoint (U-815)
# =============================================================================


class ModelDetectResponse(BaseModel):
    """Response for capability detection."""

    model_id: str
    name: str
    detected: dict[str, Any] = Field(default_factory=dict)
    updated: bool = False
    message: str = ""


@router.post("/{model_id}/detect", response_model=ModelDetectResponse)
async def detect_model_capabilities(
    model_id: str,
    dry_run: bool = Query(False, description="Preview without updating"),
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> ModelDetectResponse:
    """
    Detect model capabilities from files on the server filesystem.

    Reads config.json, tokenizer_config.json, and generation_config.json
    from the model's storage_path to infer capabilities.

    When the UMRS server cannot access the model files locally (e.g. files
    are on a remote HPC cluster), detection falls back to reading the files
    via the SSH ControlMaster connection used for remote Slurm operations.
    """
    from ..model_registry.detect import detect_capabilities

    model = _model_for_detect(store, model_id, ctx, write=not dry_run)

    if not model.storage_ref:
        return ModelDetectResponse(
            model_id=model.model_id,
            name=model.name,
            message="No storage path configured",
        )

    detected = detect_capabilities(model.storage_ref, model_name=model.name)
    if detected is None:
        # Fall back to SSH-based detection when model files are only reachable
        # from remote execution hosts.
        detected = await _detect_via_ssh(model)

    if detected is None:
        return ModelDetectResponse(
            model_id=model.model_id,
            name=model.name,
            message=f"No config files found at {model.storage_ref}",
        )

    merged = _merge_detected_capabilities(model.capabilities, detected)

    detected_dict = merged.to_dict()

    if dry_run:
        return ModelDetectResponse(
            model_id=model.model_id,
            name=model.name,
            detected=detected_dict,
            updated=False,
            message="Dry run — capabilities not saved",
        )

    try:
        store.update_capabilities(model.model_id, merged)
    except (ValueError, RuntimeError, psycopg2.Error) as e:
        raise_typed(
            PlatformError.models("failure", f"Failed to update capabilities: {e}"),
            cause=e,
        )

    return ModelDetectResponse(
        model_id=model.model_id,
        name=model.name,
        detected=detected_dict,
        updated=True,
        message="Capabilities updated",
    )


def _model_for_detect(
    store: ModelStore, model_id: str, ctx: AccessContext, *, write: bool
) -> ModelEntry:
    """The model ``detect`` may inspect: the caller reads it, and writes it
    unless it is a dry run (2026-10-21: any caller got another project's
    model name and storage path, and could rewrite its capabilities)."""
    try:
        model = store.get_model(model_id, ctx)
        if write:
            store.acl.enforce_write(model, ctx)
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Model not found: {model_id}"),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(PlatformError.models("forbidden", str(e)), cause=e)
    return model


def _merge_detected_capabilities(merged, detected):
    """Merge detected capabilities into the model's existing capabilities."""
    for attr in (
        "supports_vision",
        "supports_tool_calling",
        "supports_structured_output",
    ):
        if getattr(detected, attr):
            setattr(merged, attr, True)
    for attr in ("max_output_tokens", "max_position_embeddings", "model_family"):
        if getattr(detected, attr) and not getattr(merged, attr):
            setattr(merged, attr, getattr(detected, attr))
    return merged


def _parse_ssh_detection_stdout(stdout: str) -> dict[str, dict]:
    """Parse record-separated SSH output: \\x1e<filename>\\x1e\\n<content>\\x1f."""
    import json

    files = {"config.json", "tokenizer_config.json", "generation_config.json"}
    parsed: dict[str, dict] = {}
    records = stdout.split("\x1f")
    for record in records:
        record = record.strip("\n")
        if not record or not record.startswith("\x1e"):
            continue
        rest = record[1:]
        sep_idx = rest.find("\x1e")
        if sep_idx == -1:
            continue
        fname = rest[:sep_idx].strip()
        content = rest[sep_idx + 1 :].lstrip("\n")
        if fname in files and content:
            try:
                parsed[fname] = json.loads(content)
            except json.JSONDecodeError:
                pass
    return parsed


async def _detect_via_ssh(model) -> Any:
    """Read model config files via SSH ControlMaster and detect capabilities.

    This is used when the model files are on a remote host that the UMRS
    server cannot access directly via the local filesystem.

    Returns ModelCapabilities if detection succeeded, None otherwise.
    """
    from ..model_registry.detect import detect_capabilities_from_files

    ssh = await _get_ssh_control_manager()
    if ssh is None:
        return None

    storage_path = model.storage_ref
    if not storage_path:
        return None

    # Read all three config files in a single SSH call. The path is a user's
    # text and may hold shell syntax: quote it. Octal escapes: a plain
    # POSIX printf (dash) knows no \x.
    cmd = (
        "for f in config.json tokenizer_config.json generation_config.json; do "
        'printf "\\036%s\\036\\n" "$f"; '
        f'cat {shlex.quote(storage_path)}/"$f" 2>/dev/null; '
        'printf "\\037"; done'
    )

    try:
        result = await ssh.run_remote(cmd, timeout=30)
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        logger.debug("SSH detection failed for %s: %s", model.name, exc)
        return None

    if not result.ok:
        logger.debug("SSH detection failed for %s: %s", model.name, result.stderr)
        return None

    parsed = _parse_ssh_detection_stdout(result.stdout)

    config = parsed.get("config.json")
    tok_config = parsed.get("tokenizer_config.json")
    gen_config = parsed.get("generation_config.json")

    if config is None and tok_config is None and gen_config is None:
        return None

    return detect_capabilities_from_files(
        config, tok_config, gen_config, model_name=model.name
    )


async def _get_ssh_control_manager():
    """Get the SSHControlManager from the orchestrator, if available.

    Returns None if no SSH control manager is available (e.g. when running
    in local Slurm mode without remote SSH delegation).
    """
    try:
        from ..orchestrator.factory import get_orchestrator

        orchestrator = get_orchestrator()
        backend = orchestrator.backend if orchestrator else None
        if backend and hasattr(backend, "_get_ssh"):
            return await backend._get_ssh()
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        logger.debug("Failed to get SSH control manager: %s", exc)
    return None


class ModelPublishRequest(BaseModel):
    """Request to publish a user model to project scope."""

    target_project_id: str = Field(..., description="Target project ID to publish to")
    new_name: str | None = Field(
        None, description="Override model name in target scope"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "target_project_id": "proj-123",
                "new_name": "my-finetune-v1-published",
            }
        }
    )


def _check_publish_allowed(source_model, request: "ModelPublishRequest", ctx) -> None:
    """Validate publish request (raises HTTPException on denial)."""
    if source_model.scope != ModelScope.USER:
        raise_typed(
            PlatformError.models(
                "bad_request",
                "Only user-scoped models can be published to project scope",
            ),
        )

    if not ctx.is_admin and source_model.owner_id != ctx.user_id:
        raise_typed(
            PlatformError.models("forbidden", "Only the model owner can publish it"),
        )

    if (
        not _member_may_write(request.target_project_id, ctx)
        and request.target_project_id not in ctx.admin_project_ids
    ):
        raise_typed(
            PlatformError.models(
                "forbidden",
                f"User is not a member of project '{request.target_project_id}'",
            ),
        )


@router.post(
    "/{model_id}/publish",
    response_model=ModelResponse,
    status_code=status.HTTP_201_CREATED,
)
async def publish_model(
    model_id: str,
    request: ModelPublishRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
    claims: UploadClaims = Depends(upload_claims),
) -> ModelResponse:
    """Publish a user-scoped model to project scope by creating a project copy."""
    from ..server.model_bucket import check_folder_readable

    try:
        source_model = store.get_model(model_id, ctx)

        _check_publish_allowed(source_model, request, ctx)
        check_folder_readable(source_model.model_ref, ctx.user_id)
        claims.check_may_register(ctx, ModelScope.PROJECT.value, source_model.script)

        published_name = request.new_name or source_model.name
        published_model = store.create_model(
            name=published_name,
            scope=ModelScope.PROJECT,
            storage_ref=source_model.storage_ref,
            model_type=source_model.model_type,
            owner_id=None,
            project_id=request.target_project_id,
            huggingface_id=source_model.huggingface_id,
            description=f"Published from user model: {source_model.description or source_model.name}",
            serving_profile=source_model.serving_profile,
            status=source_model.status,
            model_ref=source_model.model_ref,
            script=source_model.script,
            execution_authority_default=source_model.execution_authority_default,
            ctx=ctx,
        )

        logger.info(
            "User %s published model %s to project %s as %s",
            ctx.user_id,
            model_id,
            request.target_project_id,
            published_model.model_id,
        )

        return ModelResponse.from_entry(published_model)

    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Model not found: {model_id}"),
            cause=None,
        )
    except DuplicateModelError as e:
        raise_typed(
            PlatformError.models("conflict", str(e)),
            cause=e,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


@router.get("/{model_id}/path", response_model=dict[str, str])
async def resolve_model_path(
    model_id: str,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> dict[str, str]:
    """
    Resolve model ID to storage path (for endpoint provisioning).

    This is used internally by UMRS when provisioning endpoints.
    Returns the validated storage_ref for the model.
    """
    try:
        path = store.resolve_model_path(model_id, ctx)
        return {"model_id": model_id, "storage_ref": path}
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Model not found: {model_id}"),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


# =============================================================================
# System Model Endpoints (U-817)
# =============================================================================


@router.get("/system", response_model=ModelListResponse)
async def list_system_models(
    model_type: str | None = Query(None, description="Filter by type"),
    status: str | None = Query("available", description="Filter by status"),
    prefer_system: bool = Query(True, description="Include system models first"),
    limit: int = Query(100, ge=1, le=1000, description="Max results"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    store: ModelStore = Depends(get_model_store),
) -> ModelListResponse:
    """
    List system-level models available to all users (U-817).

    These are admin-managed models that can be used by any project.
    Returns models sorted by name with system models first if prefer_system=true.
    """
    # Create a minimal access context for reading system models (public access)
    ctx = AccessContext(user_id="__system_query__", is_admin=False)

    type_enum = ModelType(model_type) if model_type else None
    status_enum = ModelStatus(status) if status else None

    models = store.list_models(
        ctx=ctx,
        scope=ModelScope.SYSTEM,
        model_type=type_enum,
        status=status_enum,
        limit=limit,
        offset=offset,
    )

    return ModelListResponse(
        models=[ModelResponse.from_entry(m) for m in models],
        total=len(models),
        limit=limit,
        offset=offset,
    )


class SystemModelCreateRequest(BaseModel):
    """Request to register a system-level model with policy (U-817)."""

    name: str = Field(..., min_length=1, max_length=256, description="Model name")
    storage_ref: str = Field(..., description="Filesystem path to model weights")
    model_type: str = Field("llm", description=MODEL_TYPE_HELP)
    huggingface_id: str | None = Field(None, description="Source HuggingFace model ID")
    description: str | None = Field(
        None, max_length=1000, description="Model description"
    )
    serving_profile: ServingProfileRequest | None = Field(
        None, description="Serving configuration"
    )
    script: dict[str, Any] | None = Field(None, description=SCRIPT_HELP)
    execution_authority_default: str = Field(
        "compose", description="Default authority: slurm, k8s, compose"
    )

    # Policy settings
    warm_pool_min: int = Field(0, ge=0, description="Minimum warm endpoints")
    warm_pool_max: int = Field(1, ge=0, description="Maximum warm endpoints")
    warm_pool_ttl_seconds: int = Field(3600, ge=60, description="Warm endpoint TTL")
    enable_warm_pool: bool = Field(False, description="Enable warm pooling")
    allowed_projects: list[str] = Field(
        default_factory=list, description="Allowed project IDs (empty = all)"
    )
    denied_projects: list[str] = Field(
        default_factory=list, description="Denied project IDs"
    )
    max_concurrent_endpoints: int | None = Field(
        None, description="Max concurrent endpoints"
    )
    priority: int = Field(0, description="Scheduling priority")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "qwen-7b-instruct",
                "storage_ref": "/shared/models/Qwen2.5-7B-Instruct",
                "model_type": "llm",
                "huggingface_id": "Qwen/Qwen2.5-7B-Instruct",
                "description": "Qwen 7B Instruct - system model for all users",
                "execution_authority_default": "slurm",
                "enable_warm_pool": True,
                "warm_pool_min": 1,
                "warm_pool_max": 3,
            }
        }
    )


class SystemModelCreateResponse(BaseModel):
    """Response for system model creation."""

    model: ModelResponse
    policy: PolicyResponse


@router.post(
    "/system",
    response_model=SystemModelCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_system_model(
    request: SystemModelCreateRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> SystemModelCreateResponse:
    """
    Register a system-level model with associated policy (U-817).

    Admin-only endpoint. Creates both the model entry and its access policy
    in a single atomic transaction.

    System models are available to all users and can have warm pools enabled
    for faster first-request latency.
    """
    if not ctx.is_admin:
        raise_typed(
            PlatformError.auth(
                "admin_required", "Admin role required to create system models"
            ),
        )

    try:
        from ..model_registry.models import ExecutionAuthority

        serving_profile = serving_profile_from_request(request.serving_profile)
        exec_auth = ExecutionAuthority(request.execution_authority_default)

        model, policy = store.create_system_model(
            name=request.name,
            storage_ref=request.storage_ref,
            model_type=ModelType(request.model_type),
            huggingface_id=request.huggingface_id,
            description=request.description,
            serving_profile=serving_profile,
            execution_authority_default=exec_auth,
            warm_pool_min=request.warm_pool_min,
            warm_pool_max=request.warm_pool_max,
            warm_pool_ttl_seconds=request.warm_pool_ttl_seconds,
            enable_warm_pool=request.enable_warm_pool,
            allowed_projects=request.allowed_projects,
            denied_projects=request.denied_projects,
            max_concurrent_endpoints=request.max_concurrent_endpoints,
            priority=request.priority,
            script=model_script_or_none(request.script),
            ctx=ctx,
        )

        logger.info(
            "Admin %s created system model %s (%s) with policy %s",
            ctx.user_id,
            model.model_id,
            model.name,
            policy.policy_id,
        )

        return SystemModelCreateResponse(
            model=ModelResponse.from_entry(model),
            policy=PolicyResponse.from_policy(policy),
        )

    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )
    except PathNotAllowedError as e:
        raise_typed(
            PlatformError.models("bad_request", str(e)),
            cause=e,
        )
    except DuplicateModelError as e:
        raise_typed(
            PlatformError.models("conflict", str(e)),
            cause=e,
        )
    except ValueError as e:
        raise_typed(
            PlatformError.models("bad_request", str(e)),
            cause=e,
        )


def _check_download_target_scope(store, model_name: str, request, ctx) -> None:
    """Validate policy access and target scope for model download."""
    if request.project_id:
        allowed, reason = store.check_policy_access(model_name, request.project_id)
        if not allowed:
            raise_typed(
                PlatformError.models("forbidden", reason),
            )

    target_scope = ModelScope(request.target_scope)
    if target_scope == ModelScope.SYSTEM:
        raise_typed(
            PlatformError.models(
                "forbidden",
                "Cannot download to system scope. Use project or user scope.",
            ),
        )

    if target_scope == ModelScope.PROJECT:
        if not request.project_id:
            raise_typed(
                PlatformError.models(
                    "bad_request", "project_id required for project scope"
                ),
            )
        if not _member_may_write(request.project_id, ctx):
            raise_typed(
                PlatformError.models(
                    "forbidden", f"Not a member of project {request.project_id}"
                ),
            )


def _refuse_bucket_copy(source_model: ModelEntry) -> None:
    """The copy job reads a path; a model in a bucket folder has none."""
    ref = source_model.model_ref
    if ref is not None and ref.ref_type is ModelRefType.S3_REF:
        raise_typed(
            PlatformError.models(
                "bad_request",
                f"Model '{source_model.name}' is in a bucket folder; "
                "only a model at a path can be copied",
            ),
        )


def _download_target_storage_ref(
    target_scope: ModelScope, target_name: str, request, ctx
) -> str:
    """Compute target storage path for a downloaded model copy."""
    if target_scope == ModelScope.PROJECT:
        return f"/shared/projects/{request.project_id}/models/{target_name}"
    return f"/shared/users/{ctx.user_id}/models/{target_name}"


@router.post(
    "/{model_name}/download",
    response_model=ModelDownloadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def download_model_to_user_space(
    model_name: str,
    request: ModelDownloadRequest,
    caller_project_id: str | None = Query(
        None,
        description="Caller active project ID for durable job scoping",
    ),
    ctx: AccessContext = Depends(get_access_context),
    caller: CallerScope = Depends(get_caller_scope),
    store: ModelStore = Depends(get_model_store),
    job_store: JobStore = Depends(get_job_store),
) -> ModelDownloadResponse:
    """
    Download/copy a system model to user/project space (U-818).

    This creates a job to copy the model weights from the system model
    to the user's or project's space, creating a new model entry.

    Use case: User wants their own copy of a system model to fine-tune
    or use with custom serving settings.
    """
    try:
        # Get the source system model
        source_model = store.get_model_by_name(
            name=model_name,
            scope=ModelScope.SYSTEM,
            ctx=ctx,
        )

        # Check policy access and target scope permissions
        _check_download_target_scope(store, model_name, request, ctx)
        job_partition = _caller_job_partition(caller_project_id, caller)
        _refuse_bucket_copy(source_model)

        target_scope = ModelScope(request.target_scope)
        target_name = request.custom_name or f"{model_name}-copy"
        storage_ref = _download_target_storage_ref(
            target_scope, target_name, request, ctx
        )

        target_model = store.create_model(
            name=target_name,
            scope=target_scope,
            storage_ref=storage_ref,
            model_type=source_model.model_type,
            owner_id=ctx.user_id if target_scope == ModelScope.USER else None,
            project_id=request.project_id
            if target_scope == ModelScope.PROJECT
            else None,
            huggingface_id=source_model.huggingface_id,
            description=source_model.description or f"Copy of system/{model_name}",
            serving_profile=source_model.serving_profile,
            script=source_model.script,
            execution_authority_default=source_model.execution_authority_default,
            status=ModelStatus.STAGING,
            ctx=ctx,
        )

        job_project_id = _resolve_job_project_id(
            caller_project_id=job_partition,
            requested_project_id=target_model.project_id,
            ctx=ctx,
        )

        try:
            job_id = _submit_model_download_job(
                job_store,
                project_id=job_project_id,
                ctx=ctx,
                spec=_build_copy_job_spec(source_model, target_model),
            )
        except Exception:
            _rollback_staged_model(store, target_model.model_id, ctx)
            raise

        logger.info(
            "User %s requested copy of system/%s to %s/%s (job %s)",
            ctx.user_id,
            model_name,
            target_scope.value,
            target_name,
            job_id,
        )

        return ModelDownloadResponse(
            job_id=job_id,
            message=f"Model copy initiated. Track progress with: r4 job describe {job_id}",
            source_model=f"system/{model_name}",
            target_name=target_name,
            target_scope=target_scope.value,
        )

    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"System model not found: {model_name}"),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


# =============================================================================
# Model Policy by Name Endpoints (U-819, U-820)
# =============================================================================


class ModelPolicyUpdateRequest(BaseModel):
    """Request to update a model's policy by model name (U-820)."""

    allowed_projects: list[str] | None = Field(
        None, description="New allowed projects list"
    )
    denied_projects: list[str] | None = Field(
        None, description="New denied projects list"
    )
    max_concurrent_endpoints: int | None = Field(
        None, description="Max concurrent endpoints"
    )
    enable_warm_pool: bool | None = Field(
        None, description="Enable/disable warm pooling"
    )
    warm_pool_min: int | None = Field(None, ge=0, description="Minimum warm endpoints")
    warm_pool_max: int | None = Field(None, ge=0, description="Maximum warm endpoints")


@router.get("/{model_name}/policy", response_model=PolicyResponse)
async def get_model_policy(
    model_name: str,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> PolicyResponse:
    """
    Get the policy for a model by name (U-819).

    Returns the access control and quota settings for the specified model.
    Admin or project owner can view policies.
    """
    policy = store.get_policy_by_model_name(model_name)

    if policy is None:
        raise_typed(
            PlatformError.models(
                "not_found", f"No policy found for model: {model_name}"
            ),
        )

    return PolicyResponse.from_policy(policy)


@router.patch("/{model_name}/policy", response_model=PolicyResponse)
async def update_model_policy(
    model_name: str,
    request: ModelPolicyUpdateRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> PolicyResponse:
    """
    Update the policy for a model by name (U-820).

    Admin-only endpoint. Updates access control and quotas for the specified model.
    """
    if not ctx.is_admin:
        raise_typed(
            PlatformError.auth(
                "admin_required", "Admin role required to update model policies"
            ),
        )

    try:
        policy = store.update_policy_by_model_name(
            model_name=model_name,
            allowed_projects=request.allowed_projects,
            denied_projects=request.denied_projects,
            max_concurrent_endpoints=request.max_concurrent_endpoints,
            enable_warm_pool=request.enable_warm_pool,
            warm_pool_min=request.warm_pool_min,
            warm_pool_max=request.warm_pool_max,
            ctx=ctx,
        )

        logger.info("Admin %s updated policy for model %s", ctx.user_id, model_name)

        return PolicyResponse.from_policy(policy)

    except ModelNotFoundError:
        raise_typed(
            PlatformError.models(
                "not_found", f"No policy found for model: {model_name}"
            ),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


# =============================================================================
# Policy Collection Endpoints
# =============================================================================

policy_router = APIRouter(prefix="/umrs/models/policies", tags=["policies"])


@policy_router.get("", response_model=PolicyListResponse)
async def list_policies(
    is_system_model: bool | None = Query(
        None, description="Filter by system model flag"
    ),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    store: ModelStore = Depends(get_model_store),
) -> PolicyListResponse:
    """
    List model policies (U-819).

    Policies define access control, quotas, and warm pool settings for models.
    """
    policies = store.list_policies(
        is_system_model=is_system_model,
        limit=limit,
        offset=offset,
    )

    return PolicyListResponse(
        policies=[PolicyResponse.from_policy(p) for p in policies],
        total=len(policies),
        limit=limit,
        offset=offset,
    )


@policy_router.post(
    "", response_model=PolicyResponse, status_code=status.HTTP_201_CREATED
)
async def create_policy(
    request: PolicyCreateRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> PolicyResponse:
    """
    Create a model policy (U-820).

    Admin only. Defines access control and quotas for a model.
    """
    try:
        serving_profile = serving_profile_from_request(request.default_serving_profile)

        policy = store.create_policy(
            model_name=request.model_name,
            allowed_projects=request.allowed_projects,
            denied_projects=request.denied_projects,
            max_concurrent_endpoints=request.max_concurrent_endpoints,
            max_tokens_per_day=request.max_tokens_per_day,
            priority=request.priority,
            warm_pool_min=request.warm_pool_min,
            warm_pool_max=request.warm_pool_max,
            warm_pool_ttl_seconds=request.warm_pool_ttl_seconds,
            enable_warm_pool=request.enable_warm_pool,
            is_system_model=request.is_system_model,
            default_serving_profile=serving_profile,
            ctx=ctx,
        )

        logger.info(
            "Admin %s created policy %s for model %s",
            ctx.user_id,
            policy.policy_id,
            policy.model_name,
        )

        return PolicyResponse.from_policy(policy)

    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


@policy_router.get("/{policy_id}", response_model=PolicyResponse)
async def get_policy(
    policy_id: str,
    store: ModelStore = Depends(get_model_store),
) -> PolicyResponse:
    """Get a policy by ID."""
    try:
        policy = store.get_policy(policy_id)
        return PolicyResponse.from_policy(policy)
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Policy not found: {policy_id}"),
            cause=None,
        )


@policy_router.get("/check/{model_name}", response_model=PolicyCheckResponse)
async def check_policy_access(
    model_name: str,
    project_id: str = Query(..., description="Project requesting access"),
    store: ModelStore = Depends(get_model_store),
) -> PolicyCheckResponse:
    """
    Check if a project has access to a model based on policy.

    Returns allowed=True if access is permitted, with optional reason if denied.
    """
    allowed, reason = store.check_policy_access(model_name, project_id)
    return PolicyCheckResponse(allowed=allowed, reason=reason)


@policy_router.patch("/{policy_id}", response_model=PolicyResponse)
async def update_policy(
    policy_id: str,
    request: PolicyUpdateRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> PolicyResponse:
    """
    Update a model policy.

    Admin only.
    """
    try:
        policy = store.update_policy(
            policy_id=policy_id,
            allowed_projects=request.allowed_projects,
            denied_projects=request.denied_projects,
            max_concurrent_endpoints=request.max_concurrent_endpoints,
            enable_warm_pool=request.enable_warm_pool,
            warm_pool_min=request.warm_pool_min,
            warm_pool_max=request.warm_pool_max,
            ctx=ctx,
        )

        return PolicyResponse.from_policy(policy)

    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Policy not found: {policy_id}"),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


@policy_router.delete("/{policy_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_policy(
    policy_id: str,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> None:
    """
    Delete a model policy.

    Admin only.
    """
    try:
        store.delete_policy(policy_id, ctx)
        logger.info("Admin %s deleted policy %s", ctx.user_id, policy_id)
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Policy not found: {policy_id}"),
            cause=None,
        )
    except PermissionDeniedError as e:
        raise_typed(
            PlatformError.models("forbidden", str(e)),
            cause=e,
        )


# =============================================================================
# Model Version Management (GitHub Issue #87, TASK-015-004)
# =============================================================================


class VersionCreateRequest(BaseModel):
    """Request to create a new model version."""

    version: str = Field(..., description="Semantic version string")
    storage_ref: str = Field(..., description="Filesystem path to model weights")
    changelog: str | None = Field(None, max_length=2000)
    source_type: str = Field("manual", description="manual, huggingface, s3, pvc")


class VersionListResponse(BaseModel):
    """Response for model version listing."""

    model_id: str
    versions: list[dict[str, Any]]
    latest_version: str | None = None


class VersionResponse(BaseModel):
    """Response for a single model version."""

    release_id: str
    model_id: str
    version: str
    storage_ref: str
    changelog: str | None
    is_latest: bool
    is_stable: bool
    source_type: str
    status: str
    created_at: str | None


class VersionActivationRequest(BaseModel):
    """Set whether a model version is active."""

    active: bool


CERTIFICATION_SMOKE_PROMPT_MAX_BYTES = 16 * 1024
CERTIFICATION_SMOKE_MESSAGE_LIMIT = 100
CERTIFICATION_NOTES_MAX_BYTES = 16 * 1024
CERTIFICATION_SMOKE_EVIDENCE_MAX_BYTES = 64 * 1024


class CertificationRecordRequest(BaseModel):
    """Bounded evidence recorded by an administrator after an external smoke test."""

    launcher_fingerprint: str = Field(..., min_length=1)
    sif_version: str = ""
    sif_sha256: str = ""
    certified_config: dict[str, Any] = Field(default_factory=dict)
    smoke_test_passed: bool = Field(default=False, strict=True)
    smoke_test_duration_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    smoke_test_output_hash: str = ""

    @field_validator("launcher_fingerprint")
    @classmethod
    def _launcher_fingerprint_is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("launcher_fingerprint must not be blank")
        return value

    @field_validator("smoke_test_duration_ms", mode="before")
    @classmethod
    def _smoke_test_duration_is_finite(cls, value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            # Keep FastAPI's 422 response serializable for non-finite JSON numbers.
            raise ValidationError.from_exception_data(
                cls.__name__,
                [{"type": "finite_number", "loc": (), "input": str(value)}],
            )
        return value

    smoke_test_prompt: str = Field(
        default="",
        description=(
            "Smoke-test prompt; at most "
            f"{CERTIFICATION_SMOKE_PROMPT_MAX_BYTES} UTF-8 bytes"
        ),
    )
    smoke_test_messages: list[dict[str, Any]] = Field(
        default_factory=list,
        max_length=CERTIFICATION_SMOKE_MESSAGE_LIMIT,
        description=(
            f"Smoke-test history; at most {CERTIFICATION_SMOKE_MESSAGE_LIMIT} "
            "messages. Prompt, messages, and notes together are limited to "
            f"{CERTIFICATION_SMOKE_EVIDENCE_MAX_BYTES} bytes when serialized "
            "as compact UTF-8 JSON"
        ),
    )
    expires_at: datetime | None = None
    tester: str = ""
    notes: str = Field(
        default="",
        description=(
            f"Certification notes; at most {CERTIFICATION_NOTES_MAX_BYTES} UTF-8 bytes"
        ),
    )

    @model_validator(mode="after")
    def _smoke_evidence_is_bounded(self) -> "CertificationRecordRequest":
        text_limits = (
            (
                "smoke_test_prompt",
                self.smoke_test_prompt,
                CERTIFICATION_SMOKE_PROMPT_MAX_BYTES,
            ),
            ("notes", self.notes, CERTIFICATION_NOTES_MAX_BYTES),
        )
        for field_name, value, limit in text_limits:
            if len(value.encode("utf-8")) > limit:
                raise ValueError(f"{field_name} exceeds the {limit}-byte UTF-8 limit")

        evidence = {
            "smoke_test_prompt": self.smoke_test_prompt,
            "smoke_test_messages": self.smoke_test_messages,
            "notes": self.notes,
        }
        serialized = json.dumps(
            evidence, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        if len(serialized) > CERTIFICATION_SMOKE_EVIDENCE_MAX_BYTES:
            raise ValueError(
                "serialized smoke evidence exceeds the "
                f"{CERTIFICATION_SMOKE_EVIDENCE_MAX_BYTES}-byte limit"
            )
        return self


class CertificationInvalidationRequest(BaseModel):
    """Reason for administratively superseding certification evidence."""

    reason: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _reason_is_not_blank(self) -> "CertificationInvalidationRequest":
        if not self.reason.strip():
            raise ValueError("reason must not be blank")
        return self


def _certification_model_error(model_id: str, exc: Exception) -> None:
    """Project model lookup failures onto the existing model API envelope."""
    if isinstance(exc, ModelNotFoundError):
        raise_typed(PlatformError.models("not_found", str(exc)), cause=exc)
    raise_typed(PlatformError.models("forbidden", str(exc)), cause=exc)


@router.post(
    "/{model_id}/certifications",
    status_code=status.HTTP_201_CREATED,
    summary="Record model certification evidence",
)
async def record_model_certification(
    model_id: str,
    request: CertificationRecordRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> dict[str, Any]:
    """Record evidence without launching a model or changing launch policy."""
    if not ctx.is_admin:
        raise_typed(
            PlatformError.models(
                "forbidden", "Only administrators can record model certifications"
            )
        )
    try:
        model = store.get_model(model_id, ctx)
    except (ModelNotFoundError, PermissionDeniedError) as exc:
        _certification_model_error(model_id, exc)

    result = CertificationResult(
        cert_id=f"cert-{uuid.uuid4().hex[:12]}",
        model_id=model.model_id,
        model_name=model.name,
        launcher_fingerprint=request.launcher_fingerprint,
        sif_version=request.sif_version,
        sif_sha256=request.sif_sha256,
        certified_config=request.certified_config,
        smoke_test_passed=request.smoke_test_passed,
        smoke_test_duration_ms=request.smoke_test_duration_ms,
        smoke_test_output_hash=request.smoke_test_output_hash,
        smoke_test_prompt=request.smoke_test_prompt,
        smoke_test_messages=request.smoke_test_messages,
        certified_at=datetime.now(timezone.utc).isoformat(),
        expires_at=request.expires_at.isoformat() if request.expires_at else None,
        tester=request.tester or ctx.user_id,
        notes=request.notes,
    )
    recorded = store.record_certification(result)
    return recorded.to_dict()


@router.get(
    "/{model_id}/certifications",
    summary="List model certification evidence",
)
async def list_model_certifications(
    model_id: str,
    limit: int = Query(100, ge=1, le=1000, description="Max results"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    active_only: bool = Query(False),
    launcher_fingerprint: str | None = Query(None),
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> list[dict[str, Any]]:
    """List certification history after the normal model ACL lookup."""
    try:
        store.get_model(model_id, ctx)
    except (ModelNotFoundError, PermissionDeniedError) as exc:
        _certification_model_error(model_id, exc)

    results = store.list_certifications(
        model_id,
        limit=limit,
        offset=offset,
        active_only=active_only,
        launcher_fingerprint=launcher_fingerprint,
    )
    return [result.to_dict() for result in results]


@router.get(
    "/{model_id}/certifications/{cert_id}",
    summary="Read model certification evidence",
)
async def get_model_certification(
    model_id: str,
    cert_id: str,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> dict[str, Any]:
    """Read one certification after the normal model ACL lookup."""
    try:
        store.get_model(model_id, ctx)
    except (ModelNotFoundError, PermissionDeniedError) as exc:
        _certification_model_error(model_id, exc)

    result = store.get_certification(model_id, cert_id)
    if result is None:
        raise_typed(
            PlatformError.models("not_found", f"Certification not found: {cert_id}")
        )
    return result.to_dict()


@router.post(
    "/{model_id}/certifications/{cert_id}/invalidate",
    summary="Invalidate model certification evidence",
)
async def invalidate_model_certification(
    model_id: str,
    cert_id: str,
    request: CertificationInvalidationRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> dict[str, Any]:
    """Invalidate one certification after the normal model ACL lookup."""
    if not ctx.is_admin:
        raise_typed(
            PlatformError.models(
                "forbidden", "Only administrators can invalidate model certifications"
            )
        )
    try:
        store.get_model(model_id, ctx)
    except (ModelNotFoundError, PermissionDeniedError) as exc:
        _certification_model_error(model_id, exc)

    result = store.invalidate_certification(model_id, cert_id, request.reason)
    if result is None:
        raise_typed(
            PlatformError.models("not_found", f"Certification not found: {cert_id}")
        )
    return result.to_dict()


@router.post(
    "/{model_id}/versions",
    response_model=VersionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new model version",
    description="Add a new version to an existing model.",
)
async def create_model_version(
    model_id: str,
    request: VersionCreateRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> VersionResponse:
    """Create a new version for a model."""
    try:
        ver = store.create_version(
            model_id=model_id,
            version=request.version,
            storage_ref=request.storage_ref,
            ctx=ctx,
            changelog=request.changelog,
            source_type=request.source_type,
        )
        return VersionResponse(
            release_id=ver.version_id,
            model_id=ver.model_id,
            version=ver.version,
            storage_ref=ver.storage_ref,
            changelog=ver.changelog,
            is_latest=ver.is_latest,
            is_stable=ver.is_stable,
            source_type=ver.source_type,
            status=ver.status.value,
            created_at=ver.created_at.isoformat() if ver.created_at else None,
        )
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Model not found: {model_id}"),
        )
    except PermissionDeniedError as e:
        raise_typed(PlatformError.models("forbidden", str(e)), cause=e)
    except PathNotAllowedError as e:
        raise_typed(PlatformError.models("bad_request", str(e)), cause=e)


@router.get(
    "/{model_id}/versions",
    response_model=VersionListResponse,
    summary="List model versions",
    description="Get all versions for a model.",
)
async def list_model_versions(
    model_id: str,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> VersionListResponse:
    """List all versions for a model."""
    try:
        history = store.get_model_versions(model_id, ctx)
        versions_data = [v.to_dict() for v in history.versions]
        latest = history.latest.version if history.latest else None
        return VersionListResponse(
            model_id=model_id,
            versions=versions_data,
            latest_version=latest,
        )
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models("not_found", f"Model not found: {model_id}"),
        )
    except PermissionDeniedError as e:
        raise_typed(PlatformError.models("forbidden", str(e)), cause=e)


@router.post(
    "/{model_id}/versions/{version_str}/activate",
    response_model=VersionResponse,
    summary="Activate a model version",
    description="Promote a version to active/latest.",
)
async def activate_model_version(
    model_id: str,
    version_str: str,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> VersionResponse:
    """Activate a specific version as the latest."""
    try:
        ver = store.activate_version(model_id, version_str, ctx)
        return VersionResponse(
            release_id=ver.version_id,
            model_id=ver.model_id,
            version=ver.version,
            storage_ref=ver.storage_ref,
            changelog=ver.changelog,
            is_latest=ver.is_latest,
            is_stable=ver.is_stable,
            source_type=ver.source_type,
            status=ver.status.value,
            created_at=ver.created_at.isoformat() if ver.created_at else None,
        )
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models(
                "version_not_found",
                f"Version {version_str} not found for model {model_id}",
            ),
        )
    except PermissionDeniedError as e:
        raise_typed(PlatformError.models("forbidden", str(e)), cause=e)


@router.patch(
    "/{model_id}/versions/{version_str}",
    response_model=VersionResponse,
    summary="Promote or demote a model version",
)
async def update_model_version_activation(
    model_id: str,
    version_str: str,
    request: VersionActivationRequest,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> VersionResponse:
    """Promote a version or demote it by marking it deprecated."""
    try:
        ver = (
            store.activate_version(model_id, version_str, ctx)
            if request.active
            else store.deactivate_version(model_id, version_str, ctx)
        )
        return VersionResponse(
            release_id=ver.version_id,
            model_id=ver.model_id,
            version=ver.version,
            storage_ref=ver.storage_ref,
            changelog=ver.changelog,
            is_latest=ver.is_latest,
            is_stable=ver.is_stable,
            source_type=ver.source_type,
            status=ver.status.value,
            created_at=ver.created_at.isoformat() if ver.created_at else None,
        )
    except ModelNotFoundError as exc:
        raise_typed(
            PlatformError.models(
                "version_not_found",
                f"Version {version_str} not found for model {model_id}",
            ),
            cause=exc,
        )
    except PermissionDeniedError as e:
        raise_typed(PlatformError.models("forbidden", str(e)), cause=e)


@router.post(
    "/{model_id}/versions/{version_str}/deactivate",
    response_model=VersionResponse,
    summary="Deprecate a model version",
    description="Mark a version as deprecated.",
)
async def deactivate_model_version(
    model_id: str,
    version_str: str,
    ctx: AccessContext = Depends(get_access_context),
    store: ModelStore = Depends(get_model_store),
) -> VersionResponse:
    """Deprecate a specific version."""
    try:
        ver = store.deactivate_version(model_id, version_str, ctx)
        return VersionResponse(
            release_id=ver.version_id,
            model_id=ver.model_id,
            version=ver.version,
            storage_ref=ver.storage_ref,
            changelog=ver.changelog,
            is_latest=ver.is_latest,
            is_stable=ver.is_stable,
            source_type=ver.source_type,
            status=ver.status.value,
            created_at=ver.created_at.isoformat() if ver.created_at else None,
        )
    except ModelNotFoundError:
        raise_typed(
            PlatformError.models(
                "version_not_found",
                f"Version {version_str} not found for model {model_id}",
            ),
        )
    except PermissionDeniedError as e:
        raise_typed(PlatformError.models("forbidden", str(e)), cause=e)


# 2026-12-18 (plan step B2): POST /{model_id}/workflow (``model_workflow``).
from .model_workflow import register as _register_workflow_route

_register_workflow_route(router)
