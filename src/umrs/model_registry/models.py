"""
Model Registry data models and enums.

Defines:
- ModelScope: system, project, user
- ModelType: llm, embedding, vision, reranker, ocr, vlm, science
- ModelStatus: staging, available, deprecated
- ExecutionAuthority: slurm, k8s, compose (U-807)
- ModelRefType: filesystem_path, pvc_ref, s3_ref, hf_repo_ref (U-808)
- ModelRef: Unified model reference abstraction (U-808)
- ModelEntry: Core model metadata dataclass
- ModelPolicy: Access control and quotas (U-805)

These dataclasses mirror the database schema and provide type safety.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

# Re-export capabilities from the dedicated module (Phase 5)
from umrs.model_registry.capabilities import ModelCapabilities
from umrs.model_registry.runtime_config import RuntimeConfig
from umrs.model_registry.script_contract import ModelScript, stored_script_or_none
from umrs.shared.model_ids import id_form_refusal

logger = logging.getLogger(__name__)


def model_ref_from_json(data: Any) -> ModelRef | None:
    """Parse model_ref_json, returning None when the payload is invalid."""
    if not data:
        return None
    try:
        return ModelRef.from_dict(data)
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning("Ignoring invalid model_ref_json: %s", exc)
        return None


def execution_authority_from_row(value: str | None) -> ExecutionAuthority:
    """Parse execution_authority_default with a safe fallback."""
    raw = (value or "compose").strip()
    try:
        return ExecutionAuthority(raw)
    except ValueError:
        logger.warning(
            "Invalid execution_authority_default %r; defaulting to compose", raw
        )
        return ExecutionAuthority.COMPOSE


class ModelScope(Enum):
    """
    Scope of model visibility and ownership.

    - SYSTEM: Admin-managed, visible to all users
    - PROJECT: Project-owned, visible to project members
    - USER: User-owned, visible only to owner
    """

    SYSTEM = "system"
    PROJECT = "project"
    USER = "user"


class ModelType(Enum):
    """
    Type of model for inference.

    - LLM: Large language model for text generation (vLLM)
    - EMBEDDING: Embedding model for vector representations
    - VISION: Vision model for image analysis (SAM3, HMAE, etc.; BentoML)
    - RERANKER: Cross-encoder reranker / scorer (vLLM pooling runner)
    - OCR: Document OCR model (e.g. PaddleOCR-VL; vLLM, page -> text)
    - VLM: Vision-language model (vLLM; chat with image inputs)
    - SCIENCE: One Python script that runs in a workflow step; never served

    Added 2026-11-02 (ADR-106 service tier): ``reranker``, ``ocr`` and
    ``vlm``. Their behaviour comes from the sets below, not from scattered
    string checks.
    """

    LLM = "llm"
    EMBEDDING = "embedding"
    VISION = "vision"
    RERANKER = "reranker"
    OCR = "ocr"
    VLM = "vlm"
    SCIENCE = "science"


#: Every valid ``model_type`` value (the DB CHECK constraint mirrors it).
MODEL_TYPE_VALUES: tuple[str, ...] = tuple(t.value for t in ModelType)

#: Types whose endpoints are general chat models: background jobs (knowledge
#: extraction, catalog summaries) may pick them as their chat model.
CHAT_MODEL_TYPES: frozenset[str] = frozenset({"llm", "vlm"})

#: Types whose readiness is probed with ``GET /v1/models``: pooling runners
#: (no chat route) and OCR (needs an image to answer meaningfully).
MODELS_PROBE_TYPES: frozenset[str] = frozenset({"embedding", "reranker", "ocr"})

#: Types that accept image inputs for general understanding (perception
#: captions). OCR extracts text and is deliberately not in this set.
IMAGE_UNDERSTANDING_TYPES: frozenset[str] = frozenset({"vision", "vlm"})


def normalized_model_type(value: object) -> str:
    """A metadata/registry ``model_type`` as a lowercase string; ``llm`` when unset."""
    return str(value or "llm").strip().lower() or "llm"


def not_served_reason(name: object, model_type: object) -> str | None:
    """Why no endpoint can be started for this entry, or None when one can."""
    if normalized_model_type(model_type) != ModelType.SCIENCE.value:
        return None
    return (
        f"Model '{name}' is a science model: it is one script that runs in a "
        "workflow step, and it is not served as an endpoint"
    )


def check_script_for_type(model_type: ModelType, script: ModelScript | None) -> None:
    """A science entry has a ``script`` block, and no other entry has one."""
    is_science = model_type is ModelType.SCIENCE
    if is_science and script is None:
        raise ValueError("A model of type 'science' needs a script block")
    if script is not None and not is_science:
        raise ValueError(
            f"A script block needs model type 'science', not '{model_type.value}'"
        )


def check_model_place(
    model_type: ModelType, storage_ref: str, model_ref: ModelRef | None
) -> bool:
    """Whether an entry's files are in a bucket folder instead of at a path.

    Raises ValueError unless only a science entry names a bucket folder, and
    it names one of the two.
    """
    if model_ref is None or model_ref.ref_type is not ModelRefType.S3_REF:
        return False
    if model_type is not ModelType.SCIENCE:
        raise ValueError(
            f"A bucket folder needs model type 'science', not '{model_type.value}'"
        )
    if storage_ref:
        raise ValueError(
            "Name either a path (storage_ref) or a bucket folder (model_ref), not both"
        )
    return True


class ModelStatus(Enum):
    """
    Model availability status.

    - STAGING: Being downloaded/prepared, not yet available
    - AVAILABLE: Ready for use
    - DEPRECATED: Marked for removal, still usable
    """

    STAGING = "staging"
    AVAILABLE = "available"
    DEPRECATED = "deprecated"


class ExecutionAuthority(Enum):
    """
    Execution authority for job scheduling (U-807).

    This is a hard invariant: chosen once per job, never changes.
    Prevents orchestrator recursion (Slurm launching K8s launching Slurm).

    - SLURM: Submit job to Slurm workload manager (HPC)
    - K8S: Submit job to Kubernetes cluster
    - COMPOSE: Use Docker Compose for local/dev environments
    """

    SLURM = "slurm"
    K8S = "k8s"
    COMPOSE = "compose"


class ModelRefType(Enum):
    """
    Type of model reference (U-808).

    Each type has specific resolution semantics per execution authority.
    """

    FILESYSTEM_PATH = "filesystem_path"  # Local filesystem path
    PVC_REF = "pvc_ref"  # Kubernetes PersistentVolumeClaim
    S3_REF = "s3_ref"  # S3-compatible object storage
    HF_REPO_REF = "hf_repo_ref"  # HuggingFace repository


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class FolderState:
    """What the bucket folder of a script model held when it was registered.

    The server reads every file once at registration. ``POST .../workflow``
    refuses a folder whose listing is no longer the same, and the step
    refuses staged files with other contents (2026-12-18, plan step B2).
    """

    #: SHA-256 of the script.
    script_sha256: str
    #: ``rows_sha256`` of ``(name, size, SHA-256)`` of every file.
    files_sha256: str
    #: ``rows_sha256`` of ``(name, size, ETag)`` of every file, as listed.
    listing_sha256: str

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
                raise ValueError(f"folder_state.{name} is not a SHA-256")

    def to_dict(self) -> dict[str, str]:
        return {
            "script_sha256": self.script_sha256,
            "files_sha256": self.files_sha256,
            "listing_sha256": self.listing_sha256,
        }

    @classmethod
    def from_dict(cls, data: Any) -> FolderState | None:
        if data is None:
            return None
        return cls(data["script_sha256"], data["files_sha256"], data["listing_sha256"])


@dataclass
class ModelRef:
    """
    Unified model reference abstraction (U-808).

    Represents a model's location across different storage systems.
    The resolver maps this to a concrete path based on execution authority.

    Examples:
        - filesystem_path: {"type": "filesystem_path", "path": "/models/qwen-7b"}
        - pvc_ref: {"type": "pvc_ref", "pvc_name": "models-pvc", "subpath": "qwen-7b"}
        - s3_ref: {"type": "s3_ref", "bucket": "models", "key": "qwen-7b/"}
        - hf_repo_ref: {"type": "hf_repo_ref", "repo_id": "Qwen/Qwen2.5-7B-Instruct"}
    """

    ref_type: ModelRefType

    # For filesystem_path
    path: str | None = None

    # For pvc_ref
    pvc_name: str | None = None
    pvc_namespace: str | None = None
    subpath: str | None = None

    # For s3_ref
    bucket: str | None = None
    key: str | None = None
    endpoint_url: str | None = None  # For S3-compatible storage

    # For hf_repo_ref
    repo_id: str | None = None
    revision: str | None = None  # Git ref (branch, tag, commit)

    # For the s3_ref of a script model: set by the server at registration
    folder_state: FolderState | None = None

    def __post_init__(self) -> None:
        """Validate model ref after initialization."""
        if isinstance(self.ref_type, str):
            self.ref_type = ModelRefType(self.ref_type)

        # Validate required fields per type
        if self.ref_type == ModelRefType.FILESYSTEM_PATH:
            if not self.path:
                raise ValueError("filesystem_path ref requires 'path'")
        elif self.ref_type == ModelRefType.PVC_REF:
            if not self.pvc_name:
                raise ValueError("pvc_ref requires 'pvc_name'")
        elif self.ref_type == ModelRefType.S3_REF:
            if not self.bucket or not self.key:
                raise ValueError("s3_ref requires 'bucket' and 'key'")
        elif self.ref_type == ModelRefType.HF_REPO_REF and not self.repo_id:
            raise ValueError("hf_repo_ref requires 'repo_id'")

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON storage."""
        data: dict[str, Any] = {"type": self.ref_type.value}

        if self.ref_type == ModelRefType.FILESYSTEM_PATH:
            data["path"] = self.path
        elif self.ref_type == ModelRefType.PVC_REF:
            data["pvc_name"] = self.pvc_name
            if self.pvc_namespace:
                data["pvc_namespace"] = self.pvc_namespace
            if self.subpath:
                data["subpath"] = self.subpath
        elif self.ref_type == ModelRefType.S3_REF:
            data.update(self._s3_fields())
        elif self.ref_type == ModelRefType.HF_REPO_REF:
            data["repo_id"] = self.repo_id
            if self.revision:
                data["revision"] = self.revision

        return data

    def _s3_fields(self) -> dict[str, Any]:
        data: dict[str, Any] = {"bucket": self.bucket, "key": self.key}
        if self.endpoint_url:
            data["endpoint_url"] = self.endpoint_url
        if self.folder_state:
            data["folder_state"] = self.folder_state.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelRef:
        """Create from dictionary."""
        ref_type = ModelRefType(data["type"])
        return cls(
            ref_type=ref_type,
            path=data.get("path"),
            pvc_name=data.get("pvc_name"),
            pvc_namespace=data.get("pvc_namespace"),
            subpath=data.get("subpath"),
            bucket=data.get("bucket"),
            key=data.get("key"),
            endpoint_url=data.get("endpoint_url"),
            repo_id=data.get("repo_id"),
            revision=data.get("revision"),
            folder_state=FolderState.from_dict(data.get("folder_state")),
        )

    @classmethod
    def filesystem(cls, path: str) -> ModelRef:
        """Create a filesystem path reference."""
        return cls(ref_type=ModelRefType.FILESYSTEM_PATH, path=path)

    @classmethod
    def pvc(
        cls,
        pvc_name: str,
        subpath: str | None = None,
        namespace: str | None = None,
    ) -> ModelRef:
        """Create a PVC reference."""
        return cls(
            ref_type=ModelRefType.PVC_REF,
            pvc_name=pvc_name,
            pvc_namespace=namespace,
            subpath=subpath,
        )

    @classmethod
    def s3(
        cls,
        bucket: str,
        key: str,
        endpoint_url: str | None = None,
    ) -> ModelRef:
        """Create an S3 reference."""
        return cls(
            ref_type=ModelRefType.S3_REF,
            bucket=bucket,
            key=key,
            endpoint_url=endpoint_url,
        )

    @classmethod
    def huggingface(
        cls,
        repo_id: str,
        revision: str | None = None,
    ) -> ModelRef:
        """Create a HuggingFace repository reference."""
        return cls(
            ref_type=ModelRefType.HF_REPO_REF,
            repo_id=repo_id,
            revision=revision,
        )


def generate_model_id() -> str:
    """Generate a unique model ID (the form ``umrs.shared.model_ids`` knows)."""
    return f"mdl-{uuid.uuid4().hex[:12]}"


def check_model_name(name: str) -> None:
    """Refuse a new name of the id form: commands read such a word as an id."""
    refusal = id_form_refusal(name)
    if refusal:
        raise ValueError(refusal)


# ModelCapabilities is now defined in umrs.model_registry.capabilities (Phase 5).
# Re-exported above for backward compatibility.


@dataclass
class ServingProfile:
    """
    Serving configuration for a model.

    vLLM/LiteLLM fields remain the default for LLM and embedding models.
    Backend/service metadata lets UMRS select alternate serving surfaces such
    as BentoML vision without introducing a separate endpoint registry.
    """

    # Backend/service selection
    serving_backend: str | None = None  # vllm, bentoml
    service_kind: str | None = None  # openai, bentoml_vision
    launch_profiles: list[str] = field(default_factory=list)
    container_image: str | None = None
    service_port: int | None = None
    readiness_probe: str | None = None  # models, chat, http
    readiness_path: str | None = None
    invoke_base_path: str | None = None

    # vLLM parameters
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    max_model_len: int | None = None
    # Default output-token budget for this model (W5/U4, 2026-10-05): sits
    # beside max_model_len (VLLM_MAX_MODEL_LEN). Published per model in the
    # LLM proxy's /v1/models listing as ``max_output_tokens`` so clients send
    # an explicit max_tokens; None = not set (the listing then falls back to
    # the model's generation_config max_new_tokens, else null). Not passed to
    # the server launch yet — the launchers have no generation-config lane.
    max_output_tokens: int | None = None
    gpu_memory_utilization: float = 0.9
    dtype: str = "auto"
    quantization: str | None = None  # e.g., "awq", "gptq"

    # LiteLLM parameters
    served_model_name: str | None = None  # Override model name in API
    api_base: str | None = None

    # Resource hints
    min_gpu_memory_gb: float | None = None
    recommended_gpu_count: int = 1
    recommended_node_count: int = 1  # >1 for multi-node PP

    # Vision adapter hints
    vision_adapter: str | None = None
    vision_task: str | None = None
    output_format: str | None = None
    co_located: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON storage."""
        return {
            "serving_backend": self.serving_backend,
            "service_kind": self.service_kind,
            "launch_profiles": list(self.launch_profiles),
            "container_image": self.container_image,
            "service_port": self.service_port,
            "readiness_probe": self.readiness_probe,
            "readiness_path": self.readiness_path,
            "invoke_base_path": self.invoke_base_path,
            "tensor_parallel_size": self.tensor_parallel_size,
            "pipeline_parallel_size": self.pipeline_parallel_size,
            "max_model_len": self.max_model_len,
            "max_output_tokens": self.max_output_tokens,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": self.dtype,
            "quantization": self.quantization,
            "served_model_name": self.served_model_name,
            "api_base": self.api_base,
            "min_gpu_memory_gb": self.min_gpu_memory_gb,
            "recommended_gpu_count": self.recommended_gpu_count,
            "recommended_node_count": self.recommended_node_count,
            "vision_adapter": self.vision_adapter,
            "vision_task": self.vision_task,
            "output_format": self.output_format,
            "co_located": self.co_located,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServingProfile:
        """Create from dictionary."""
        raw_profiles = data.get("launch_profiles") or data.get("runtime_profiles") or []
        launch_profiles = (
            list(raw_profiles)
            if isinstance(raw_profiles, list)
            else str(raw_profiles).split()
        )
        return cls(
            serving_backend=data.get("serving_backend"),
            service_kind=data.get("service_kind"),
            launch_profiles=launch_profiles,
            container_image=data.get("container_image"),
            service_port=data.get("service_port"),
            readiness_probe=data.get("readiness_probe"),
            readiness_path=data.get("readiness_path"),
            invoke_base_path=data.get("invoke_base_path"),
            tensor_parallel_size=data.get("tensor_parallel_size", 1),
            pipeline_parallel_size=data.get("pipeline_parallel_size", 1),
            max_model_len=data.get("max_model_len"),
            max_output_tokens=data.get("max_output_tokens"),
            gpu_memory_utilization=data.get("gpu_memory_utilization", 0.9),
            dtype=data.get("dtype", "auto"),
            quantization=data.get("quantization"),
            served_model_name=data.get("served_model_name"),
            api_base=data.get("api_base"),
            min_gpu_memory_gb=data.get("min_gpu_memory_gb"),
            recommended_gpu_count=data.get("recommended_gpu_count", 1),
            recommended_node_count=data.get("recommended_node_count", 1),
            vision_adapter=data.get("vision_adapter"),
            vision_task=data.get("vision_task"),
            output_format=data.get("output_format"),
            co_located=data.get("co_located"),
        )


#: ``ModelEntry`` fields that may be given in their stored form.
_ENTRY_CONVERSIONS: tuple[tuple[str, type, Callable[[Any], Any]], ...] = (
    ("scope", str, ModelScope),
    ("model_type", str, ModelType),
    ("status", str, ModelStatus),
    ("serving_profile", dict, ServingProfile.from_dict),
    ("capabilities", dict, ModelCapabilities.from_dict),
    ("runtime_config", dict, RuntimeConfig.from_dict),
    ("script", dict, ModelScript.from_stored),
    ("execution_authority_default", str, ExecutionAuthority),
    ("model_ref", dict, ModelRef.from_dict),
)


@dataclass
class ModelEntry:
    """
    Model catalog entry (U-801).

    Represents a registered model in the UMRS model registry.
    Maps to the model_catalog_entries database table.
    """

    # Identity
    model_id: str
    name: str

    # Ownership & scope
    scope: ModelScope
    owner_id: str | None = None  # NULL for system models
    project_id: str | None = None  # NULL for system/user models

    # Storage (legacy field for backwards compatibility)
    storage_ref: str = ""  # Filesystem path; "" with a bucket folder in model_ref

    # ModelRef abstraction (U-808) - preferred over storage_ref
    model_ref: ModelRef | None = None

    # Model metadata
    model_type: ModelType = ModelType.LLM
    huggingface_id: str | None = None  # Source model on HF Hub
    description: str | None = None
    version: str | None = None

    # Serving configuration
    serving_profile: ServingProfile = field(default_factory=ServingProfile)

    # Model capabilities metadata
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)

    # Runtime configuration (schema v6 — authoritative, replaces serve.slurm derivations)
    runtime_config: RuntimeConfig = field(default_factory=RuntimeConfig)

    # The script of a science model (schema v11); None for every other type
    script: ModelScript | None = None

    # Execution authority default (U-807)
    execution_authority_default: ExecutionAuthority = ExecutionAuthority.COMPOSE

    # Status
    status: ModelStatus = ModelStatus.AVAILABLE

    # Timestamps
    created_at: datetime | None = None
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        """Validate model entry after initialization."""
        # Convert string enums and stored JSON objects if needed
        for name, raw_type, convert in _ENTRY_CONVERSIONS:
            value = getattr(self, name)
            if isinstance(value, raw_type):
                setattr(self, name, convert(value))

        # Validate scope-ownership consistency
        if self.scope == ModelScope.SYSTEM:
            if self.owner_id is not None or self.project_id is not None:
                raise ValueError("System models must have NULL owner_id and project_id")
        elif self.scope == ModelScope.PROJECT:
            if self.project_id is None:
                raise ValueError("Project models must have a project_id")
        elif self.scope == ModelScope.USER and self.owner_id is None:
            raise ValueError("User models must have an owner_id")

    @property
    def display_name(self) -> str:
        """Human-readable name with scope prefix."""
        if self.scope == ModelScope.SYSTEM:
            return f"system/{self.name}"
        elif self.scope == ModelScope.PROJECT:
            return f"project:{self.project_id}/{self.name}"
        else:
            return f"user:{self.owner_id}/{self.name}"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "model_id": self.model_id,
            "name": self.name,
            "version": self.version,
            "scope": self.scope.value,
            "owner_id": self.owner_id,
            "project_id": self.project_id,
            "storage_ref": self.storage_ref,
            "model_ref": self.model_ref.to_dict() if self.model_ref else None,
            "model_type": self.model_type.value,
            "huggingface_id": self.huggingface_id,
            "description": self.description,
            "serving_profile": self.serving_profile.to_dict(),
            "capabilities": self.capabilities.to_dict(),
            "runtime_config": self.runtime_config.to_dict(),
            "script": self.script.to_dict() if self.script else None,
            "execution_authority_default": self.execution_authority_default.value,
            "status": self.status.value,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelEntry:
        """Create from dictionary."""
        model_ref_data = data.get("model_ref")
        return cls(
            model_id=data["model_id"],
            name=data["name"],
            scope=ModelScope(data["scope"]),
            version=data.get("version"),
            owner_id=data.get("owner_id"),
            project_id=data.get("project_id"),
            storage_ref=data.get("storage_ref", ""),
            model_ref=ModelRef.from_dict(model_ref_data) if model_ref_data else None,
            model_type=ModelType(data.get("model_type", "llm")),
            huggingface_id=data.get("huggingface_id"),
            description=data.get("description"),
            serving_profile=ServingProfile.from_dict(data.get("serving_profile", {})),
            capabilities=ModelCapabilities.from_dict(data.get("capabilities", {})),
            runtime_config=RuntimeConfig.from_dict(data.get("runtime_config", {})),
            script=stored_script_or_none(data.get("script")),
            execution_authority_default=ExecutionAuthority(
                data.get("execution_authority_default", "compose")
            ),
            status=ModelStatus(data.get("status", "available")),
            created_at=(
                datetime.fromisoformat(data["created_at"])
                if data.get("created_at")
                else None
            ),
            updated_at=(
                datetime.fromisoformat(data["updated_at"])
                if data.get("updated_at")
                else None
            ),
        )

    @classmethod
    def from_row(cls, row: tuple) -> ModelEntry:
        """
        Create from database row.

        Expected column order:
        model_id, name, scope, owner_id, project_id, storage_ref,
        model_type, huggingface_id, description, serving_profile,
        status, model_ref_json, execution_authority_default,
        created_at, updated_at, capabilities, runtime_config, script
        """
        model_ref_data = row[11]  # model_ref_json
        capabilities_data = row[15] if len(row) > 15 else None
        runtime_config_data = row[16] if len(row) > 16 else None
        script_data = row[17] if len(row) > 17 else None
        return cls(
            model_id=row[0],
            name=row[1],
            scope=ModelScope(row[2]),
            owner_id=row[3],
            project_id=row[4],
            storage_ref=row[5] or "",
            model_type=ModelType(row[6]),
            huggingface_id=row[7],
            description=row[8],
            serving_profile=ServingProfile.from_dict(row[9] or {}),
            status=ModelStatus(row[10]),
            model_ref=model_ref_from_json(model_ref_data),
            execution_authority_default=execution_authority_from_row(row[12]),
            created_at=row[13],
            updated_at=row[14],
            capabilities=ModelCapabilities.from_dict(capabilities_data or {}),
            runtime_config=RuntimeConfig.from_dict(runtime_config_data or {}),
            script=stored_script_or_none(script_data),
        )


def generate_policy_id() -> str:
    """Generate a unique policy ID."""
    return f"pol-{uuid.uuid4().hex[:12]}"


@dataclass
class ModelPolicy:
    """
    Model access policy (U-805).

    Defines access control, quotas, and warm pool settings for a model.
    Used primarily for system-level models shared across projects.
    """

    # Identity
    policy_id: str
    model_name: str  # Links to model_catalog_entries.name

    # Access control
    allowed_projects: list[str] = field(default_factory=list)  # Empty = all allowed
    denied_projects: list[str] = field(default_factory=list)  # Takes precedence

    # Quota management
    max_concurrent_endpoints: int | None = None
    max_tokens_per_day: int | None = None
    priority: int = 0

    # Warm pool settings
    warm_pool_min: int = 0
    warm_pool_max: int = 0
    warm_pool_ttl_seconds: int = 3600
    enable_warm_pool: bool = False

    # System model settings
    is_system_model: bool = False
    default_serving_profile: ServingProfile = field(default_factory=ServingProfile)

    # Timestamps
    created_at: datetime | None = None
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        """Convert types after initialization."""
        if isinstance(self.default_serving_profile, dict):
            self.default_serving_profile = ServingProfile.from_dict(
                self.default_serving_profile
            )

    def is_project_allowed(self, project_id: str) -> bool:
        """
        Check if a project is allowed to use this model.

        Deny list takes precedence over allow list.
        Empty allow list means all projects are allowed (except denied).
        """
        if project_id in self.denied_projects:
            return False
        if not self.allowed_projects:
            return True  # Empty = all allowed
        return project_id in self.allowed_projects

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "policy_id": self.policy_id,
            "model_name": self.model_name,
            "allowed_projects": self.allowed_projects,
            "denied_projects": self.denied_projects,
            "max_concurrent_endpoints": self.max_concurrent_endpoints,
            "max_tokens_per_day": self.max_tokens_per_day,
            "priority": self.priority,
            "warm_pool_min": self.warm_pool_min,
            "warm_pool_max": self.warm_pool_max,
            "warm_pool_ttl_seconds": self.warm_pool_ttl_seconds,
            "enable_warm_pool": self.enable_warm_pool,
            "is_system_model": self.is_system_model,
            "default_serving_profile": self.default_serving_profile.to_dict(),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelPolicy:
        """Create from dictionary."""
        return cls(
            policy_id=data["policy_id"],
            model_name=data["model_name"],
            allowed_projects=data.get("allowed_projects", []),
            denied_projects=data.get("denied_projects", []),
            max_concurrent_endpoints=data.get("max_concurrent_endpoints"),
            max_tokens_per_day=data.get("max_tokens_per_day"),
            priority=data.get("priority", 0),
            warm_pool_min=data.get("warm_pool_min", 0),
            warm_pool_max=data.get("warm_pool_max", 0),
            warm_pool_ttl_seconds=data.get("warm_pool_ttl_seconds", 3600),
            enable_warm_pool=data.get("enable_warm_pool", False),
            is_system_model=data.get("is_system_model", False),
            default_serving_profile=ServingProfile.from_dict(
                data.get("default_serving_profile", {})
            ),
            created_at=(
                datetime.fromisoformat(data["created_at"])
                if data.get("created_at")
                else None
            ),
            updated_at=(
                datetime.fromisoformat(data["updated_at"])
                if data.get("updated_at")
                else None
            ),
        )

    @classmethod
    def from_row(cls, row: tuple) -> ModelPolicy:
        """
        Create from database row.

        Expected column order:
        policy_id, model_name, allowed_projects, denied_projects,
        max_concurrent_endpoints, max_tokens_per_day, priority,
        warm_pool_min, warm_pool_max, warm_pool_ttl_seconds, enable_warm_pool,
        is_system_model, default_serving_profile, created_at, updated_at
        """
        return cls(
            policy_id=row[0],
            model_name=row[1],
            allowed_projects=list(row[2] or []),
            denied_projects=list(row[3] or []),
            max_concurrent_endpoints=row[4],
            max_tokens_per_day=row[5],
            priority=row[6] or 0,
            warm_pool_min=row[7] or 0,
            warm_pool_max=row[8] or 0,
            warm_pool_ttl_seconds=row[9] or 3600,
            enable_warm_pool=row[10] or False,
            is_system_model=row[11] or False,
            default_serving_profile=ServingProfile.from_dict(row[12] or {}),
            created_at=row[13],
            updated_at=row[14],
        )
