"""
Model Conversion Pipeline (MM-004).

NOTE: This module defines conversion specifications and job models.
      The actual conversion backends (calling torch, auto-gptq, etc.)
      are not yet implemented. Specs are ready for integration when
      conversion execution is needed.

Supports:
- FP16/BF16 conversion
- FP8 quantization
- AWQ quantization
- GPTQ quantization
- GGUF conversion for llama.cpp

Conversions run as durable jobs via the UMRS job system.
See DEVELOPMENT_OBJECTIVES.md Section 8.1 for design details.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import re
import signal
import stat
import subprocess
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

logger = logging.getLogger(__name__)

#: Converter-supplied JSON must stay small enough to parse in memory safely.
MAX_RESULT_MANIFEST_BYTES = 1024 * 1024
#: Each converter output stream is drained concurrently and retained up to this cap.
MAX_OFFLINE_CONVERTER_OUTPUT_BYTES = 1024 * 1024

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_GIB = 1024**3
_GGUF_TYPES = frozenset(
    {
        "f16",
        "f32",
        "q2_k",
        "q3_k_l",
        "q3_k_m",
        "q3_k_s",
        "q4_0",
        "q4_1",
        "q4_k_m",
        "q4_k_s",
        "q5_0",
        "q5_1",
        "q5_k_m",
        "q5_k_s",
        "q6_k",
        "q8_0",
        "q8_k",
        "iq1_s",
        "iq1_m",
        "iq2_xxs",
        "iq2_xs",
        "iq2_s",
        "iq3_xxs",
        "iq3_s",
        "iq4_nl",
        "iq4_xs",
        "bf16",
        "tq1_0",
        "tq2_0",
    }
)
_GGUF_VOCAB_TYPES = frozenset(
    {"none", "spm", "bpe", "hfft", "wpm", "ugm", "rwkv", "plamo2"}
)


class ConversionExecutionError(RuntimeError):
    """An offline converter failure, labelled with its execution stage."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"offline conversion {stage} failed: {message}")


def _kill_converter_process_group(process: Any) -> None:
    """Kill the converter's own session, or its root process as a fallback."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except (AttributeError, NotImplementedError, OSError):
        try:
            process.kill()
        except ProcessLookupError:
            pass


class _BoundedConverterOutput(threading.Thread):
    """Drain one converter pipe while retaining at most ``limit`` bytes."""

    def __init__(self, pipe: Any, process: Any, stream_name: str, limit: int) -> None:
        super().__init__(name=f"offline-converter-{stream_name}", daemon=True)
        self._pipe = pipe
        self._process = process
        self.stream_name = stream_name
        self.limit = limit
        self._data = bytearray()
        self.overflow = False
        self.error: OSError | None = None

    def run(self) -> None:
        try:
            while chunk := self._pipe.read1(65536):
                remaining = self.limit - len(self._data)
                if remaining > 0:
                    self._data.extend(chunk[:remaining])
                if len(chunk) > remaining and not self.overflow:
                    self.overflow = True
                    _kill_converter_process_group(self._process)
        except OSError as exc:
            self.error = exc

    def text(self) -> str:
        return bytes(self._data).decode("utf-8", errors="replace")


def _is_finite_number(value: Any) -> bool:
    """Return whether ``value`` is a supported, non-boolean finite number."""
    if type(value) is int:
        return True
    return type(value) is float and math.isfinite(value)


def _validate_positive_integer(value: Any, field_name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _validated_sha256(value: Any, field_name: str) -> str:
    """Return an already-lowercase SHA-256 digest, never a normalized one."""
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must be a lowercase 64-character SHA-256 digest"
        )
    return value


def _validated_output_path(value: Any) -> str:
    """Validate an unambiguous, relative POSIX path without touching the filesystem."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("output path must be a nonempty relative POSIX path")

    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise ValueError("output path must be relative")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError(
            "output path must not contain empty, current, or parent segments"
        )
    return value


def _validated_output(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the executor-supplied identity of one output into manifest form."""
    path = _validated_output_path(entry.get("path"))
    size_bytes = entry.get("size_bytes")
    if type(size_bytes) is not int or size_bytes < 0:
        raise ValueError("output size_bytes must be a nonnegative integer")
    return {
        "path": path,
        "sha256": _validated_sha256(entry.get("sha256"), "output sha256"),
        "size_bytes": size_bytes,
    }


def _validated_unique_outputs(
    entries: Iterable[Mapping[str, Any]],
    *,
    non_mapping_error: Exception,
) -> list[dict[str, Any]]:
    """Validate a nonempty output set with unique relative paths."""
    entries = list(entries)
    if not entries:
        raise ValueError("conversion result manifest requires at least one output")

    validated_outputs = []
    seen_paths = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise non_mapping_error
        output = _validated_output(entry)
        if output["path"] in seen_paths:
            raise ValueError(f"duplicate conversion output path: {output['path']}")
        seen_paths.add(output["path"])
        validated_outputs.append(output)
    return validated_outputs


def _walks_without_links() -> bool:
    """Whether this platform opens a path part by part and refuses links."""
    return hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd


def _open_beneath(output_root: Path, relative_path: str) -> int:
    """Open an output by walking from ``output_root``; no part may be a link."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    parts = PurePosixPath(relative_path).parts
    fd = os.open(output_root, flags | os.O_DIRECTORY)
    for depth, part in enumerate(parts, start=1):
        parent = fd
        try:
            kind = os.O_DIRECTORY if depth < len(parts) else 0
            fd = os.open(part, flags | kind, dir_fd=parent)
        finally:
            os.close(parent)
    return fd


def _open_and_recheck(output_root: Path, relative_path: str) -> int:
    """Without a link-refusing walk: open, then see that the path, checked
    again, still names the opened file."""
    fd = os.open(output_root / relative_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        path = _validated_output_file(output_root, relative_path)
        if not os.path.samestat(os.lstat(path), os.fstat(fd)):
            raise ValueError(f"output {relative_path!r} changed while it was opened")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_output(output_root: Path, relative_path: str) -> int:
    """A descriptor of an output beneath ``output_root``, never of a link's
    target. Links above the root are the caller's (linked home and data paths
    are common), so the root is given resolved."""
    if not _walks_without_links():
        return _open_and_recheck(output_root, relative_path)
    try:
        return _open_beneath(output_root, relative_path)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ValueError(
                f"output {relative_path!r} contains a symbolic link"
            ) from exc
        raise


def _file_sha256_and_size(output_root: Path, relative_path: str) -> tuple[str, int]:
    """Hash an output while streaming it, and count the bytes that were read.

    The file is checked through its open descriptor: what was checked is what
    is read, whatever happens to its name meanwhile.
    """
    digest = hashlib.sha256()
    size_bytes = 0
    with os.fdopen(_open_output(output_root, relative_path), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"output {relative_path!r} is not a regular file")
        if info.st_nlink != 1:
            raise ValueError(f"output {relative_path!r} must not have multiple hard links")
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size_bytes += len(chunk)
    return digest.hexdigest(), size_bytes


def _validated_output_file(output_root: Path, relative_path: str) -> Path:
    """Reject links and non-regular outputs before resolving or reading them."""
    path = output_root
    for part in PurePosixPath(relative_path).parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"output {relative_path!r} contains a symbolic link")
    if path.exists() and not path.is_file():
        raise ValueError(f"output {relative_path!r} is not a regular file")
    if path.exists() and path.stat().st_nlink != 1:
        raise ValueError(f"output {relative_path!r} must not have multiple hard links")
    return path


class ConversionType(Enum):
    """Supported model conversion types."""

    # Precision conversions
    FP32_TO_FP16 = "fp32_to_fp16"
    FP32_TO_BF16 = "fp32_to_bf16"
    FP16_TO_FP8 = "fp16_to_fp8"

    # Quantization
    AWQ = "awq"  # 4-bit Activation-aware Weight Quantization
    GPTQ = "gptq"  # 4-bit GPTQ quantization
    GGUF = "gguf"  # llama.cpp format
    GGUF_Q4_K_M = "gguf_q4_k_m"  # Specific GGUF quantization
    GGUF_Q5_K_M = "gguf_q5_k_m"
    GGUF_Q8_0 = "gguf_q8_0"

    # Adapter merging
    MERGE_LORA = "merge_lora"
    MERGE_QLORA = "merge_qlora"

    # Format conversions
    SAFETENSORS = "safetensors"  # Convert to safetensors format


class ConversionStatus(Enum):
    """Status of a conversion job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ConversionConfig:
    """
    Configuration for model conversion.

    Specifies conversion parameters based on type.
    """

    conversion_type: ConversionType

    # Common parameters
    output_name: str | None = None  # Override output model name
    keep_original: bool = True  # Keep source model after conversion

    # Quantization parameters
    bits: int = 4  # For AWQ/GPTQ: 4 or 8
    group_size: int = 128  # Quantization group size
    use_exllama: bool = True  # Use exllama kernels for faster inference
    desc_act: bool = False  # Order activations by decreasing order

    # AWQ specific
    awq_version: str = "gemm"  # "gemm" or "gemv"

    # GPTQ specific
    gptq_damp_percent: float = 0.01  # Dampening percentage
    gptq_sym: bool = True  # Symmetric quantization

    # GGUF specific
    gguf_type: str = "q4_k_m"  # Quantization type for GGUF
    gguf_vocab_type: str | None = None  # Override vocab type

    # LoRA merge parameters
    lora_adapter_path: str | None = None
    lora_scale: float = 1.0

    # Resource requirements
    gpu_required: bool = True
    min_gpu_memory_gb: float = 24.0
    estimated_time_minutes: int = 60

    def validate(self) -> None:
        """Validate this specification without performing any conversion work.

        Validation is deliberately explicit rather than a dataclass
        ``__post_init__`` hook: callers can still build a specification before
        choosing the boundary at which it is consumed.
        """
        ConversionPipeline._validate_conversion_parameters(self)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for job spec."""
        self.validate()
        return {
            "conversion_type": self.conversion_type.value,
            "output_name": self.output_name,
            "keep_original": self.keep_original,
            "bits": self.bits,
            "group_size": self.group_size,
            "use_exllama": self.use_exllama,
            "desc_act": self.desc_act,
            "awq_version": self.awq_version,
            "gptq_damp_percent": self.gptq_damp_percent,
            "gptq_sym": self.gptq_sym,
            "gguf_type": self.gguf_type,
            "gguf_vocab_type": self.gguf_vocab_type,
            "lora_adapter_path": self.lora_adapter_path,
            "lora_scale": self.lora_scale,
            "gpu_required": self.gpu_required,
            "min_gpu_memory_gb": self.min_gpu_memory_gb,
            "estimated_time_minutes": self.estimated_time_minutes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConversionConfig:
        """Create from dictionary."""
        try:
            conversion_type = ConversionType(data["conversion_type"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("conversion_type must be a supported conversion type") from exc
        config = cls(
            conversion_type=conversion_type,
            output_name=data.get("output_name"),
            keep_original=data.get("keep_original", True),
            bits=data.get("bits", 4),
            group_size=data.get("group_size", 128),
            use_exllama=data.get("use_exllama", True),
            desc_act=data.get("desc_act", False),
            awq_version=data.get("awq_version", "gemm"),
            gptq_damp_percent=data.get("gptq_damp_percent", 0.01),
            gptq_sym=data.get("gptq_sym", True),
            gguf_type=data.get("gguf_type", "q4_k_m"),
            gguf_vocab_type=data.get("gguf_vocab_type"),
            lora_adapter_path=data.get("lora_adapter_path"),
            lora_scale=data.get("lora_scale", 1.0),
            gpu_required=data.get("gpu_required", True),
            min_gpu_memory_gb=data.get("min_gpu_memory_gb", 24.0),
            estimated_time_minutes=data.get("estimated_time_minutes", 60),
        )
        config.validate()
        return config

    def estimate_resources(
        self,
        source_size_bytes: int,
        parameter_count: int,
    ) -> dict[str, Any]:
        """Estimate resources using the pipeline's deterministic planning model."""
        return ConversionPipeline.estimate_resources(
            self,
            source_size_bytes=source_size_bytes,
            parameter_count=parameter_count,
        )


@dataclass
class ConversionJob:
    """
    Model conversion job specification.

    Submitted as a durable job to UMRS job system.
    """

    job_id: str
    source_model_id: str
    source_storage_ref: str
    target_storage_ref: str
    config: ConversionConfig

    # Ownership
    project_id: str
    user_id: str

    # Status
    status: ConversionStatus = ConversionStatus.PENDING
    progress_percent: int = 0
    error_message: str | None = None

    # Result
    output_model_id: str | None = None
    output_size_bytes: int | None = None

    # Timestamps
    created_at: datetime = field(default_factory=datetime.now)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "job_id": self.job_id,
            "source_model_id": self.source_model_id,
            "source_storage_ref": self.source_storage_ref,
            "target_storage_ref": self.target_storage_ref,
            "config": self.config.to_dict(),
            "project_id": self.project_id,
            "user_id": self.user_id,
            "status": self.status.value,
            "progress_percent": self.progress_percent,
            "error_message": self.error_message,
            "output_model_id": self.output_model_id,
            "output_size_bytes": self.output_size_bytes,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat()
            if self.completed_at
            else None,
        }


class ConversionPipeline:
    """
    Model conversion pipeline orchestrator.

    Validates conversion requests and generates job specifications.
    """

    # Conversion compatibility matrix
    SUPPORTED_CONVERSIONS = {
        ConversionType.FP32_TO_FP16: {
            "source_formats": ["fp32"],
            "requires_gpu": False,
        },
        ConversionType.FP32_TO_BF16: {
            "source_formats": ["fp32"],
            "requires_gpu": False,
        },
        ConversionType.FP16_TO_FP8: {
            "source_formats": ["fp16", "bf16"],
            "requires_gpu": True,
        },
        ConversionType.AWQ: {"source_formats": ["fp16", "bf16"], "requires_gpu": True},
        ConversionType.GPTQ: {"source_formats": ["fp16", "bf16"], "requires_gpu": True},
        ConversionType.GGUF: {
            "source_formats": ["fp16", "bf16", "fp32"],
            "requires_gpu": False,
        },
        ConversionType.GGUF_Q4_K_M: {
            "source_formats": ["fp16", "bf16"],
            "requires_gpu": False,
        },
        ConversionType.GGUF_Q5_K_M: {
            "source_formats": ["fp16", "bf16"],
            "requires_gpu": False,
        },
        ConversionType.GGUF_Q8_0: {
            "source_formats": ["fp16", "bf16"],
            "requires_gpu": False,
        },
        ConversionType.MERGE_LORA: {"source_formats": ["*"], "requires_gpu": True},
        ConversionType.MERGE_QLORA: {"source_formats": ["*"], "requires_gpu": True},
        ConversionType.SAFETENSORS: {"source_formats": ["*"], "requires_gpu": False},
    }

    # Size reduction estimates
    SIZE_MULTIPLIERS = {
        ConversionType.FP32_TO_FP16: 0.5,
        ConversionType.FP32_TO_BF16: 0.5,
        ConversionType.FP16_TO_FP8: 0.5,
        ConversionType.AWQ: 0.25,  # 4-bit
        ConversionType.GPTQ: 0.25,  # 4-bit
        ConversionType.GGUF_Q4_K_M: 0.28,
        ConversionType.GGUF_Q5_K_M: 0.35,
        ConversionType.GGUF_Q8_0: 0.55,
    }

    @classmethod
    def validate_conversion(
        cls,
        conversion_type: ConversionType | ConversionConfig,
        source_format: str | None = None,
    ) -> bool:
        """Validate conversion compatibility and any supplied parameters."""
        if isinstance(conversion_type, ConversionConfig):
            config = conversion_type
            conversion_type = config.conversion_type
            cls._validate_conversion_parameters(config)
            if conversion_type in {
                ConversionType.MERGE_LORA,
                ConversionType.MERGE_QLORA,
            }:
                cls._validate_lora_adapter_path(config)

        if conversion_type not in cls.SUPPORTED_CONVERSIONS:
            return False

        spec = cls.SUPPORTED_CONVERSIONS[conversion_type]
        if source_format and spec["source_formats"] != ["*"]:
            if source_format not in spec["source_formats"]:
                return False

        return True

    @classmethod
    def _validate_conversion_parameters(cls, config: ConversionConfig) -> None:
        """Reject parameters that cannot produce a meaningful command."""
        if not isinstance(config.conversion_type, ConversionType):
            raise ValueError("conversion_type must be a ConversionType")  # noqa: TRY004
        cls._validate_resource_parameters(config)
        if config.conversion_type in [ConversionType.AWQ, ConversionType.GPTQ]:
            cls._validate_quantization_parameters(config)
        elif config.conversion_type in {
            ConversionType.GGUF,
            ConversionType.GGUF_Q4_K_M,
            ConversionType.GGUF_Q5_K_M,
            ConversionType.GGUF_Q8_0,
        }:
            cls._validate_gguf_parameters(config)
        elif config.conversion_type in {
            ConversionType.MERGE_LORA,
            ConversionType.MERGE_QLORA,
        }:
            cls._validate_lora_parameters(config)

    @staticmethod
    def _validate_resource_parameters(config: ConversionConfig) -> None:
        """Validate resource limits independently of conversion-specific fields."""
        if not isinstance(config.keep_original, bool):
            raise ValueError("keep_original must be a boolean")  # noqa: TRY004
        if not isinstance(config.gpu_required, bool):
            raise ValueError("gpu_required must be a boolean")  # noqa: TRY004
        if not _is_finite_number(config.min_gpu_memory_gb) or config.min_gpu_memory_gb <= 0:
            raise ValueError("min_gpu_memory_gb must be positive and finite")
        if (
            type(config.estimated_time_minutes) is not int
            or config.estimated_time_minutes <= 0
        ):
            raise ValueError("estimated_time_minutes must be a positive integer")

    @staticmethod
    def _validate_quantization_parameters(config: ConversionConfig) -> None:
        if type(config.bits) is not int or config.bits not in {4, 8}:
            raise ValueError("AWQ/GPTQ bits must be 4 or 8")
        if (
            type(config.group_size) is not int
            or config.group_size <= 0
        ):
            raise ValueError("AWQ/GPTQ group_size must be positive")
        if not isinstance(config.use_exllama, bool):
            raise ValueError("use_exllama must be a boolean")  # noqa: TRY004
        if not isinstance(config.desc_act, bool):
            raise ValueError("desc_act must be a boolean")  # noqa: TRY004

        if config.conversion_type == ConversionType.GPTQ:
            ConversionPipeline._validate_gptq_parameters(config)
        elif config.conversion_type == ConversionType.AWQ:
            ConversionPipeline._validate_awq_parameters(config)

    @staticmethod
    def _validate_awq_parameters(config: ConversionConfig) -> None:
        if not isinstance(config.awq_version, str) or config.awq_version not in {
            "gemm",
            "gemv",
        }:
            raise ValueError("awq_version must be 'gemm' or 'gemv'")

    @staticmethod
    def _validate_gptq_parameters(config: ConversionConfig) -> None:
        if (
            not _is_finite_number(config.gptq_damp_percent)
            or not 0 < config.gptq_damp_percent <= 1
        ):
            raise ValueError("gptq_damp_percent must be finite and in the range (0, 1]")
        if not isinstance(config.gptq_sym, bool):
            raise ValueError("gptq_sym must be a boolean")  # noqa: TRY004

    @staticmethod
    def _validate_gguf_parameters(config: ConversionConfig) -> None:
        if not isinstance(config.gguf_type, str) or config.gguf_type not in _GGUF_TYPES:
            raise ValueError("gguf_type is not a supported GGUF quantization type")
        if (
            config.gguf_vocab_type is not None
            and (
                not isinstance(config.gguf_vocab_type, str)
                or config.gguf_vocab_type not in _GGUF_VOCAB_TYPES
            )
        ):
            raise ValueError("gguf_vocab_type is not a supported GGUF vocabulary type")

    @staticmethod
    def _validate_lora_parameters(config: ConversionConfig) -> None:
        if not _is_finite_number(config.lora_scale) or config.lora_scale <= 0:
            raise ValueError("lora_scale must be positive and finite")

    @staticmethod
    def _validate_lora_adapter_path(config: ConversionConfig) -> None:
        """Require an adapter only when generating a merge command."""
        if not config.lora_adapter_path:
            raise ValueError("MERGE_LORA requires an adapter path")

    @classmethod
    def estimate_output_size(
        cls,
        conversion_type: ConversionType,
        source_size_bytes: int,
    ) -> int:
        """Estimate output model size after conversion."""
        multiplier = cls.SIZE_MULTIPLIERS.get(conversion_type, 1.0)
        return int(source_size_bytes * multiplier)

    @classmethod
    def estimate_time(
        cls,
        conversion_type: ConversionType,
        source_size_gb: float,
    ) -> int:
        """Estimate conversion time in minutes."""
        base_times = {
            ConversionType.FP32_TO_FP16: 5,
            ConversionType.AWQ: 60,
            ConversionType.GPTQ: 120,
            ConversionType.GGUF: 30,
            ConversionType.MERGE_LORA: 10,
        }
        base = base_times.get(conversion_type, 30)
        # Scale roughly with model size
        return int(base * (source_size_gb / 10.0))

    @classmethod
    def _estimate_output_size_for_config(
        cls,
        conversion_type: ConversionType,
        source_size_bytes: int,
        config: ConversionConfig | None,
    ) -> int:
        """Apply the configured quantization width to the legacy size model."""
        if config and conversion_type in {ConversionType.AWQ, ConversionType.GPTQ}:
            if config.bits == 8:
                return source_size_bytes // 2
        try:
            return cls.estimate_output_size(conversion_type, source_size_bytes)
        except OverflowError:
            # Avoid float conversion overflow for otherwise valid large integers.
            multiplier = cls.SIZE_MULTIPLIERS.get(conversion_type, 1.0)
            return int(source_size_bytes * Fraction(str(multiplier)))

    @classmethod
    def _estimate_gpu_requirements(
        cls,
        conversion_type: ConversionType,
        config: ConversionConfig | None,
        estimated_memory_gb: int,
    ) -> tuple[bool, float | int]:
        """Combine backend requirements with configured resource lower bounds."""
        backend_requires_gpu = bool(
            cls.SUPPORTED_CONVERSIONS[conversion_type]["requires_gpu"]
        )
        requires_gpu = backend_requires_gpu or bool(config and config.gpu_required)
        configured_memory = config.min_gpu_memory_gb if config else 0
        min_gpu_memory_gb = (
            max(configured_memory, estimated_memory_gb) if requires_gpu else 0.0
        )
        return requires_gpu, min_gpu_memory_gb

    @staticmethod
    def _estimate_conversion_minutes(
        conversion_type: ConversionType,
        source_size_bytes: int,
        output_size: int,
        working_copy_bytes: int,
        config: ConversionConfig | None,
    ) -> tuple[int, int]:
        """Return the scaled estimate and its base rate."""
        base_times = {
            ConversionType.FP32_TO_FP16: 5,
            ConversionType.AWQ: 60,
            ConversionType.GPTQ: 120,
            ConversionType.GGUF: 30,
            ConversionType.MERGE_LORA: 10,
        }
        base_minutes = base_times.get(conversion_type, 30)
        working_set_bytes = source_size_bytes + output_size + working_copy_bytes
        estimated_minutes = max(
            1,
            (base_minutes * working_set_bytes + 10 * _GIB - 1) // (10 * _GIB),
        )
        if config:
            estimated_minutes = max(estimated_minutes, config.estimated_time_minutes)
        return estimated_minutes, base_minutes

    @classmethod
    def estimate_resources(
        cls,
        conversion_type: ConversionType | ConversionConfig,
        source_size_bytes: int,
        parameter_count: int,
    ) -> dict[str, Any]:
        """Return a deterministic planning estimate, without executing a conversion.

        ``source_size_bytes`` is the input artifact size and ``parameter_count``
        is the number of model parameters; both are required so this method never
        inspects a model or its storage.  The memory model retains an FP32 working
        copy (four bytes per parameter), the input and estimated output, a 20%
        safety margin, and 2 GiB of fixed overhead.  Time scales with the sum
        of the input, estimated output and working-copy bytes using the existing
        per-conversion base rates (10 GiB per base-rate unit).  Config-based
        AWQ/GPTQ estimates use one-half of the source size for 8-bit output and
        the legacy one-quarter model for 4-bit output.  These are conservative
        planning assumptions, not measured hardware performance.

        When a config is supplied, its resource values are lower bounds and its
        ``gpu_required`` flag is honored in addition to the backend requirement.
        A type-only estimate uses the backend's GPU requirement and defaults.
        """
        config = conversion_type if isinstance(conversion_type, ConversionConfig) else None
        if config is not None:
            config.validate()
            conversion_type = config.conversion_type
        if not isinstance(conversion_type, ConversionType):
            raise ValueError("conversion_type must be a ConversionType")  # noqa: TRY004
        if conversion_type not in cls.SUPPORTED_CONVERSIONS:
            raise ValueError(f"unsupported conversion_type: {conversion_type.value}")
        _validate_positive_integer(source_size_bytes, "source_size_bytes")
        _validate_positive_integer(parameter_count, "parameter_count")

        output_size = cls._estimate_output_size_for_config(
            conversion_type, source_size_bytes, config
        )
        working_copy_bytes = parameter_count * 4
        memory_bytes = (
            (source_size_bytes + output_size + working_copy_bytes) * 6 + 4
        ) // 5 + 2 * _GIB
        estimated_memory_gb = max(1, (memory_bytes + _GIB - 1) // _GIB)
        requires_gpu, min_gpu_memory_gb = cls._estimate_gpu_requirements(
            conversion_type, config, estimated_memory_gb
        )
        estimated_minutes, base_minutes = cls._estimate_conversion_minutes(
            conversion_type,
            source_size_bytes,
            output_size,
            working_copy_bytes,
            config,
        )

        return {
            "requires_gpu": requires_gpu,
            "gpu_required": requires_gpu,
            "estimated_memory_gb": estimated_memory_gb,
            "min_gpu_memory_gb": min_gpu_memory_gb,
            "estimated_time_minutes": estimated_minutes,
            "estimated_output_size_bytes": output_size,
            "assumptions": {
                "source_size_bytes": source_size_bytes,
                "parameter_count": parameter_count,
                "working_copy_bytes_per_parameter": 4,
                "memory_safety_factor": 1.2,
                "fixed_overhead_gib": 2,
                "time_base_minutes_per_10_gib": base_minutes,
                "hardware_performance_measured": False,
            },
        }

    @classmethod
    def validate_result_manifest(
        cls,
        manifest: Any,
        config: ConversionConfig,
        source_sha256: str,
    ) -> None:
        """Validate a decoded offline manifest without reading its output files.

        The typed builder supplies the expected fields and values. Comparing
        JSON types as well as values prevents ``True == 1`` and ``1 == 1.0``
        from accepting a manifest that does not match that contract.
        """
        if not isinstance(manifest, Mapping):
            raise ValueError("result manifest must be a JSON object")  # noqa: TRY004
        try:
            expected = cls.build_result_manifest(
                config, source_sha256, manifest.get("outputs", ())
            )
        except TypeError as exc:
            raise ValueError(f"manifest.outputs is invalid: {exc}") from exc
        cls._validate_manifest_json_value(manifest, expected, "manifest")

    @classmethod
    def _validate_manifest_json_value(
        cls, actual: Any, expected: Any, field_name: str
    ) -> None:
        """Compare one manifest value without Python's numeric type coercion."""
        if type(actual) is not type(expected):
            raise ValueError(
                f"{field_name} must be {type(expected).__name__}, "
                f"not {type(actual).__name__}"
            )
        if isinstance(expected, dict):
            if actual.keys() != expected.keys():
                raise ValueError(f"{field_name} fields do not match the manifest")
            for key, expected_value in expected.items():
                cls._validate_manifest_json_value(
                    actual[key], expected_value, f"{field_name}.{key}"
                )
            return
        if isinstance(expected, list):
            if len(actual) != len(expected):
                raise ValueError(f"{field_name} must contain {len(expected)} items")
            for index, expected_value in enumerate(expected):
                cls._validate_manifest_json_value(
                    actual[index], expected_value, f"{field_name}[{index}]"
                )
            return
        if actual != expected:
            raise ValueError(f"{field_name} does not match the expected value")

    @staticmethod
    def build_result_manifest(
        config: ConversionConfig,
        source_sha256: str,
        outputs: Iterable[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Build the deterministic acceptance record for an offline conversion.

        The eventual executor measures and supplies all digests and sizes. This
        builder only validates those values; it does not execute a conversion or
        read either the source model or any output file.
        """
        config.validate()
        try:
            entries = list(outputs)
        except TypeError as exc:
            raise ValueError("outputs must be an iterable of mappings") from exc
        validated_outputs = _validated_unique_outputs(
            entries,
            non_mapping_error=ValueError("each conversion output must be a mapping"),
        )

        validated_outputs.sort(key=lambda output: output["path"])
        return {
            "schema_version": 1,
            "config": config.to_dict(),
            "source_sha256": _validated_sha256(source_sha256, "source_sha256"),
            "outputs": validated_outputs,
        }

    @classmethod
    def verify_result_manifest(
        cls,
        manifest: Mapping[str, Any],
        output_root: str | Path,
        expected_source_sha256: str,
    ) -> None:
        """Verify the source identity and every output below ``output_root``."""
        expected_source_sha256 = _validated_sha256(
            expected_source_sha256,
            "expected_source_sha256",
        )
        if manifest.get("source_sha256") != expected_source_sha256:
            raise ValueError(
                "manifest source_sha256 does not match the expected source"
            )

        root = Path(output_root).resolve()
        outputs = manifest.get("outputs")
        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Iterable):
            raise TypeError("manifest outputs must be an iterable of mappings")
        validated_outputs = _validated_unique_outputs(
            outputs,
            non_mapping_error=TypeError("each manifest output must be a mapping"),
        )
        for output in validated_outputs:
            relative_path = output["path"]
            path = _validated_output_file(root, relative_path).resolve()
            if not path.is_relative_to(root):
                raise ValueError(
                    f"output {relative_path!r} is outside the output root"
                )
            try:
                actual_sha256, actual_size = _file_sha256_and_size(
                    root, relative_path
                )
            except FileNotFoundError as exc:
                raise ValueError(f"output {relative_path!r} is missing") from exc
            if actual_sha256 != output["sha256"]:
                raise ValueError(
                    f"output {relative_path!r} sha256 digest mismatch: expected "
                    f"{output['sha256']}, got {actual_sha256}"
                )
            if actual_size != output["size_bytes"]:
                raise ValueError(
                    f"output {relative_path!r} size mismatch: expected "
                    f"{output['size_bytes']}, got {actual_size}"
                )

    @classmethod
    def generate_container_command(cls, config: ConversionConfig) -> list[str]:
        """Generate container command for conversion."""
        cls.validate_conversion(config)
        base_cmd = ["python", "-m", "model_converter"]

        if config.conversion_type == ConversionType.AWQ:
            return base_cmd + [
                "awq",
                "--bits",
                str(config.bits),
                "--group-size",
                str(config.group_size),
                "--version",
                config.awq_version,
            ]
        elif config.conversion_type == ConversionType.GPTQ:
            return base_cmd + [
                "gptq",
                "--bits",
                str(config.bits),
                "--group-size",
                str(config.group_size),
                "--damp-percent",
                str(config.gptq_damp_percent),
                "--sym" if config.gptq_sym else "--asym",
            ]
        elif config.conversion_type in [
            ConversionType.GGUF,
            ConversionType.GGUF_Q4_K_M,
            ConversionType.GGUF_Q5_K_M,
            ConversionType.GGUF_Q8_0,
        ]:
            return base_cmd + [
                "gguf",
                "--type",
                config.gguf_type,
            ]
        elif config.conversion_type in {
            ConversionType.MERGE_LORA,
            ConversionType.MERGE_QLORA,
        }:
            return base_cmd + cls._merge_command_arguments(config)
        elif config.conversion_type == ConversionType.FP32_TO_FP16:
            return base_cmd + ["fp16"]
        elif config.conversion_type == ConversionType.FP32_TO_BF16:
            return base_cmd + ["bf16"]
        else:
            return base_cmd + [config.conversion_type.value]

    @staticmethod
    def _merge_command_arguments(config: ConversionConfig) -> list[str]:
        if config.conversion_type == ConversionType.MERGE_LORA:
            return [
                "merge-lora",
                "--adapter",
                config.lora_adapter_path or "",
                "--scale",
                str(config.lora_scale),
            ]
        return [
            "merge_qlora",
            "--adapter_path",
            config.lora_adapter_path or "",
            "--lora_scale",
            str(config.lora_scale),
        ]

    @classmethod
    def generate_offline_command(
        cls,
        config: ConversionConfig,
        *,
        source_path: str | Path,
        output_dir: str | Path,
        source_sha256: str,
        converter_executable: str | Path | None = None,
    ) -> list[str]:
        """Build an offline converter argv without executing it or touching files."""
        if not isinstance(converter_executable, (str, Path)) or not str(
            converter_executable
        ).strip():
            raise ValueError("an explicit converter_executable is required")

        conversion_args = cls.generate_container_command(config)[3:]
        output_flag = "--output"
        if config.conversion_type == ConversionType.MERGE_QLORA:
            output_flag = "--output_path"
        digest = _validated_sha256(source_sha256, "source_sha256")
        if not isinstance(source_path, (str, Path)) or not str(source_path).strip():
            raise ValueError("source_path must be a non-empty local path")
        if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
            raise ValueError("output_dir must be a non-empty local path")

        return [
            str(converter_executable),
            *conversion_args,
            "--input",
            str(source_path),
            output_flag,
            str(output_dir),
            "--source-sha256",
            digest,
            "--result-manifest",
            str(Path(output_dir) / "result_manifest.json"),
        ]

    @classmethod
    def execute_offline(
        cls,
        config: ConversionConfig,
        *,
        source_path: str | Path,
        output_dir: str | Path,
        source_sha256: str,
        converter_executable: str | Path | None = None,
        timeout_seconds: float = 300.0,
        runner: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Run a converter and return only its strictly verified result manifest."""
        cls._validate_offline_execution(converter_executable, timeout_seconds, runner)
        try:
            if not cls.validate_conversion(config):
                raise ValueError("unsupported conversion type")
            command = cls.generate_offline_command(
                config,
                source_path=source_path,
                output_dir=output_dir,
                source_sha256=source_sha256,
                converter_executable=converter_executable,
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ConversionExecutionError("validation", str(exc)) from exc
        cls._verify_source_digest(source_path, source_sha256)
        run = runner if runner is not None else cls._run_offline_converter
        try:
            completed = run(command, timeout=timeout_seconds)
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            raise ConversionExecutionError(
                "timeout", f"converter exceeded {timeout_seconds} seconds"
            ) from exc
        except Exception as exc:
            raise ConversionExecutionError("execution", str(exc)) from exc

        returncode = getattr(completed, "returncode", None)
        if type(returncode) is not int:
            raise ConversionExecutionError(
                "execution", "converter runner returned no integer exit status"
            )
        if returncode != 0:
            raise ConversionExecutionError(
                "execution", f"converter exited with status {returncode}"
            )
        manifest_path = Path(output_dir) / "result_manifest.json"
        return cls._read_verified_offline_manifest(
            manifest_path, output_dir, config, source_sha256
        )

    @staticmethod
    def _verify_source_digest(source_path: str | Path, expected_sha256: str) -> None:
        """Verify the source bytes before allowing a converter to consume them."""
        source = Path(source_path)
        if source.is_symlink():
            raise ConversionExecutionError(
                "source_verification", "source file must not be a symbolic link"
            )
        digest = hashlib.sha256()
        try:
            with source.open("rb") as source_file:
                for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                    digest.update(chunk)
        except (OSError, ValueError) as exc:
            raise ConversionExecutionError(
                "source_verification", f"source file is unreadable: {exc}"
            ) from exc
        if digest.hexdigest() != expected_sha256:
            raise ConversionExecutionError(
                "source_verification",
                "source_sha256 does not match the source file contents",
            )

    @classmethod
    def _read_verified_offline_manifest(
        cls,
        manifest_path: Path,
        output_dir: str | Path,
        config: ConversionConfig,
        source_sha256: str,
    ) -> dict[str, Any]:
        """Accept a converter result only after its manifest and files verify."""
        try:
            if manifest_path.is_symlink():
                raise ConversionExecutionError(
                    "manifest", "result manifest must not be a symbolic link"
                )
            if manifest_path.stat().st_size > MAX_RESULT_MANIFEST_BYTES:
                raise ConversionExecutionError(
                    "manifest",
                    f"result manifest exceeds {MAX_RESULT_MANIFEST_BYTES} bytes",
                )
            # The extra byte also detects growth or replacement after stat.
            with manifest_path.open("rb") as stream:
                raw_manifest = stream.read(MAX_RESULT_MANIFEST_BYTES + 1)
            if len(raw_manifest) > MAX_RESULT_MANIFEST_BYTES:
                raise ConversionExecutionError(
                    "manifest",
                    f"result manifest exceeds {MAX_RESULT_MANIFEST_BYTES} bytes",
                )
            manifest = json.loads(raw_manifest.decode("utf-8"))
        except ConversionExecutionError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ConversionExecutionError(
                "manifest", f"result manifest is missing or unreadable: {exc}"
            ) from exc
        try:
            cls.validate_result_manifest(manifest, config, source_sha256)
        except (TypeError, ValueError) as exc:
            raise ConversionExecutionError("manifest", str(exc)) from exc
        try:
            cls.verify_result_manifest(manifest, output_dir, source_sha256)
        except (OSError, TypeError, ValueError) as exc:
            raise ConversionExecutionError("output_verification", str(exc)) from exc
        return manifest

    @staticmethod
    def _validate_offline_execution(
        converter_executable: str | Path | None,
        timeout_seconds: float,
        runner: Callable[..., Any] | None,
    ) -> None:
        if not isinstance(converter_executable, (str, Path)) or not str(
            converter_executable
        ).strip():
            raise ConversionExecutionError(
                "configuration", "an explicit converter_executable is required"
            )
        if not _is_finite_number(timeout_seconds) or timeout_seconds <= 0:
            raise ConversionExecutionError(
                "configuration", "timeout_seconds must be positive and finite"
            )
        if runner is not None and not callable(runner):
            raise ConversionExecutionError("configuration", "runner must be callable")

    @staticmethod
    def _run_offline_converter(command: list[str], *, timeout: float) -> Any:
        with subprocess.Popen(
            command,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            start_new_session=True,
        ) as process:
            readers = [
                _BoundedConverterOutput(
                    getattr(process, name), process, name, MAX_OFFLINE_CONVERTER_OUTPUT_BYTES
                )
                for name in ("stdout", "stderr")
            ]
            for reader in readers:
                reader.start()
            try:
                returncode = process.wait(timeout=timeout)
            except BaseException:
                _kill_converter_process_group(process)
                process.wait()
                raise
            finally:
                for reader in readers:
                    reader.join()
                process.stdout.close()
                process.stderr.close()
            for reader in readers:
                if reader.overflow:
                    raise ConversionExecutionError(
                        "execution",
                        f"converter {reader.stream_name} exceeds {reader.limit} bytes",
                    )
                if reader.error is not None:
                    raise ConversionExecutionError(
                        "execution", f"converter {reader.stream_name} capture failed: {reader.error}"
                    )
        return subprocess.CompletedProcess(
            command,
            returncode,
            stdout=readers[0].text(),
            stderr=readers[1].text(),
        )
