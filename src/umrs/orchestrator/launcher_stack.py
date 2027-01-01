"""Serializable runtime metadata for a mini-RiVault SIF image.

A LauncherStack captures the runtime identity used to bind certifications,
preflight-validate parser availability, and generate reproducible fingerprints.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass
class LauncherStack:
    """Runtime identity of a mini-RiVault SIF image, loaded from metadata."""

    sif_path: str
    sif_sha256: str = ""

    vllm_version: str | None = None
    torch_version: str | None = None
    cuda_version: str | None = None
    python_version: str | None = None
    flashinfer_version: str | None = None
    triton_version: str | None = None

    available_tool_parsers: list[str] | None = None
    available_reasoning_parsers: list[str] | None = None

    probe_error: str | None = None

    #: Opaque fingerprint for quick equality checks.
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.fingerprint:
            self.fingerprint = self._compute_fingerprint()

    def _compute_fingerprint(self) -> str:
        """Deterministic fingerprint of this stack identity."""
        key_parts = [
            self.sif_sha256 or self.sif_path,
            self.vllm_version or "?",
            self.cuda_version or "?",
            self.flashinfer_version or "?",
            self.triton_version or "?",
            self.python_version or "?",
        ]
        raw = "|".join(key_parts)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def has_parser(self, parser_name: str) -> bool:
        """Check whether a tool-call parser is available."""
        if self.available_tool_parsers is None:
            return False  # Unknown — assume not available
        return parser_name in self.available_tool_parsers

    def has_reasoning_parser(self, parser_name: str) -> bool:
        """Check whether a reasoning parser is available."""
        if self.available_reasoning_parsers is None:
            return False
        return parser_name in self.available_reasoning_parsers

    def to_dict(self) -> dict[str, Any]:
        return {
            "sif_path": self.sif_path,
            "sif_sha256": self.sif_sha256,
            "vllm_version": self.vllm_version,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "python_version": self.python_version,
            "flashinfer_version": self.flashinfer_version,
            "triton_version": self.triton_version,
            "available_tool_parsers": self.available_tool_parsers,
            "available_reasoning_parsers": self.available_reasoning_parsers,
            "probe_error": self.probe_error,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LauncherStack:
        return cls(
            sif_path=data.get("sif_path", ""),
            sif_sha256=data.get("sif_sha256", ""),
            vllm_version=data.get("vllm_version"),
            torch_version=data.get("torch_version"),
            cuda_version=data.get("cuda_version"),
            python_version=data.get("python_version"),
            flashinfer_version=data.get("flashinfer_version"),
            triton_version=data.get("triton_version"),
            available_tool_parsers=data.get("available_tool_parsers"),
            available_reasoning_parsers=data.get("available_reasoning_parsers"),
            probe_error=data.get("probe_error"),
            fingerprint=data.get("fingerprint", ""),
        )
