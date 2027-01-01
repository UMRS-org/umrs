"""Rendering helpers for legacy Slurm/Singularity Mini-RiVault jobs."""

from __future__ import annotations

from typing import Any

from .base import OrchestratorConfig


def render_sbatch_script(
    cfg: OrchestratorConfig,
    model_path: str,
    **kwargs: Any,
) -> str:
    """Refuse the retired Singularity Mini-RiVault script (ADR-061)."""
    raise RuntimeError(
        "Legacy Slurm Singularity script rendering is retired (ADR-061): "
        "use the supported wrapper-job or Slurm-Podman submission path."
    )


def module_load_lines(modules: list[str]) -> str:
    """Render configured module loads for the Slurm script."""
    if not modules:
        return "# No site modules configured"
    return "\n".join(f"module load {module} 2>/dev/null || true" for module in modules)
