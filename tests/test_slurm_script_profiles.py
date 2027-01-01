"""Tests for legacy Slurm script rendering helpers."""

from __future__ import annotations

import inspect

import pytest
from umrs.orchestrator import slurm_script
from umrs.orchestrator.base import OrchestratorConfig
from umrs.orchestrator.slurm_script import module_load_lines, render_sbatch_script


def test_renderer_source_has_no_singularity_template():
    source = inspect.getsource(slurm_script).lower()
    forbidden = (
        "singularity exec",
        "singularity run",
        "apptainer exec",
        "apptainer run",
        "singularity_image",
        "apptainer_image",
        "singularityenv_",
        "apptainerenv_",
    )

    present = [fragment for fragment in forbidden if fragment in source]
    assert not present, f"Retired Singularity launch template remains: {present}"


def test_retired_singularity_renderer_is_refused():
    cfg = OrchestratorConfig(
        model_path="/models/test",
        slurm_partition="gpu",
        slurm_log_dir="/shared/rivault/logs",
        slurm_job_info_dir="/shared/rivault/jobs",
        slurm_modules=["cuda/12.4", "apptainer"],
        singularity_image="/images/mini-rivault.sif",
        vllm_enable_prefix_caching=True,
    )

    with pytest.raises(
        RuntimeError,
        match=r"Legacy Slurm Singularity script rendering is retired \(ADR-061\)",
    ):
        render_sbatch_script(cfg, "/models/test")


def test_slurm_modules_render_configured_module_loads():
    lines = module_load_lines(["cuda/12.4", "apptainer"])

    assert "module load cuda/12.4 2>/dev/null || true" in lines
    assert "module load apptainer 2>/dev/null || true" in lines
    assert "module load cuda/12.1" not in lines


def test_empty_slurm_modules_render_no_site_modules_comment():
    assert module_load_lines([]) == "# No site modules configured"


def test_retired_singularity_renderer_refuses_environment_overrides():
    """Environment overrides must not bypass the retired renderer refusal."""
    cfg = OrchestratorConfig(
        model_path="/models/test",
        vllm_max_model_len=512,
        vllm_max_num_seqs=4,
        vllm_tensor_parallel_size=1,
        vllm_gpu_memory_utilization=0.9,
    )

    with pytest.raises(RuntimeError, match=r"retired \(ADR-061\)"):
        render_sbatch_script(
            cfg,
            "/models/test",
            env={
                "VLLM_MAX_MODEL_LEN": "262144",
                "VLLM_MAX_NUM_SEQS": "16",
                "VLLM_TENSOR_PARALLEL_SIZE": "4",
                "VLLM_GPU_MEMORY_UTILIZATION": "0.85",
            },
        )
