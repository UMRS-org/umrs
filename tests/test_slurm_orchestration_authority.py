"""Guards for the selected Slurm orchestration authority."""

from __future__ import annotations

import pytest


def test_factory_does_not_register_hybrid_slurm_by_default() -> None:
    from umrs.orchestrator.factory import _BACKEND_REGISTRY, _lazy_register_builtins

    _lazy_register_builtins()

    assert "slurm" in _BACKEND_REGISTRY
    assert "slurm-podman" in _BACKEND_REGISTRY
    assert not {"hybrid", "hybrid-slurm", "slurm-hybrid"} & set(_BACKEND_REGISTRY)


def test_factory_rejects_hybrid_slurm_backend_name() -> None:
    from umrs.orchestrator.factory import get_orchestrator

    with pytest.raises(ValueError, match="experimental, not for HPC production"):
        get_orchestrator("hybrid-slurm")


def test_hybrid_slurm_singularity_profile_retired_adr061(monkeypatch) -> None:
    """ADR-061: the slurm-singularity profile refuses (wrapper retired),
    opt-in env or not."""
    from umrs.orchestrator.hybrid.composer import HybridOrchestrator

    monkeypatch.delenv("RIVAULT_ENABLE_EXPERIMENTAL_HYBRID_SLURM", raising=False)
    with pytest.raises(RuntimeError):
        HybridOrchestrator(profile="slurm-singularity")

    monkeypatch.setenv("RIVAULT_ENABLE_EXPERIMENTAL_HYBRID_SLURM", "true")
    with pytest.raises(RuntimeError, match=r"retired \(ADR-061\)"):
        HybridOrchestrator(profile="slurm-singularity")


def test_factory_slurm_backend_name_retired_adr061() -> None:
    """ADR-061: the bare 'slurm' (Singularity) backend selection refuses by name."""
    from umrs.orchestrator.factory import get_orchestrator

    with pytest.raises(ValueError, match=r"retired \(ADR-061\)"):
        get_orchestrator("slurm")


@pytest.mark.parametrize("backend_name", ["slurm", "slurm-remote"])
def test_direct_slurm_singularity_submit_is_retired(monkeypatch, backend_name) -> None:
    """Direct Singularity submission refuses before rendering or scheduler I/O."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from umrs.orchestrator.base import OrchestratorConfig
    from umrs.orchestrator.remote_slurm_backend import RemoteSlurmBackend
    from umrs.orchestrator.slurm_backend import SlurmBackend
    from umrs.orchestrator.ssh_control import SSHControlConfig

    config = OrchestratorConfig(model_path="/models/test")
    backend = (
        SlurmBackend(config)
        if backend_name == "slurm"
        else RemoteSlurmBackend(config, ssh_config=SSHControlConfig())
    )
    render = Mock()
    local_submit = AsyncMock()
    local_submit.return_value.communicate.return_value = (b"12345\n", b"")
    local_submit.return_value.returncode = 0
    remote_submit = AsyncMock()
    remote_submit.return_value = SimpleNamespace(ok=True, stdout="4242", stderr="")
    get_ssh = AsyncMock(return_value=SimpleNamespace(run_remote_with_stdin=remote_submit))
    monkeypatch.setattr(SlurmBackend, "_build_sbatch_script", render)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", local_submit)
    monkeypatch.setattr(RemoteSlurmBackend, "_get_wrapper_script", lambda _self, **_kw: None)
    monkeypatch.setattr(RemoteSlurmBackend, "_get_ssh", get_ssh)

    with pytest.raises(
        RuntimeError,
        match=r"Direct Slurm Singularity submission is retired \(ADR-061\)",
    ):
        asyncio.run(backend.submit_job())

    render.assert_not_called()
    local_submit.assert_not_awaited()
    get_ssh.assert_not_awaited()
    remote_submit.assert_not_awaited()
