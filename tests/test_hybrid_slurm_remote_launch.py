"""ADR-061 retirement pins: the Singularity sandbox lane refuses by name.

The wrapper class stays importable so references fail at CONSTRUCTION with
a named error (not an ImportError smudge); the hybrid composer's
slurm-singularity profile dies the same way, opt-in env or not.
"""

from __future__ import annotations

import ast
import inspect

import pytest


def _assert_singularity_retirement(excinfo: pytest.ExceptionInfo[RuntimeError]) -> None:
    message = str(excinfo.value)
    for name in ("Singularity", "ADR-061", "Podman", "slurm-remote"):
        assert name in message


def test_singularity_wrapper_refuses_at_construction():
    from umrs.orchestrator.hybrid.wrappers.singularity import SingularityWrapper

    with pytest.raises(RuntimeError, match=r"retired \(ADR-061\)"):
        SingularityWrapper()


def test_singularity_wrapper_refuses_with_arguments():
    from umrs.orchestrator.hybrid.wrappers.singularity import SingularityWrapper

    with pytest.raises(RuntimeError, match=r"retired \(ADR-061\)"):
        SingularityWrapper(default_image="/x.sif", nvidia_support=False)


def test_singularity_profile_and_slurm_default_refuse(monkeypatch):
    from umrs.orchestrator.hybrid import composer
    from umrs.orchestrator.hybrid.composer import DEPLOYMENT_PROFILES, HybridOrchestrator
    from umrs.orchestrator.hybrid.wrappers.singularity import SingularityWrapper

    assert "slurm-singularity" not in DEPLOYMENT_PROFILES
    imported_names = {
        alias.name
        for node in ast.walk(ast.parse(inspect.getsource(composer)))
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert "SingularityWrapper" not in imported_names

    monkeypatch.setenv("RIVAULT_ENABLE_EXPERIMENTAL_HYBRID_SLURM", "true")
    with pytest.raises(RuntimeError) as explicit:
        HybridOrchestrator(profile="slurm-singularity")
    _assert_singularity_retirement(explicit)

    monkeypatch.setenv("SLURM_CLUSTER_NAME", "test-cluster")
    monkeypatch.setattr(
        "shutil.which",
        lambda command: "/usr/bin/sbatch" if command == "sbatch" else None,
    )
    with pytest.raises(RuntimeError) as detected:
        HybridOrchestrator()
    _assert_singularity_retirement(detected)
    assert str(detected.value) == str(explicit.value)

    with pytest.raises(RuntimeError) as direct:
        SingularityWrapper()
    assert str(direct.value) == str(explicit.value)

    with pytest.raises(ValueError, match="Unknown deployment profile: unrelated"):
        HybridOrchestrator(profile="unrelated")


def test_supported_profiles_and_experimental_gate_unchanged(monkeypatch):
    from umrs.orchestrator.hybrid.composer import DEPLOYMENT_PROFILES, HybridOrchestrator
    from umrs.orchestrator.hybrid.wrappers import DockerWrapper, K8sJobWrapper

    assert set(DEPLOYMENT_PROFILES) == {"slurm-docker", "k8s-native", "compose-docker"}
    assert DEPLOYMENT_PROFILES["slurm-docker"].wrapper_class is DockerWrapper
    assert DEPLOYMENT_PROFILES["k8s-native"].wrapper_class is K8sJobWrapper
    assert DEPLOYMENT_PROFILES["compose-docker"].wrapper_class is DockerWrapper

    monkeypatch.delenv("RIVAULT_ENABLE_EXPERIMENTAL_HYBRID_SLURM", raising=False)
    compose = HybridOrchestrator(profile="compose-docker")
    assert compose.execution_authority.value == "compose"
    with pytest.raises(RuntimeError, match="experimental, not for HPC production"):
        HybridOrchestrator(profile="slurm-docker")

    monkeypatch.setenv("RIVAULT_ENABLE_EXPERIMENTAL_HYBRID_SLURM", "true")
    slurm = HybridOrchestrator(profile="slurm-docker")
    assert slurm.execution_authority.value == "slurm"


def test_retirement_message_names_the_podman_lane():
    from umrs.orchestrator.hybrid.wrappers.singularity import SingularityWrapper

    with pytest.raises(RuntimeError) as exc:
        SingularityWrapper()
    assert "Podman" in str(exc.value)
    assert "slurm-remote" in str(exc.value)
