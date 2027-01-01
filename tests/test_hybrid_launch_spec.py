"""Regression tests for hybrid launch-spec image selection."""

from __future__ import annotations


def test_slurm_launch_spec_uses_supported_image(monkeypatch):
    from umrs.orchestrator.base import DEFAULT_MINI_RIVAULT_IMAGE, OrchestratorConfig
    from umrs.orchestrator.hybrid.composer import HybridOrchestrator
    from umrs.orchestrator.hybrid.targets import ComposeTarget, K8sTarget, SlurmTarget
    from umrs.orchestrator.hybrid.wrappers import DockerWrapper, K8sJobWrapper, MountSpec

    monkeypatch.setenv("RIVAULT_ENABLE_EXPERIMENTAL_HYBRID_SLURM", "true")
    retired_image = "/retired/should-not-be-used.sif"
    configured_k8s_image = "configured-k8s:latest"
    explicit_image = "explicit-override:latest"
    config = OrchestratorConfig(
        singularity_image=retired_image,
        k8s_image=configured_k8s_image,
    )
    mount = MountSpec(source="/models", target="/models")

    slurm = HybridOrchestrator(
        config=config,
        target=SlurmTarget(),
        wrapper=DockerWrapper(),
    )
    default_slurm_spec = slurm._build_launch_spec("/models/model", mount, {})
    assert default_slurm_spec.image == DEFAULT_MINI_RIVAULT_IMAGE
    assert default_slurm_spec.image != retired_image
    assert (
        slurm._build_launch_spec(
            "/models/model", mount, {"image": explicit_image}
        ).image
        == explicit_image
    )

    k8s = HybridOrchestrator(
        config=config,
        target=K8sTarget(),
        wrapper=K8sJobWrapper(),
    )
    assert (
        k8s._build_launch_spec("/models/model", mount, {}).image
        == configured_k8s_image
    )
    assert (
        k8s._build_launch_spec(
            "/models/model", mount, {"image": explicit_image}
        ).image
        == explicit_image
    )

    compose = HybridOrchestrator(
        config=config,
        target=ComposeTarget(),
        wrapper=DockerWrapper(),
    )
    assert (
        compose._build_launch_spec("/models/model", mount, {}).image
        == configured_k8s_image
    )
    assert (
        compose._build_launch_spec(
            "/models/model", mount, {"image": explicit_image}
        ).image
        == explicit_image
    )

    compose_without_k8s_image = HybridOrchestrator(
        config=OrchestratorConfig(singularity_image=retired_image, k8s_image=""),
        target=ComposeTarget(),
        wrapper=DockerWrapper(),
    )
    assert (
        compose_without_k8s_image._build_launch_spec("/models/model", mount, {}).image
        == DEFAULT_MINI_RIVAULT_IMAGE
    )
