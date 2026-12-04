"""rccs curated roster: Qwen3.8-27B NVFP4 on one GB10 (vLLM recipe
dgx_spark_gb10 / nvfp4_nvidia), resolved through the live roster lookup."""

from __future__ import annotations

import pytest
from site_fixtures import roster_file
from umrs.orchestrator import provision_roster as pr

POOL = roster_file("rccs", "pool-rccs.yaml")


@pytest.fixture
def defaults(monkeypatch):
    monkeypatch.setenv(pr.ROSTER_ENV_VAR, str(POOL))
    pr._cache.clear()
    yield pr.resolve_model_provision_defaults("fixture/chat")
    pr._cache.clear()


def test_resolves_single_gb10_node(defaults):
    assert defaults is not None
    assert (defaults["node_count"], defaults["gpu_count"]) == (1, 1)
    # ng-dgx-s first and preferred on ties; m partitions only as a fallback
    # (2026-11-03): each ng-dgx-m* partition is a dual-DGX pair.
    assert defaults["partition"] == "single,pair-b,pair-c,pair-a,step"
    assert defaults["max_model_len"] == 262144


def test_recipe_engine_knobs_ride_the_env(defaults):
    env = defaults["env_vars"]
    assert env["VLLM_DOCKER_IMAGE"] == "registry.example.test/vllm:fixture-chat"
    assert float(env["VLLM_GPU_MEM_UTIL"]) <= 0.78  # under the GB10 partition cap
    assert (env["VLLM_TOOL_CALL_PARSER"], env["VLLM_REASONING_PARSER"]) == (
        "fixture_xml",
        "fixture",
    )
    assert env["VLLM_SPECULATIVE_CONFIG"] == '{"method":"fixture","num_speculative_tokens":2}'
    assert "--kv-cache-dtype fp8" in env["VLLM_EXTRA_ARGS"]


def test_launch_uses_the_rccs_lustre_copy(defaults):
    # The model registry is shared by every front and stores bdrt's path for
    # this name; the launcher prefers VLLM_HOST_MODEL_PATH (serve-model.slurm),
    # so rccs must name its own copy or svc-fast starts on a missing path.
    env = defaults["env_vars"]
    assert env["VLLM_HOST_MODEL_PATH"] == "/srv/umrs-fixture/models/chat"
    assert env["VLLM_PATH_TO_HUGGINGFACE"] == "/srv/umrs-fixture/models"


def test_legacy_plan_builds(monkeypatch):
    from umrs.orchestrator.serving_spec import SiteSpec

    monkeypatch.setenv(pr.ROSTER_ENV_VAR, str(POOL))
    pr._cache.clear()
    plan = pr.resolve_model_serving_spec(
        "fixture/chat",
        site=SiteSpec(cluster="rccs", backend="slurm-remote", partition="pair-a"),
        storage_ref="/srv/umrs-fixture/models/chat",
    )
    pr._cache.clear()
    assert plan is not None
    assert plan.site.partition == "pair-a"
