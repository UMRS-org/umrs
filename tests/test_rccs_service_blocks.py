"""Synthetic service-tier roster contracts (ADR-106).

The fixture has one relayed model, one blocked model, single-node service
roles and a pair of multi-node chat recipes.  It keeps parser/lifecycle
coverage here while leaving production inventory assertions to r4-ops.
"""

from __future__ import annotations

import yaml
from site_fixtures import roster_file, site_file
from umrs.orchestrator.endpoint_relay import keep_alive_policies

POOL = roster_file("rccs", "pool-rccs.yaml")
FRONT_SITE = site_file("rccs-front")
SINGLE_NODE_SERVICES = (
    "fixture/chat",
    "fixture/vision",
    "fixture/embedding",
    "fixture/reranker",
    "fixture/ocr",
)
SERVICE_MODELS = ("fixture/multinode", *SINGLE_NODE_SERVICES)


def _entries() -> list[dict]:
    return yaml.safe_load(POOL.read_text(encoding="utf-8"))["endpoints"]


def _pool_entry(name: str) -> dict:
    return next(entry for entry in _entries() if entry["name"] == name)


def _policies():
    return {policy.model: policy for policy in keep_alive_policies(_entries())}


def test_service_roles_are_kept_up_by_the_controller():
    policies = _policies()
    for model in SERVICE_MODELS:
        policy = policies[model]
        assert policy.service is True, model
        assert (policy.project_id, policy.user, policy.replicas) == (
            "default",
            "fixture-service",
            1,
        )


def test_non_chat_roles_probe_models():
    policies = _policies()
    for model in ("fixture/embedding", "fixture/reranker", "fixture/ocr"):
        assert policies[model].readiness_probe == "models", model
    assert policies["fixture/vision"].readiness_probe in (None, "chat")


def test_blocked_or_relayed_models_have_no_service_block():
    policies = _policies()
    assert "fixture/blocked" not in policies
    assert policies["fixture/keepalive"].service is False
    assert "fixture/multinode-nvfp4" not in policies


def test_single_node_roles_prefer_singletons_with_pairs_as_fallback():
    single = [
        entry
        for entry in _entries()
        if entry["model"] in (*SINGLE_NODE_SERVICES, "fixture/keepalive")
    ]
    assert len(single) == 6
    for entry in single:
        candidates = entry["partition"].split(",")
        assert (candidates[0], candidates[-1]) == ("single", "step"), entry["name"]
    scheduler = yaml.safe_load(FRONT_SITE.read_text(encoding="utf-8"))["scheduler"]
    assert "preferred_partitions" not in scheduler  # inherited from the synthetic base
    from umrs.orchestrator.site_config import load_site_config

    assert load_site_config(str(FRONT_SITE)).scheduler.preferred_partitions == "single"


def test_multinode_service_and_ondemand_variant_stay_distinct():
    tf = _pool_entry("multinode-service")
    sg = _pool_entry("multinode-ondemand")
    facts = {
        "tf_service": _policies()["fixture/multinode"].service,
        "ondemand_kept": "fixture/multinode-nvfp4" in _policies(),
        "nodes": (tf["node_count"], sg["node_count"]),
        "tf_partitions": tf["partition"].split(","),
        "sg_partition": sg["partition"],
        "runners": (
            tf["env_vars"]["RIVAULT_NATIVE_LLM_RUNNER"],
            sg["env_vars"]["RIVAULT_NATIVE_LLM_RUNNER"],
        ),
        "chat_owners": sorted(
            entry["name"] for entry in _entries() if "svc-chat" in entry.get("aliases", [])
        ),
    }
    assert facts == {
        "tf_service": True,
        "ondemand_kept": False,
        "nodes": (2, 2),
        "tf_partitions": ["pair-c", "pair-a", "pair-b"],
        "sg_partition": "large",
        "runners": ("tensorfold-dsv41", "sglang-mn"),
        "chat_owners": ["multinode-ondemand", "multinode-service"],
    }


def test_ondemand_smoke_budget_preserves_serving_settings():
    entry = _pool_entry("multinode-ondemand")
    env = entry["env_vars"]
    assert int(env["SG_MAX_RUNNING"]) == 8
    assert int(env["SG_CONTEXT"]) == entry["max_model_len"] == 131072
    assert 0 < float(env["SG_MEM_FRACTION"]) < 1
    assert "service" not in entry
    assert env["SG_RUNTIME"] == "singularity"
    assert env["SG_MODEL_DIR"].startswith(env["SG_MODEL_ROOT"] + "/snapshots/")
    for key in ("SG_IMAGE", "SG_MODEL_ROOT", "SG_MODEL_DIR"):
        assert env[key].startswith("/srv/umrs-fixture/")


def test_large_partition_reaches_only_the_ondemand_recipe():
    entries = [entry for entry in _entries() if "large" in entry.get("partition", "").split(",")]
    assert [entry["name"] for entry in entries] == ["multinode-ondemand"]
    cluster_env = (POOL.parent / "cluster.env").read_text(encoding="utf-8")
    assert 'UMRS_PARTITIONS="single pair-a pair-b pair-c step large"' in cluster_env
    hold = (POOL.parent / "dsv41/pro6000_hold.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH -p large" in hold.splitlines()


def test_fixture_report_does_not_invent_a_result():
    report = (POOL.parent / "dsv41/dsv41-serving-bench.html").read_text(encoding="utf-8")
    assert "fixture-job-1" in report and "pair-a" in report
    assert "VLLM_API_KEY" in report  # a variable name, never a token value
    assert "no benchmark results" in report.lower()
    assert "fixture-job-0 holds" not in report
