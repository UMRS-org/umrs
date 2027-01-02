"""A roster entry's GPU memory share reaches the launch (live 2027-01-02:
the registry's generic 0.9 won, and two small models died at every start)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from umrs.api import endpoints
from umrs.orchestrator import serving_spec

KEY = "VLLM_GPU_MEM_UTIL"


def _launch_env(roster_env, request_env=None):
    """The launch env after the registry's profile and the roster's plan."""
    entry = {"name": "small", "model": "small", "node_count": 1, "gpu_count": 1, "env_vars": roster_env}
    plan = serving_spec.build_spec_from_legacy_entry(
        entry,
        site=serving_spec.SiteSpec(cluster="c", backend="slurm-remote", partition="p"),
        project_id="default",
        owner_id="o",
        storage_ref="/models/small",
    )
    request = SimpleNamespace(model="small", ttl_sec=3600, env_vars=request_env)
    env = dict(request_env or {})
    endpoints._apply_profile_vllm_env({"gpu_memory_utilization": 0.9}, env)
    eff = {"partition": None, "node": 1, "gpu": 1, "max_len": 4096, "parallel": None, "ttl_sec": 3600}
    endpoints._maybe_apply_serving_plan(request, plan, serving_spec, env, **eff)
    return env


def test_the_rosters_share_beats_the_registrys_default():
    assert _launch_env({KEY: "0.10"})[KEY] == "0.10"


def test_a_share_in_the_request_beats_the_roster():
    assert _launch_env({KEY: "0.10"}, {KEY: "0.30"})[KEY] == "0.30"


def test_without_a_roster_share_the_registrys_stays():
    assert _launch_env({"OTHER": "1"})[KEY] == "0.9"
