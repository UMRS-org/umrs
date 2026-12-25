"""R4 venue starts consume core host placement, policy and load surfaces."""

from __future__ import annotations

import pytest
from test_companion_venue_routes import FakeSealed, _meta, _start
from test_companion_venue_routes import harness as _venue_harness  # noqa: F401
from test_hosts_janitor_pg import _db_url, _session
from test_hosts_janitor_pg import pool as _pg_pool  # noqa: F401
from test_hosts_placement import NFT
from umrs.hosts import HostRegistry
from umrs.hosts.registry import _Change
from umrs.session_policy import PolicyRule
from umrs.shared import project_data_class

from umrs_r4.venues import frontend_service


@pytest.fixture()
def harness(_venue_harness):  # noqa: F811
    return _venue_harness


@pytest.fixture()
def pool(_pg_pool):  # noqa: F811
    return _pg_pool


def _registry(**inline) -> HostRegistry:
    registry = HostRegistry(None, venue="site-a")
    registry.register("local", **inline)
    return registry


def _own_model_start(h, project="proj-s"):
    own = _meta("own-model", allow_host="https://models.example.org")
    own.provider_kind = "vllm"
    h.service._sealed = FakeSealed({("alice", "own-model"): own})
    h.pool.seed("alice", "sess-1")
    h.pool.projects = {"proj-s": "sensitive"}
    return _start(h, source_refs=["own-model"], project=project)


def test_single_node_start_unchanged_and_names_its_host(harness):
    harness.pool.seed("alice", "sess-1")
    r = _start(harness)
    assert r.status_code == 200, r.text
    assert harness.jobs.created[0]["spec"]["host_id"] == "local"


def test_drained_front_takes_no_new_session(harness):
    harness.pool.seed("alice", "sess-1")
    registry = _registry()
    registry.drain("local", "maintenance")
    harness.service.host_registry = registry
    r = _start(harness)
    assert r.status_code == 503, r.text
    assert r.headers["x-platform-error-code"] == "companionvenue.no_host"
    assert not harness.jobs.created


def test_sensitive_project_refused_on_a_squid_only_front(harness):
    r = _own_model_start(harness)
    assert r.status_code == 503, r.text
    assert r.headers["x-platform-error-code"] == "companionvenue.no_host"
    assert "isolation" in r.json()["detail"]
    assert not harness.jobs.created


@pytest.mark.parametrize("project", ["default", "proj-ghost"])
def test_an_unregistered_project_starts_with_the_sites_own_model(harness, project):
    r = _own_model_start(harness, project=project)
    assert r.status_code == 200, r.text


def test_a_failed_class_read_needs_the_isolation_floor_and_is_named(harness, monkeypatch):
    def fail(_pool, project):
        raise project_data_class.DataClassUnreadable(project, "the database read failed")

    monkeypatch.setattr(project_data_class, "data_class_for_project", fail)
    monkeypatch.setattr(frontend_service, "data_class_for_project", fail)
    r = _own_model_start(harness, project="proj-s")
    assert r.headers["x-platform-error-code"] == "companionvenue.no_host"
    assert "the database read failed" in r.json()["detail"]
    assert not harness.jobs.created


def test_sensitive_project_starts_on_a_declared_sensitive_front(harness):
    harness.service.host_registry = _registry(isolation={"tier": "sensitive"})
    r = _own_model_start(harness)
    assert r.status_code == 200, r.text


def test_sensitive_project_starts_on_an_nft_front(harness):
    harness.service.host_registry = _registry(isolation=NFT)
    assert _own_model_start(harness).status_code == 200


def test_pinned_session_refused_when_its_host_is_down(harness, monkeypatch):
    harness.pool.seed("alice", "sess-1")
    harness.pool.table[("alice", "sess-1")]["venue"] = "cpu:atom-0"
    monkeypatch.setattr("umrs_r4.venues.frontend_service.declared_cpu_hosts", lambda: {"atom-0"})
    registry = _registry()
    registry.register("atom-0", launch_mode="agent")
    registry._backend.transition(
        "site-a", "atom-0", _Change(("active",), "down", "no heartbeat", "")
    )
    harness.service.host_registry = registry
    r = _start(harness)
    assert r.status_code == 409, r.text
    assert r.headers["x-platform-error-code"] == "companionvenue.host_unavailable"
    assert not harness.jobs.created


def test_policy_labels_the_front_lacks_refuse_the_start(harness):
    from umrs.session_policy import PolicyRuleStore

    harness.pool.seed("alice", "sess-1")
    store = PolicyRuleStore()
    store.put(
        PolicyRule(
            venue="",
            scope="site",
            subject="",
            layer="admin",
            doc={"placement": {"labels": ["gpu"]}},
        )
    )
    harness.service.policy_store = store
    r = _start(harness)
    assert r.status_code == 503, r.text
    assert r.headers["x-platform-error-code"] == "companionvenue.no_host"
    assert "labels" in r.json()["detail"]


@pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")
def test_host_load_counts_live_sessions_per_host_at_this_site(pool):
    from umrs_r4.quotas.host_load import host_load

    _session(pool, "s1", host="local", site="site-a", state="running")
    _session(pool, "s2", host="local", site="site-a", state="paused")
    _session(pool, "s3", host="h-b", site="site-a", state="provisioning")
    _session(pool, "s4", host="h-b", site="site-a", state="stopped")
    _session(pool, "s5", host="local", site="site-b", state="running")
    assert host_load(pool, "site-a") == {"local": 2, "h-b": 1}
    assert host_load(pool, "site-c") == {}
    assert host_load(None, "site-a") == {}


def test_hosts_registry_switched_off_places_on_the_inline_host(monkeypatch):
    from umrs_r4.api.companion_venue import _host_sources

    monkeypatch.setenv("UMRS_HOSTS_ENABLED", "false")
    registry, load = _host_sources(object(), "site-a")
    assert registry is None
    assert callable(load)
    monkeypatch.setenv("UMRS_HOSTS_ENABLED", "true")
    registry, _ = _host_sources(object(), "site-a")
    assert isinstance(registry, HostRegistry)
