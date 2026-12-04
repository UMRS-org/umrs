"""ADR-122 S1 review findings, each a regression test (2026-12-04).

* a run-started endpoint of the user's own model stays owner-only;
* an access change on a primary reaches its co-served rows, and a co-served
  row is never re-scoped on its own;
* a caller on an endpoint's access list still warm-reuses it (ADR-078 D-2);
* reuse and in-flight dedupe are of the catalog entry the name resolved to,
  not of the name; the LLM route prefers the caller's own endpoint;
* the durable job lane resolves a name for its caller;
* ``scheduler.own_model_endpoints.widest_access`` caps widening.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import test_endpoint_access_base as base
from fastapi import HTTPException
from test_endpoint_access_base import (
    MODEL,
    PROJECT,
    _add,
    _caller,
    _catalog,
    _complete,
    _entry,
    _owner_row,
    _provision,
    _signed,
)
from umrs.api import _endpoint_access as access_api
from umrs.orchestrator.endpoint_access import (
    can_use,
    catalog_ref,
    served_entry_metadata,
    serves_catalog_ref,
    serves_user_model,
    widening_refusal,
)

_REAL_CAP = access_api.widest_access_cap
OWN = "user:alice"

# The slice's fixtures (strict identity, stub service, registry, client).
strict, service, registry, client = base.strict, base.service, base.registry, base.client


@pytest.fixture(autouse=True)
def site_cap(monkeypatch):
    """The site cap, pinned to the ADR default (no site.yaml is read)."""
    holder = {"cap": "project"}
    monkeypatch.setattr(access_api, "widest_access_cap", lambda: holder["cap"])
    return holder


def _own_row(registry, job="a-own", **metadata):
    """Alice's owner-base row that records it serves her own model."""
    return _owner_row(registry, job=job, catalog_ref=OWN, **metadata)


# ── BYP-1 / ADR-F3: a run-started own-model endpoint ────────────────────


async def _ensure(monkeypatch, registry, service):
    from umrs.server import step_endpoint_ensure

    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: registry)
    monkeypatch.setattr("umrs.api.audit_events.emit_audit", lambda *_a, **_k: None)
    answer = await step_endpoint_ensure._provision_user_tier(
        MODEL, project_id=PROJECT, user_id="alice"
    )
    assert answer["outcome"] == "provisioned", answer
    return service.requests[0].metadata


async def test_a_run_started_own_model_endpoint_stays_owner_only(
    strict, service, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("user", owner="alice"))
    metadata = await _ensure(monkeypatch, registry, service)
    assert metadata["access_base"] == "owner"
    assert "access" not in metadata  # the trigger widens nothing
    row = _add(registry, "ensured", **metadata)
    assert can_use(row, _caller("alice"))
    assert not can_use(row, _caller("bob"))


async def test_a_run_started_system_model_endpoint_still_names_its_project(
    strict, service, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("system"))
    metadata = await _ensure(monkeypatch, registry, service)
    assert metadata["access"] == [f"project:{PROJECT}"]
    assert "access_base" not in metadata


def test_a_run_never_widens_a_model_it_cannot_resolve(monkeypatch):
    from umrs.server import step_endpoint_ensure

    monkeypatch.setattr("umrs.api.endpoints._resolve_registered_model_entry", lambda *_a: None)
    assert step_endpoint_ensure._run_access(MODEL, project_id=PROJECT, user_id="a") == []


# ── BYP-2: co-served rows follow their primary's access ─────────────────


def _co_row(registry, primary, job="e1::vision2"):
    from umrs.orchestrator.co_serve import row_metadata

    spec = SimpleNamespace(name="vision2", aliases=(), model_type="vision", adapter="sam3")
    metadata = row_metadata(spec, "e1", primary.metadata, "node-e1", 5000)
    return _add(registry, job, model="SAM", **metadata)


def _put_access(client, job, headers, **body):
    return client.put(f"/umrs/endpoints/{job}/access", json=body, headers=headers)


def test_an_access_change_on_the_primary_reaches_its_co_served_rows(strict, client, registry):
    primary = _add(registry, "e1", owner_id="alice")  # project base
    co = _co_row(registry, primary)
    bob = _caller("bob")
    assert can_use(co, bob)
    closed = _put_access(client, "e1", _signed("alice"), access=[], access_base="owner")
    assert closed.status_code == 200, closed.text
    assert not can_use(primary, bob)
    assert not can_use(co, bob), "the co-served row kept the project base"
    opened = _put_access(client, "e1", _signed("alice"), access=["user:bob"])
    assert opened.status_code == 200, opened.text
    assert co.metadata["access"] == ["user:bob"]
    assert can_use(co, bob)


def test_a_co_served_row_is_never_re_scoped_on_its_own(strict, client, registry):
    primary = _owner_row(registry, job="e1")
    stale = SimpleNamespace(
        metadata={k: v for k, v in primary.metadata.items() if k != "access_base"}
    )
    co = _co_row(registry, stale)  # a co row left project-base by the old switch
    for user in ("bob", "alice"):
        refused = _put_access(client, "e1::vision2", _signed(user), access=["user:mallory"])
        assert refused.status_code == 409, refused.text
        assert "re-scope the primary endpoint e1" in refused.text
    assert "access" not in co.metadata


# ── R1: a caller on the access list still warm-reuses (ADR-078 D-2) ─────


def test_a_shared_project_scope_model_endpoint_is_reused_by_the_other_project(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("project", project=PROJECT))
    _add(registry, "a-1", owner_id="alice", access=["project:proj-b"])
    response = _provision(client, _signed("bob", "proj-b"))
    assert response.status_code == 200, response.text
    assert response.json()["job_id"] == "a-1"
    assert service.requests == []


def test_a_user_the_owner_widened_to_reuses_the_own_model_endpoint(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("user", owner="alice"))
    _own_row(registry, access=["user:bob"])
    response = _provision(client, _signed("bob"))
    assert (response.status_code, response.json().get("job_id")) == (200, "a-own")
    assert service.requests == []


def test_the_scope_refusal_stands_without_an_admitting_endpoint(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("user", owner="alice"))
    _own_row(registry, access=["user:bob"])
    stranger = _provision(client, _signed("carol"))
    assert stranger.status_code == 403, stranger.text
    cold = _provision(client, _signed("bob"), prefer_warm=False)
    assert cold.status_code == 403, cold.text  # admitted to use, not to provision
    assert "user-scope" in cold.text
    assert service.requests == []


def test_a_refused_caller_is_not_answered_with_an_in_flight_row(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("user", owner="alice"))
    _add(registry, "a-starting", ready=False, owner_id="alice")  # project base
    response = _provision(client, _signed("bob"))
    assert response.status_code == 403, response.text
    assert service.requests == []


# ── ADR-F1: reuse is of the resolved catalog entry, not of the name ─────


@pytest.mark.parametrize(
    ("recorded", "owner", "ref", "expected"),
    [
        ("system", "alice", "system", True),
        ("system", "alice", OWN, False),
        (OWN, "alice", OWN, True),
        (OWN, "alice", "user:bob", False),
        (OWN, "alice", "system", False),
        (OWN, "alice", "", False),
        ("system", "alice", "", True),
        (None, "alice", OWN, True),  # unrecorded: its owner's entry
        (None, "bob", OWN, False),
        (None, None, OWN, False),
        (None, "alice", "system", True),
        (None, "alice", f"project:{PROJECT}", True),
    ],
)
def test_a_row_serves_one_catalog_entry(registry, recorded, owner, ref, expected):
    row = _add(registry, "row", owner_id=owner, catalog_ref=recorded)
    assert serves_catalog_ref(row, ref) is expected


def test_catalog_ref_names_the_entry_among_its_namesakes():
    assert catalog_ref("user", "alice", None) == OWN
    assert catalog_ref("project", None, PROJECT) == f"project:{PROJECT}"
    assert catalog_ref("system") == catalog_ref(None) == "system"


def test_a_provision_records_which_entry_the_endpoint_serves(strict, service, client, monkeypatch):
    _catalog(monkeypatch, _entry("system"), _entry("user", owner="alice"))
    assert _provision(client, _signed("alice")).status_code == 202
    assert _provision(client, _signed("bob")).status_code == 202
    assert [r.metadata["catalog_ref"] for r in service.requests] == [OWN, "system"]


def test_a_warm_system_row_does_not_shadow_the_callers_own_model(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("system"), _entry("user", owner="alice"))
    _add(registry, "sys-row", catalog_ref="system")
    response = _provision(client, _signed("alice"))
    assert (response.status_code, response.json()["job_id"]) == (202, "job-new")
    assert service.requests[0].model_path == f"/models/user/alice/{MODEL}"
    member = _provision(client, _signed("bob"))  # no own model: the system row
    assert (member.status_code, member.json()["job_id"]) == (200, "sys-row")


def test_the_owner_reuses_the_own_model_endpoint_next_to_a_system_row(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("system"), _entry("user", owner="alice"))
    _add(registry, "sys-row", catalog_ref="system")
    _own_row(registry)
    response = _provision(client, _signed("alice"))
    assert (response.status_code, response.json()["job_id"]) == (200, "a-own")
    assert service.requests == []


def test_another_owners_widened_endpoint_is_not_the_callers_own_model(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("user", owner="alice"), _entry("user", owner="bob"))
    _own_row(registry, access=[f"project:{PROJECT}"])
    response = _provision(client, _signed("bob"))
    assert (response.status_code, response.json()["job_id"]) == (202, "job-new")
    assert service.requests[0].model_path == f"/models/user/bob/{MODEL}"


def test_in_flight_dedupe_is_of_the_resolved_entry(strict, service, client, registry, monkeypatch):
    _catalog(monkeypatch, _entry("system"), _entry("user", owner="alice"))
    _add(registry, "sys-starting", ready=False, catalog_ref="system")
    own = _provision(client, _signed("alice"), prefer_warm=False)
    assert (own.status_code, own.json()["job_id"]) == (202, "job-new")
    member = _provision(client, _signed("bob"), prefer_warm=False)
    assert (member.status_code, member.json()["job_id"]) == (202, "sys-starting")
    assert len(service.requests) == 1


def test_the_llm_route_prefers_the_callers_own_endpoint_of_a_name(registry):
    _add(registry, "sys-row", catalog_ref="system")
    _own_row(registry)
    _, seen = _complete(registry, "alice")
    assert "node-a-own:4000" in seen["url"]
    _, seen = _complete(registry, "bob")
    assert "node-sys-row:4000" in seen["url"]


# ── ADR-F2: the durable job lane resolves a name for its caller ─────────


def test_the_job_lane_admits_each_owner_of_a_shared_name(strict, monkeypatch):
    from umrs.api.endpoint_policy import _check_endpoint_spec_model

    _catalog(monkeypatch, _entry("user", owner="alice"), _entry("user", owner="bob"))
    _check_endpoint_spec_model({"model": MODEL}, "alice", PROJECT)
    _check_endpoint_spec_model({"model": MODEL}, "bob", PROJECT)  # the second owner
    with pytest.raises(HTTPException) as refused:
        _check_endpoint_spec_model({"model": MODEL}, "carol", PROJECT)
    assert refused.value.status_code == 403


def test_the_job_lane_checks_the_callers_own_entry_not_the_system_one(strict, monkeypatch):
    from umrs.api import endpoints as endpoints_api
    from umrs.api.endpoint_policy import _check_endpoint_spec_model

    checked = []
    monkeypatch.setattr(
        endpoints_api,
        "_authorize_model_entry_for_caller",
        lambda entry, **_identity: checked.append(entry["scope"]),
    )
    _catalog(monkeypatch, _entry("user", owner="alice"), _entry("system"))
    _check_endpoint_spec_model({"model": MODEL}, "alice", PROJECT)
    _check_endpoint_spec_model({"model": MODEL}, "bob", PROJECT)
    assert checked == ["user", "system"]


class _Pool:
    def getconn(self):
        return object()

    def putconn(self, _conn):
        pass

    def closeall(self):
        pass


def _store_entry(scope, owner=None, project=None):
    return SimpleNamespace(
        name=MODEL,
        scope=SimpleNamespace(value=scope),
        owner_id=owner,
        project_id=project,
        storage_ref=f"/models/{scope}/{owner or project or 'site'}",
        runtime_config=SimpleNamespace(model_family="x"),
    )


def _executor_store(monkeypatch, *entries):
    store = SimpleNamespace(list_models=lambda _ctx, **_kw: list(entries))
    monkeypatch.setattr("umrs.shared.pg.build_durable_job_db_pool_from_env", _Pool)
    monkeypatch.setattr("umrs.model_registry.store.PathValidator", lambda: None)
    monkeypatch.setattr("umrs.model_registry.store.ModelStore", lambda _conn, **_kw: store)


def test_the_executor_resolves_the_jobs_callers_own_entry(monkeypatch):
    from umrs.jobs.adapters import _resolve_model_entry

    _executor_store(
        monkeypatch,
        _store_entry("system"),
        _store_entry("user", owner="bob"),
        _store_entry("project", project=PROJECT),
        _store_entry("user", owner="alice"),
    )
    assert _resolve_model_entry(MODEL, "alice", PROJECT).storage_ref == "/models/user/alice"
    assert _resolve_model_entry(MODEL, "bob", PROJECT).storage_ref == "/models/user/bob"
    assert _resolve_model_entry(MODEL, "carol", PROJECT).storage_ref == f"/models/project/{PROJECT}"
    assert _resolve_model_entry(MODEL, "carol", "proj-b").storage_ref == "/models/system/site"
    assert _resolve_model_entry(MODEL).storage_ref == "/models/system/site"


def test_the_durable_seam_records_the_entry_and_the_owner_base():
    own = served_entry_metadata({"scope": "user", "owner_id": "alice"}, "alice", "user")
    assert own == {"catalog_ref": OWN, "owner_id": "alice", "access_base": "owner"}
    assert served_entry_metadata({"scope": "system"}, "alice") == {"catalog_ref": "system"}


# ── ADR-F5: the site cap on widening an own-model endpoint ──────────────


def _load_cap(tmp_path, block):
    from umrs.orchestrator.site_config import load_site_config

    path = tmp_path / "site.yaml"
    path.write_text(f"scheduler:\n  kind: slurm\n{block}")
    return load_site_config(str(path)).scheduler.own_model_endpoints.widest_access


def test_the_site_file_declares_the_cap(tmp_path):
    assert _load_cap(tmp_path, "") == "project"  # the ADR default
    assert _load_cap(tmp_path, "  own_model_endpoints:\n    widest_access: owner\n") == "owner"
    assert _load_cap(tmp_path, "  own_model_endpoints:\n    widest_access: any\n") == "any"
    for bad in ("    widest_access: everyone\n", "    widest: any\n"):
        with pytest.raises(ValueError, match="own_model_endpoints"):
            _load_cap(tmp_path, f"  own_model_endpoints:\n{bad}")


def test_an_unreadable_site_file_never_opens_the_cap(monkeypatch, tmp_path):
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(tmp_path / "missing.yaml"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("umrs.orchestrator.site_config._default_site_config_path", lambda: "")
    assert _REAL_CAP() == "project"
    (tmp_path / "site.yaml").write_text(
        "scheduler:\n  own_model_endpoints:\n    widest_access: any\n"
    )
    assert _REAL_CAP() == "any"
    (tmp_path / "site.yaml").write_text("scheduler:\n  own_model_endpoints: nonsense\n")
    assert _REAL_CAP() == "project"


def _refused(cap, base="owner", access=()):
    return widening_refusal(
        cap, base=base, access=list(access), owner_id="alice", project_id=PROJECT
    )


@pytest.mark.parametrize(
    ("cap", "base", "access", "allowed"),
    [
        ("owner", "owner", [], True),
        ("owner", "owner", [OWN], True),
        ("owner", "project", [], False),
        ("owner", "owner", [f"project:{PROJECT}"], False),
        ("owner", "owner", ["user:bob"], False),
        ("project", "owner", [f"project:{PROJECT}"], True),
        ("project", "project", [f"circle:{PROJECT}/lab"], True),
        ("project", "owner", ["project:other-proj"], False),
        ("project", "owner", ["circle:other-proj/lab"], False),
        ("project", "owner", ["user:mallory"], False),
        ("project", "project", ["system"], False),
        ("any", "project", ["project:other-proj", "user:mallory"], True),
        ("nonsense", "project", [], False),  # an unknown cap is the narrowest
    ],
)
def test_the_cap_bounds_base_and_list(cap, base, access, allowed):
    refusal = _refused(cap, base, access)
    assert (refusal is None) is allowed, refusal
    if refusal:
        assert f"scheduler.own_model_endpoints.widest_access={cap}" in refusal


def test_a_provision_of_an_own_model_is_capped(strict, service, client, monkeypatch, site_cap):
    _catalog(monkeypatch, _entry("user", owner="alice"))
    alice = _signed("alice")
    wide = _provision(client, alice, access=["project:other-proj", "user:mallory"])
    assert wide.status_code == 403, wide.text
    assert "scheduler.own_model_endpoints.widest_access=project" in wide.text
    assert service.requests == []
    assert _provision(client, alice, access=[f"project:{PROJECT}"]).status_code == 202
    site_cap["cap"] = "owner"
    assert _provision(client, alice, access_base="project").status_code == 403
    assert _provision(client, alice, access=[f"project:{PROJECT}"]).status_code == 403
    site_cap["cap"] = "any"
    assert _provision(client, alice, access=["project:other-proj"]).status_code == 202
    assert len(service.requests) == 2


def test_the_cap_is_for_own_models_and_not_for_the_operator(
    strict, service, client, monkeypatch, site_cap
):
    site_cap["cap"] = "owner"
    _catalog(monkeypatch, _entry("system"), _entry("user", owner="root", name="roots"))
    shared = _provision(client, _signed("alice"), access=["project:other-proj"])
    assert shared.status_code == 202, shared.text  # ADR-078 on a system model
    root = _signed("root", admin=True)
    assert _provision(client, root, model="roots", access=["user:bob"]).status_code == 202


def test_an_access_change_on_an_own_model_endpoint_is_capped(strict, client, registry, site_cap):
    row = _own_row(registry)
    assert serves_user_model(row)
    alice = _signed("alice")
    wide = _put_access(client, "a-own", alice, access=["project:other-proj"])
    assert wide.status_code == 403, wide.text
    assert "scheduler.own_model_endpoints.widest_access=project" in wide.text
    assert "access" not in row.metadata  # a refused change changes nothing
    inside = _put_access(client, "a-own", alice, access=[f"project:{PROJECT}"])
    assert inside.status_code == 200, inside.text


def test_the_owner_cap_keeps_an_own_model_endpoint_closed(strict, client, registry, site_cap):
    row = _own_row(registry)
    alice = _signed("alice")
    site_cap["cap"] = "owner"
    opened = _put_access(client, "a-own", alice, access=[], access_base="project")
    assert opened.status_code == 403, opened.text
    assert row.metadata["access_base"] == "owner"
    closed = _put_access(client, "a-own", alice, access=[])
    assert closed.status_code == 200, closed.text
    root = _signed("root", admin=True)
    assert _put_access(client, "a-own", root, access=["user:bob"]).status_code == 200
