"""Endpoint access base (ADR-122 D-4, D-5): ``owner`` or ``project``.

A row with ``metadata["access_base"] == "owner"`` admits its owner (plus the
stored ADR-078 list), not its owning project. Project-keyed registry
selection never returns such a row; the caller-aware paths do, for callers
the row admits. Lifecycle on it belongs to the owner or an admin. On
provision, the model-scope check precedes warm reuse and a model name
resolves for the caller (own user model, the project's, then system).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import endpoints as endpoints_api
from umrs.api import llm as llm_api
from umrs.api import models as models_api
from umrs.orchestrator.endpoint_access import (
    EndpointCaller,
    can_use,
    endpoint_scopes,
    is_shared_with,
    usable_endpoints,
)
from umrs.orchestrator.endpoint_registry import (
    EndpointRegistry,
    EndpointStatus,
    get_registry,
)

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "adr122-access-base-secret"
MODEL = "own-model"
PROJECT = "proj-a"


# ── helpers ─────────────────────────────────────────────────────────────


def _add(registry, job, *, project=PROJECT, model=MODEL, ready=True, **metadata):
    """Register one row; ``owner_id`` / ``access_base`` / ``access`` as metadata."""
    registry.register(
        project_id=project,
        model=model,
        job_id=job,
        host=f"node-{job}",
        port=4000,
        backend="slurm-remote",
        metadata={k: v for k, v in metadata.items() if v is not None},
    )
    if ready:
        registry.mark_ready(job)
    return registry.get_by_job_id(job)


def _owner_row(registry=None, job="a-own", owner="alice", **metadata):
    return _add(
        registry or EndpointRegistry(), job, owner_id=owner, access_base="owner", **metadata
    )


def _caller(user="alice", project=PROJECT, admin=False):
    return EndpointCaller(user, project, is_admin=admin)


def _signed(user: str, project: str = PROJECT, admin: bool = False) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, admin),
    }


class _StubService:
    def __init__(self) -> None:
        self.requests: list = []
        self.deprovisions: list = []

    async def provision(self, request):
        from umrs.orchestrator.service import ProvisionResult

        self.requests.append(request)
        return ProvisionResult(success=True, job_id="job-new")

    async def deprovision(self, job_id, *, force=False):
        from umrs.orchestrator.service import DeprovisionOutcome

        self.deprovisions.append(job_id)
        self.forced = force
        return DeprovisionOutcome.GONE


class _FakeStore:
    """The model store surface name resolution reads (admin listing)."""

    def __init__(self, entries: list[dict]) -> None:
        self._entries = entries

    def list_models(self, _ctx, limit=100):
        return [
            SimpleNamespace(name=entry["name"], to_dict=lambda entry=entry: dict(entry))
            for entry in self._entries[:limit]
        ]


def _entry(scope, *, owner=None, project=None, name=MODEL):
    ref = f"/models/{scope}/{owner or project or 'site'}/{name}"
    return {
        "name": name,
        "scope": scope,
        "owner_id": owner,
        "project_id": project,
        "storage_ref": ref,
        "model_type": "llm",
    }


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.delenv("UMRS_ENDPOINT_ALLOWED_MOUNT_PREFIXES", raising=False)
    monkeypatch.delenv("UMRS_ENDPOINT_CALLER_MOUNT_ROOTS", raising=False)


@pytest.fixture(autouse=True)
def _default_site_cap(monkeypatch):
    """The ADR-122 D-4 widening cap at its default: no site.yaml is read."""
    monkeypatch.setattr("umrs.api._endpoint_access.widest_access_cap", lambda: "project")


@pytest.fixture
def service(monkeypatch):
    async def alive(_service, _job_id):
        return True

    stub = _StubService()
    monkeypatch.setattr(endpoints_api, "_check_requesting_user_gate", lambda _user: None)
    monkeypatch.setattr(endpoints_api, "_is_backend_job_alive", alive)
    monkeypatch.setattr("umrs.orchestrator.service.get_orchestration_service", lambda: stub)
    return stub


@pytest.fixture
def registry():
    return EndpointRegistry()


@pytest.fixture
def client(registry):
    app = FastAPI()
    app.include_router(endpoints_api.router)
    app.dependency_overrides[get_registry] = lambda: registry
    return TestClient(app, raise_server_exceptions=False)


def _catalog(monkeypatch, *entries):
    monkeypatch.setattr(models_api, "_model_store", _FakeStore(list(entries)))


def _provision(client, headers, **body):
    payload = {"model": MODEL, **body}
    return client.post("/umrs/endpoints/provision", json=payload, headers=headers)


# ── the pure policy ─────────────────────────────────────────────────────


def test_owner_base_admits_the_owner_and_not_the_owning_project():
    row = _owner_row()
    assert [str(s) for s in endpoint_scopes(row)] == ["user:alice"]
    assert can_use(row, _caller("alice"))
    assert not can_use(row, _caller("bob"))  # same project, another member
    assert not can_use(row, _caller("alice-in-another", project="proj-b"))


def test_the_stored_list_widens_an_owner_base_row():
    row = _owner_row(access=[f"project:{PROJECT}", "user:carol"])
    assert can_use(row, _caller("bob"))
    assert can_use(row, _caller("carol", project="proj-b"))
    assert not can_use(row, _caller("dave", project="proj-b"))


def test_owner_base_without_an_owner_admits_nobody():
    row = _add(EndpointRegistry(), "orphan", access_base="owner")
    assert endpoint_scopes(row) == []
    assert not can_use(row, _caller("alice"))
    assert not can_use(row, _caller("", project=PROJECT))
    assert not can_use(row, _caller("root", admin=True))  # admin never widens use


def test_a_row_without_the_key_and_an_unknown_base_keep_the_project_rule():
    plain = _add(EndpointRegistry(), "plain", owner_id="alice")
    odd = _add(EndpointRegistry(), "odd", owner_id="alice", access_base="nonsense")
    for row in (plain, odd):
        assert [str(s) for s in endpoint_scopes(row)] == [f"project:{PROJECT}"]
        assert can_use(row, _caller("bob"))


def test_shared_means_reachable_only_through_the_caller_aware_path():
    row = _owner_row()
    assert is_shared_with(row, _caller("alice"))  # her own owner-base row
    assert not is_shared_with(row, _caller("bob"))
    plain = _add(EndpointRegistry(), "plain")
    assert not is_shared_with(plain, _caller("alice"))  # found by project instead
    assert usable_endpoints([row, plain], _caller("alice"), shared_only=True) == [row]


def test_lifecycle_predicate_is_owner_or_admin():
    from umrs.orchestrator.endpoint_access import may_manage

    row = _owner_row()
    assert may_manage(row, user_id="alice", is_admin=False)
    assert not may_manage(row, user_id="bob", is_admin=False)
    assert not may_manage(row, user_id=None, is_admin=False)
    assert may_manage(row, user_id="root", is_admin=True)
    orphan = _add(EndpointRegistry(), "orphan", access_base="owner")
    assert not may_manage(orphan, user_id="", is_admin=False)


# ── the registry fails closed ───────────────────────────────────────────


def test_project_keyed_selection_never_returns_an_owner_base_row(registry):
    _owner_row(registry)
    assert registry.get(PROJECT, MODEL) is None
    assert registry.get(PROJECT, MODEL, variant=None, prefer_warm=False) is None
    assert registry.select_endpoint(PROJECT, MODEL) is None
    assert registry.list_all(project_id=PROJECT) == []
    assert registry._find_candidates(PROJECT, MODEL) == []


def test_served_name_and_variant_lookups_skip_owner_base_rows(registry):
    row = _owner_row(registry, served_model_name="Served/Name")
    row.variant = "128k"
    assert registry.get(PROJECT, "Served/Name") is None
    assert registry.get(PROJECT, MODEL, variant="128k") is None
    assert registry.select_endpoint(PROJECT, "Served/Name", variant="128k") is None


def test_lifecycle_and_operator_listings_name_the_rows_explicitly(registry):
    row = _owner_row(registry)
    plain = _add(registry, "plain")
    assert registry.list_all(project_id=PROJECT, include_owner_base=True) == [row, plain]
    assert registry.get(PROJECT, MODEL, include_owner_base=True) is row
    assert registry.list_all() == [row, plain]  # no project: operator view, unchanged
    assert registry.get_by_job_id("a-own") is row
    assert registry.get(PROJECT, MODEL) is plain  # the project row is still found


def test_to_dict_names_only_the_owner_base(registry):
    assert _owner_row(registry).to_dict()["access_base"] == "owner"
    assert "access_base" not in _add(registry, "plain").to_dict()


def test_shared_selection_returns_the_owners_own_row_only_to_those_it_admits(registry):
    row = _owner_row(registry)
    assert registry.select_shared_endpoint(_caller("alice"), MODEL) is row
    assert registry.select_shared_endpoint(_caller("bob"), MODEL) is None
    row.metadata["access"] = ["user:bob"]
    assert registry.select_shared_endpoint(_caller("bob"), MODEL) is row


# ── routing ─────────────────────────────────────────────────────────────


def test_routable_rows_with_and_without_a_caller(registry, monkeypatch):
    monkeypatch.setattr(llm_api, "gate_rows", lambda rows, _project: list(rows))
    row = _owner_row(registry)
    plain = _add(registry, "plain")
    models = (MODEL,)
    assert llm_api._routable_rows(registry, PROJECT, None, models) == [plain]
    assert llm_api._routable_rows(registry, PROJECT, _caller("bob"), models) == [plain]
    assert llm_api._routable_rows(registry, PROJECT, _caller("alice"), models) == [row, plain]


def _complete(registry, user):
    app = FastAPI()
    app.include_router(llm_api.router)
    app.dependency_overrides[get_registry] = lambda: registry
    seen = {}

    async def fake_request(self, method, url, **kwargs):
        seen["url"] = str(url)
        return httpx.Response(200, json={"choices": [{"text": "A"}]})

    with patch.object(httpx.AsyncClient, "request", fake_request):
        response = TestClient(app).post(
            "/umrs/llm/v1/completions",
            json={"model": MODEL, "prompt": "p", "max_tokens": 1},
            headers={"x-user-id": user, "x-project-id": PROJECT},
        )
    return response, seen


def test_the_owner_is_routed_and_a_project_member_is_not(registry):
    _owner_row(registry)
    routed, seen = _complete(registry, "alice")
    assert routed.status_code == 200, routed.text
    assert "node-a-own:4000" in seen["url"]
    refused, seen = _complete(registry, "bob")
    assert refused.status_code == 503, refused.text
    assert "url" not in seen


def test_a_member_is_routed_once_the_owner_widens_to_the_project(registry):
    _owner_row(registry, access=[f"project:{PROJECT}"])
    routed, seen = _complete(registry, "bob")
    assert routed.status_code == 200, routed.text
    assert "node-a-own:4000" in seen["url"]


def test_model_listing_shows_an_owner_base_row_only_to_its_owner(registry, monkeypatch):
    async def fake_models(ep):
        return [{"id": ep.model, "object": "model"}]

    monkeypatch.setattr(llm_api, "_fetch_endpoint_models", fake_models)
    _owner_row(registry)
    app = FastAPI()
    app.include_router(llm_api.router)
    app.dependency_overrides[get_registry] = lambda: registry
    client = TestClient(app)

    def listed(user):
        headers = {"x-user-id": user, "x-project-id": PROJECT}
        return [m["id"] for m in client.get("/umrs/llm/v1/models", headers=headers).json()["data"]]

    assert listed("alice") == [MODEL]
    assert listed("bob") == []


def test_active_listing_shows_an_owner_base_row_only_to_its_owner(registry, client, monkeypatch):
    async def all_live(_registry, endpoints):
        return endpoints

    monkeypatch.setattr(endpoints_api, "_filter_live_ready_endpoints", all_live)
    _owner_row(registry)

    def active(user, **params):
        headers = {"x-user-id": user, "x-project-id": PROJECT}
        response = client.get("/umrs/endpoints/active", headers=headers, params=params)
        return [row["job_id"] for row in response.json()["endpoints"]]

    assert active("alice") == ["a-own"]
    assert active("alice", model=MODEL) == ["a-own"]
    assert active("bob") == []
    assert active("bob", model=MODEL) == []


def test_callerless_consumers_do_not_see_owner_base_rows(registry):
    from umrs.api.vision import _has_project_access
    from umrs.orchestrator.endpoint_relay import _owned
    from umrs.orchestrator.registry_route import registry_rows
    from umrs.server.step_router import _own_live_endpoint

    row = _owner_row(registry)
    assert not _has_project_access(row, PROJECT)
    assert not endpoints_api._health_detail_visible(row, PROJECT)
    assert endpoints_api._health_detail_visible(row, None)  # admin: every row
    assert _own_live_endpoint(registry, "", MODEL) is None  # empty project lists all
    assert _own_live_endpoint(registry, PROJECT, MODEL) is None
    assert registry_rows(PROJECT, "any", registry) == []
    assert not _owned(SimpleNamespace(project_id=PROJECT, model=MODEL), row)


def test_callerless_consumers_keep_project_base_rows(registry):
    from umrs.api.vision import _has_project_access
    from umrs.orchestrator.endpoint_relay import _owned
    from umrs.server.step_router import _own_live_endpoint

    plain = _add(registry, "plain")
    assert _has_project_access(plain, PROJECT)
    assert endpoints_api._health_detail_visible(plain, PROJECT)
    assert _own_live_endpoint(registry, PROJECT, MODEL) is plain
    assert _owned(SimpleNamespace(project_id=PROJECT, model=MODEL), plain)


def test_an_owner_base_row_shared_with_everyone_reaches_background_routing(registry):
    from umrs.orchestrator.registry_route import registry_rows

    row = _owner_row(registry, access=["system"])
    assert registry_rows(PROJECT, "any", registry) == [row]
    assert registry_rows("proj-b", "any", registry) == [row]


def test_grant_write_authority_on_an_owner_base_row_is_the_owners(registry, monkeypatch):
    from umrs.api import grants

    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: registry)
    _owner_row(registry)
    _add(registry, "orphan", access_base="owner")

    def writable(job, user):
        return grants._endpoint_writable(job, SimpleNamespace(user_id=user, project_id=PROJECT))

    assert writable("a-own", "alice")
    assert not writable("a-own", "bob")
    assert not writable("a-own", "")  # no user id: never the project's
    assert not writable("orphan", "alice")


# ── provisioning ────────────────────────────────────────────────────────


def test_a_user_scope_model_is_provisioned_owner_base(strict, service, client, monkeypatch):
    _catalog(monkeypatch, _entry("user", owner="alice"))
    response = _provision(client, _signed("alice"))
    assert response.status_code == 202, response.text
    metadata = service.requests[0].metadata
    assert metadata["access_base"] == "owner"
    assert metadata["owner_id"] == "alice"


def test_project_and_system_models_stay_project_base(strict, service, client, monkeypatch):
    _catalog(monkeypatch, _entry("system"), _entry("project", project=PROJECT, name="proj-model"))
    assert _provision(client, _signed("alice")).status_code == 202
    assert _provision(client, _signed("alice"), model="proj-model").status_code == 202
    assert ["access_base" in r.metadata for r in service.requests] == [False, False]


def test_a_system_tier_endpoint_is_never_owner_base_by_default(
    strict, service, client, monkeypatch
):
    """The relay's service replicas (system tier, admin) must stay rows the
    relay and every project-keyed consumer still find."""
    _catalog(monkeypatch, _entry("user", owner="root"))
    root = _signed("root", admin=True)
    assert _provision(client, root, tier="system").status_code == 202
    assert _provision(client, root, tier="user", prefer_warm=False).status_code == 202
    assert [r.metadata.get("access_base") for r in service.requests] == [None, "owner"]


def test_the_owner_may_open_or_close_the_base_explicitly(strict, service, client, monkeypatch):
    _catalog(monkeypatch, _entry("user", owner="alice"), _entry("system", name="site-model"))
    opened = _provision(client, _signed("alice"), access_base="project")
    closed = _provision(client, _signed("alice"), model="site-model", access_base="owner")
    assert (opened.status_code, closed.status_code) == (202, 202), (opened.text, closed.text)
    assert "access_base" not in service.requests[0].metadata
    assert service.requests[1].metadata["access_base"] == "owner"
    assert service.requests[1].metadata["owner_id"] == "alice"


def test_owner_base_needs_a_user_to_own_the_row(service, client, monkeypatch):
    _catalog(monkeypatch, _entry("system"))
    anonymous = {"x-project-id": PROJECT}  # mvp: a project, no user
    refused = _provision(client, anonymous, access_base="owner")
    assert refused.status_code == 400, refused.text
    assert service.requests == []
    assert _provision(client, anonymous, access_base="bogus").status_code == 422


def test_warm_reuse_never_hands_an_owner_base_endpoint_to_a_member(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("system"))
    _owner_row(registry)
    own = _provision(client, _signed("alice"))
    assert (own.status_code, own.json()["job_id"]) == (200, "a-own")
    other = _provision(client, _signed("bob"))
    assert (other.status_code, other.json()["job_id"]) == (202, "job-new")
    assert len(service.requests) == 1  # only bob's request provisioned


def test_the_scope_check_runs_before_warm_reuse(strict, service, client, registry, monkeypatch):
    """A member who can only name alice's user model gets the 403, not her
    endpoint: project-base here, so the old order returned it warm."""
    _catalog(monkeypatch, _entry("user", owner="alice"))
    _add(registry, "a-open", owner_id="alice")
    response = _provision(client, _signed("bob"))
    assert response.status_code == 403, response.text
    assert "user-scope" in response.text
    assert service.requests == []
    assert _provision(client, _signed("alice")).json()["job_id"] == "a-open"


def test_in_flight_dedupe_is_the_owners_own(strict, service, client, registry, monkeypatch):
    _catalog(monkeypatch, _entry("system"))
    _owner_row(registry, ready=False)
    assert registry.get_by_job_id("a-own").status == EndpointStatus.PROVISIONING
    own = _provision(client, _signed("alice"))
    assert (own.status_code, own.json()["job_id"]) == (202, "a-own")
    assert service.requests == []  # the owner does not double-provision
    other = _provision(client, _signed("bob"))
    assert (other.status_code, other.json()["job_id"]) == (202, "job-new")


def test_in_flight_dedupe_of_a_project_row_is_unchanged(
    strict, service, client, registry, monkeypatch
):
    _catalog(monkeypatch, _entry("system"))
    _add(registry, "shared-flight", ready=False, owner_id="alice")
    response = _provision(client, _signed("bob"))
    assert (response.status_code, response.json()["job_id"]) == (202, "shared-flight")
    assert service.requests == []


# ── caller-aware name resolution ────────────────────────────────────────


def _resolved_ref(user, project=PROJECT):
    entry = endpoints_api._resolve_model_entry_for_caller(MODEL, user_id=user, project_id=project)
    return entry and entry["storage_ref"]


def test_a_name_resolves_to_the_callers_own_model_first(monkeypatch):
    _catalog(
        monkeypatch,
        _entry("system"),
        _entry("project", project=PROJECT),
        _entry("user", owner="alice"),
        _entry("user", owner="bob"),
    )
    assert _resolved_ref("alice") == f"/models/user/alice/{MODEL}"
    assert _resolved_ref("bob") == f"/models/user/bob/{MODEL}"
    assert _resolved_ref("carol") == f"/models/project/{PROJECT}/{MODEL}"
    assert _resolved_ref("carol", project="proj-b") == f"/models/system/site/{MODEL}"
    # The optional identity arguments of the old resolver do the same.
    own = endpoints_api._resolve_registered_model_entry(MODEL, user_id="bob", project_id=PROJECT)
    assert own["owner_id"] == "bob"
    # Without an identity: today's order (system first).
    assert endpoints_api._resolve_registered_model_entry(MODEL)["scope"] == "system"


def test_another_users_model_is_never_resolved_as_usable(monkeypatch):
    _catalog(monkeypatch, _entry("user", owner="bob"), _entry("project", project="proj-b"))
    from fastapi import HTTPException

    entry = endpoints_api._resolve_model_entry_for_caller(
        MODEL, user_id="alice", project_id=PROJECT
    )
    assert entry["scope"] in ("user", "project")  # resolved only to be refused
    with pytest.raises(HTTPException) as refused:
        endpoints_api._authorize_model_entry_for_caller(entry, "alice", PROJECT)
    assert refused.value.status_code == 403


def test_a_failing_store_is_not_masked_by_the_fallback(monkeypatch):
    class _Broken:
        def list_models(self, _ctx, **_kwargs):
            raise RuntimeError("database gone")

    monkeypatch.setattr(models_api, "_model_store", _Broken())
    monkeypatch.setattr(
        endpoints_api, "_resolve_registered_model_entry", lambda _name: {"scope": "system"}
    )
    assert _resolved_ref("alice") is None


def test_provision_serves_the_callers_own_model_of_a_shared_name(
    strict, service, client, monkeypatch
):
    _catalog(
        monkeypatch, _entry("system"), _entry("user", owner="alice"), _entry("user", owner="bob")
    )
    for user in ("alice", "bob", "carol"):
        assert _provision(client, _signed(user), prefer_warm=False).status_code == 202
    assert [r.model_path for r in service.requests] == [
        f"/models/user/alice/{MODEL}",
        f"/models/user/bob/{MODEL}",
        f"/models/system/site/{MODEL}",
    ]
    assert [r.metadata.get("access_base") for r in service.requests] == ["owner", "owner", None]


# ── lifecycle: owner or admin ───────────────────────────────────────────


def _listed(client, headers, **params):
    response = client.get("/umrs/endpoints", headers=headers, params=params)
    assert response.status_code == 200, response.text
    return sorted(row["job_id"] for row in response.json()["endpoints"])


def test_endpoint_list_shows_an_owner_base_row_to_owner_and_admin(
    strict, client, registry, monkeypatch
):
    async def unpruned(_registry, endpoints):
        return endpoints

    monkeypatch.setattr(endpoints_api, "_prune_ghost_ready", unpruned)
    _owner_row(registry)
    _add(registry, "plain")
    assert _listed(client, _signed("alice")) == ["a-own", "plain"]
    assert _listed(client, _signed("bob")) == ["plain"]
    assert _listed(client, _signed("root", admin=True)) == ["a-own", "plain"]
    assert _listed(client, _signed("root", "ops", admin=True), all_projects=True) == [
        "a-own",
        "plain",
    ]


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("get", "/umrs/endpoints/a-own", None),
        ("delete", "/umrs/endpoints/a-own/deprovision", None),
        ("put", "/umrs/endpoints/a-own/access", {"access": [f"project:{PROJECT}"]}),
        ("put", "/umrs/endpoints/a-own/used", None),
        ("post", "/umrs/endpoints/a-own/refresh", None),
        ("post", "/umrs/endpoints/a-own/upgrade", {"model_path": "/home/bob/weights"}),
    ],
)
def test_a_project_member_gets_not_found_on_an_owner_base_row(
    strict, service, client, registry, method, path, body
):
    row = _owner_row(registry)
    response = client.request(method, path, json=body, headers=_signed("bob"))
    assert response.status_code == 404, response.text
    assert registry.get_by_job_id("a-own") is row
    assert "access" not in row.metadata
    assert service.deprovisions == []


def test_the_metrics_proxy_follows_the_owner_rule(client, registry, monkeypatch):
    """mvp identity: in strict mode this route resolves no signed project."""

    async def upstream(_url, _headers):
        return httpx.Response(200, text="up 1")

    monkeypatch.setattr(endpoints_api, "_fetch_upstream_metrics", upstream)
    _owner_row(registry)

    def scrape(user):
        headers = {"x-user-id": user, "x-project-id": PROJECT}
        return client.get("/umrs/endpoints/a-own/metrics", headers=headers).status_code

    assert scrape("bob") == 404
    assert scrape("alice") == 200


def test_the_owner_reads_rescopes_and_stops_an_owner_base_row(
    strict, service, client, registry, monkeypatch
):
    async def unrefreshed(_registry, endpoint):
        return endpoint

    monkeypatch.setattr(endpoints_api, "_refresh_endpoint_readiness", unrefreshed)
    row = _owner_row(registry)
    alice = _signed("alice")
    detail = client.get("/umrs/endpoints/a-own", headers=alice)
    assert detail.status_code == 200, detail.text
    assert detail.json()["access_base"] == "owner"
    widened = client.put(
        "/umrs/endpoints/a-own/access", json={"access": [f"project:{PROJECT}"]}, headers=alice
    )
    assert widened.status_code == 200, widened.text
    assert row.metadata["access"] == [f"project:{PROJECT}"]
    assert row.metadata["access_base"] == "owner"  # the list widens, the base stays
    stopped = client.delete("/umrs/endpoints/a-own/deprovision", headers=alice)
    assert stopped.status_code == 204, stopped.text
    assert service.deprovisions == ["a-own"]


def test_an_admin_manages_an_owner_base_row(strict, service, client, registry):
    row = _owner_row(registry)
    root = _signed("root", admin=True)
    rescoped = client.put(
        "/umrs/endpoints/a-own/access", json={"access": ["user:bob"]}, headers=root
    )
    assert rescoped.status_code == 200, rescoped.text
    assert row.metadata["access"] == ["user:bob"]
    assert client.delete("/umrs/endpoints/a-own/deprovision", headers=root).status_code == 204
    assert service.deprovisions == ["a-own"]


def test_an_unidentified_caller_never_owns_a_row(client, registry):
    """mvp: a user id with no resolved project is not evidence of ownership."""
    _owner_row(registry)
    response = client.get("/umrs/endpoints/a-own", headers={"x-user-id": "alice"})
    assert response.status_code == 404, response.text


def _set_base(client, headers, base, access=()):
    body = {"access": list(access), "access_base": base}
    return client.put("/umrs/endpoints/e1/access", json=body, headers=headers)


def test_the_owner_switches_the_base_both_ways(strict, client, registry):
    row = _owner_row(registry, job="e1")
    opened = _set_base(client, _signed("alice"), "project")
    assert opened.status_code == 200, opened.text
    assert row.metadata["access_base"] == "project"
    assert opened.json()["access_base"] is None  # only the owner base is named
    assert registry.get(PROJECT, MODEL) is row  # the project finds it again
    closed = _set_base(client, _signed("alice"), "owner")
    assert closed.status_code == 200, closed.text
    assert closed.json()["access_base"] == "owner"
    assert registry.get(PROJECT, MODEL) is None


def test_only_the_owner_or_an_admin_switches_the_base(strict, client, registry):
    row = _add(registry, "e1", owner_id="alice")  # project base: bob may set the list
    assert _set_base(client, _signed("bob"), "owner").status_code == 403
    assert "access_base" not in row.metadata
    assert "access" not in row.metadata  # a refused switch changes nothing
    assert _set_base(client, _signed("root", admin=True), "owner").status_code == 200
    assert row.metadata["access_base"] == "owner"


def test_a_row_without_an_owner_cannot_become_owner_base(strict, client, registry):
    row = _add(registry, "e1")
    refused = _set_base(client, _signed("root", admin=True), "owner")
    assert refused.status_code == 400, refused.text
    assert "access_base" not in row.metadata


def test_the_existing_access_body_shape_still_works(strict, client, registry):
    row = _add(registry, "e1", owner_id="alice")
    response = client.put(
        "/umrs/endpoints/e1/access", json={"access": ["user:carol"]}, headers=_signed("bob")
    )
    assert response.status_code == 200, response.text
    assert row.metadata == {"owner_id": "alice", "access": ["user:carol"]}


# ── the other provision seams ───────────────────────────────────────────


def test_the_durable_provision_seam_records_the_owner_base():
    from umrs.orchestrator.endpoint_access import owner_base_metadata

    assert owner_base_metadata("user", "alice") == {"owner_id": "alice", "access_base": "owner"}
    assert owner_base_metadata("user", "") == {}
    assert owner_base_metadata("project", "alice") == {}
    assert owner_base_metadata("system", "alice") == {}
    assert owner_base_metadata("user", "alice", "system") == {}
    assert owner_base_metadata("user", "alice", "user")["access_base"] == "owner"


def test_the_durable_job_finds_the_owner_base_row_it_registered(registry):
    from umrs.orchestrator.durable import DurableOrchestrationService

    _add(registry, "other-plain")
    mine = _owner_row(registry, durable_job_id="durable-1")
    facade = SimpleNamespace(orchestration_service=SimpleNamespace(registry=registry))
    request = SimpleNamespace(project_id=PROJECT, model=MODEL)
    found = DurableOrchestrationService._provisioned_endpoint(facade, "durable-1", request)
    assert found is mine
    fallback = DurableOrchestrationService._provisioned_endpoint(facade, "durable-2", request)
    assert fallback.job_id == "other-plain"


def test_a_co_served_row_keeps_its_primarys_base():
    from umrs.orchestrator.co_serve import row_metadata

    spec = SimpleNamespace(name="vision2", aliases=(), model_type="vision", adapter="sam3")
    primary = {"owner_id": "alice", "access_base": "owner", "access": ["user:bob"]}
    metadata = row_metadata(spec, "job-1", primary, "node-a", 4100)
    assert metadata["access_base"] == "owner"
    assert metadata["owner_id"] == "alice"
    assert "access_base" not in row_metadata(spec, "job-1", {"owner_id": "alice"}, "node-a", 4100)


async def test_an_in_process_call_without_identity_is_neither_owner_nor_admin(
    service, registry, monkeypatch
):
    """A direct call of the route function leaves FastAPI ``Depends`` objects
    as the identity arguments: they must not read as an admin."""
    from fastapi import HTTPException

    monkeypatch.setattr("umrs.api.audit_events.emit_audit", lambda *_a, **_k: None)
    monkeypatch.setattr("umrs.api.governance.record_resource_deleted", lambda *_a, **_k: None)
    _owner_row(registry)
    _add(registry, "plain")
    with pytest.raises(HTTPException) as refused:
        await endpoints_api.deprovision_endpoint(
            job_id="a-own", force=False, project_id=PROJECT, registry=registry
        )
    assert refused.value.status_code == 404
    await endpoints_api.deprovision_endpoint(
        job_id="plain", force=False, project_id=PROJECT, registry=registry
    )
    assert service.deprovisions == ["plain"]


async def test_the_relay_retires_its_rows_as_the_operator(monkeypatch):
    from umrs.server import endpoint_relay

    calls = []

    async def record(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(endpoints_api, "deprovision_endpoint", record)
    policy = SimpleNamespace(user="svc-user")
    action = SimpleNamespace(job_id="j1", project_id="svc", model=MODEL, reason="test")
    await endpoint_relay._retire(policy, action, None)
    assert calls[0]["is_admin"] is True
    assert calls[0]["requesting_user"] == "svc-user"
    assert (calls[0]["job_id"], calls[0]["project_id"]) == ("j1", "svc")
