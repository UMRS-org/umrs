"""``POST /umrs/endpoints/{job_id}/keep`` and the release fields (ADR-123 slice 2).

An endpoint a workflow run started with ``keep: run`` stops once its run is
done; its owner (or an admin) may keep it past the run. Endpoint responses
carry the row's release state and run lease count; the run that started a
row only shows to a viewer who manages it.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import endpoints as endpoints_api
from umrs.api._endpoint_release import release_fields_for
from umrs.orchestrator.endpoint_registry import EndpointRegistry, get_registry

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "keep-api-secret"
PROJECT = "proj-a"
MODEL = "own-model"
RUN = "wf-run-1"


def _signed(user: str, admin: bool = False, project: str = PROJECT) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, admin),
    }


@pytest.fixture
def registry() -> EndpointRegistry:
    return EndpointRegistry()


@pytest.fixture
def audits(monkeypatch) -> list[tuple[str, dict[str, Any]]]:
    seen: list[tuple[str, dict[str, Any]]] = []

    def emit(event: str, **kwargs: Any) -> None:
        seen.append((event, kwargs))

    monkeypatch.setattr("umrs.api.audit_events.emit_audit", emit)
    return seen


@pytest.fixture
def client(registry, monkeypatch):
    async def same(_registry, endpoints):
        return endpoints

    async def unrefreshed(_registry, endpoint):
        return endpoint

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setattr(endpoints_api, "_prune_ghost_ready", same)
    monkeypatch.setattr(endpoints_api, "_refresh_endpoint_readiness", unrefreshed)
    app = FastAPI()
    app.include_router(endpoints_api.router)
    app.dependency_overrides[get_registry] = lambda: registry
    return TestClient(app, raise_server_exceptions=False)


def _row(
    registry: EndpointRegistry,
    job: str = "j1",
    *,
    hard: bool = True,
    started: bool = True,
    **metadata: Any,
) -> Any:
    window = {"serve_sec": 1800, "serve_ceiling_sec": 3600, "hard_deadline": True}
    registry.register(
        project_id=PROJECT,
        model=MODEL,
        job_id=job,
        host="node",
        port=4000,
        ttl_sec=0 if hard else 600,
        metadata={
            **(window if hard else {}),
            "owner_id": "alice",
            **({"started_by_run": RUN} if started else {}),
            **metadata,
        },
    )
    registry.mark_ready(job)
    return registry.get_by_job_id(job)


def _run_started(registry: EndpointRegistry, job: str = "j1", **metadata: Any) -> Any:
    row = _row(registry, job, **metadata)
    registry.run_release.mark_run_started(job, RUN, "tok", "alice", PROJECT, "run")
    registry.run_release.add_lease(job, RUN, "tok", PROJECT)
    return row


def _keep(client, job: str = "j1", user: str = "alice", admin: bool = False):
    return client.post(f"/umrs/endpoints/{job}/keep", headers=_signed(user, admin))


def _reason(response) -> str:
    return str(response.json())


# ── keep ───────────────────────────────────────────────────────────────────


def test_keep_clears_release(client, registry, audits):
    """Before, there was no keep route (404): a run-started row could not be
    kept past its run."""
    _run_started(registry)

    response = _keep(client)

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["job_id"], body["release"], body["kept_by"]) == ("j1", "kept", "alice")
    assert body["started_by_run"] == RUN
    assert body["expires_at"] is not None
    assert registry.run_release.get("j1").state == "kept"
    assert audits == [
        (
            "endpoint.kept",
            {
                "actor": "alice",
                "project_id": PROJECT,
                "details": {"job_id": "j1", "owner": "alice", "execution_id": RUN},
            },
        )
    ]


def test_keep_idempotent(client, registry):
    _run_started(registry)

    assert _keep(client).status_code == 200
    again = _keep(client)

    assert again.status_code == 200, again.text
    assert (again.json()["release"], again.json()["kept_by"]) == ("kept", "alice")


def test_keep_non_owner_member_403(client, registry):
    """Keeping hands the run's cost to the owner: a member who may extend or
    stop the row may not keep it."""
    _run_started(registry)

    response = _keep(client, user="bob")

    assert response.status_code == 403, response.text
    assert registry.run_release.get("j1").state == "run"


def test_keep_of_a_foreign_owner_base_row_is_not_found(client, registry):
    _run_started(registry, access_base="owner")

    assert _keep(client, user="bob").status_code == 404


def test_admin_may_keep(client, registry):
    _run_started(registry)

    response = _keep(client, user="root", admin=True)

    assert response.status_code == 200, response.text
    assert registry.run_release.get("j1").kept_by == "root"


def test_keep_not_run_started_409(client, registry):
    _row(registry, started=False)

    response = _keep(client)

    assert response.status_code == 409, response.text
    assert "not_run_started" in _reason(response)


def test_keep_releasing_409(client, registry):
    _run_started(registry)
    registry.run_release.drop_lease("j1", RUN, "tok")
    assert registry.run_release.claim("j1")

    response = _keep(client)

    assert response.status_code == 409, response.text
    assert "endpoint_releasing" in _reason(response)
    assert registry.run_release.get("j1").state == "releasing"


def test_keep_on_co_row_409(client, registry):
    _run_started(registry)
    _row(registry, "j1:vision", co_served_by="j1")

    response = _keep(client, job="j1:vision")

    assert response.status_code == 409, response.text
    assert registry.run_release.get("j1").state == "run"


def test_keep_of_a_row_without_a_window_409(client, registry):
    _row(registry, hard=False)
    registry.run_release.mark_run_started("j1", RUN, "tok", "alice", PROJECT, "run")

    response = _keep(client)

    assert response.status_code == 409, response.text
    assert "no_window" in _reason(response)
    assert registry.run_release.get("j1").state == "run"


def test_keep_of_an_unknown_row_404(client, registry):
    assert _keep(client, job="nope").status_code == 404


# ── release fields in responses ────────────────────────────────────────────


def test_response_shows_release_and_lease_count(client, registry):
    """Before, a response said nothing of the run release."""
    _run_started(registry)
    _row(registry, "plain", started=False)

    status = client.get("/umrs/endpoints/j1", headers=_signed("alice")).json()
    assert (status["release"], status["run_leases"], status["started_by_run"]) == ("run", 1, RUN)

    listed = client.get("/umrs/endpoints", headers=_signed("alice")).json()["endpoints"]
    by_job = {e["job_id"]: e for e in listed}
    assert (by_job["j1"]["release"], by_job["j1"]["run_leases"]) == ("run", 1)
    assert (by_job["plain"]["release"], by_job["plain"]["run_leases"]) == (None, 0)
    assert by_job["plain"]["started_by_run"] is None


def test_a_co_row_shows_its_primarys_release(client, registry):
    _run_started(registry)
    _row(registry, "j1:vision", co_served_by="j1")

    status = client.get("/umrs/endpoints/j1:vision", headers=_signed("alice")).json()

    assert (status["release"], status["run_leases"]) == ("run", 1)


def test_started_by_run_hidden_from_non_manager(registry):
    """A user of a row shared from another project sees the release state
    but not the run that started it; owner, members and admins see it."""
    row = _run_started(registry, access=["project:proj-b"])

    def fields(**viewer: Any) -> dict[str, Any]:
        return release_fields_for(registry, [row], **viewer)[0]

    outsider = fields(project_id="proj-b", user_id="carol", is_admin=False)
    assert outsider == {"release": "run", "run_leases": 1}
    assert fields(project_id=PROJECT, user_id="bob", is_admin=False)["started_by_run"] == RUN
    assert fields(project_id="proj-b", user_id="alice", is_admin=False)["started_by_run"] == RUN
    assert fields(project_id=None, user_id=None, is_admin=True)["started_by_run"] == RUN


def test_started_by_run_hidden_on_an_owner_base_row_from_members(registry):
    row = _run_started(registry, access_base="owner")

    fields = release_fields_for(registry, [row], project_id=PROJECT, user_id="bob", is_admin=False)

    assert "started_by_run" not in fields[0]


def test_a_store_error_shows_no_release_state(registry, monkeypatch):
    row = _run_started(registry)

    class _Broken:
        def views(self, _jobs: Any) -> dict:
            raise RuntimeError("store down")

    monkeypatch.setattr(registry, "_run_release", _Broken())

    assert release_fields_for(
        registry, [row], project_id=PROJECT, user_id="alice", is_admin=False
    ) == [{"release": None, "run_leases": 0, "started_by_run": RUN}]


# ── extend leaves the release alone and says so ────────────────────────────


def test_extend_response_carries_release(client, registry):
    """Before, extend said nothing of the release: a caller could not tell
    the row still stops when its run ends."""
    _run_started(registry)

    response = client.post(
        "/umrs/endpoints/j1/extend", json={"add_sec": 600}, headers=_signed("alice")
    )

    assert response.status_code == 200, response.text
    assert response.json()["release"] == "run"
    assert registry.run_release.get("j1").state == "run"


def test_extend_of_an_untracked_row_has_no_release(client, registry):
    _row(registry, started=False)

    response = client.post(
        "/umrs/endpoints/j1/extend", json={"add_sec": 600}, headers=_signed("alice")
    )

    assert response.status_code == 200, response.text
    assert response.json()["release"] is None


def test_keep_route_is_registered():
    paths = {
        (route.path, method)
        for route in endpoints_api.router.routes
        for method in getattr(route, "methods", set()) or set()
    }
    assert ("/umrs/endpoints/{job_id}/keep", "POST") in paths
