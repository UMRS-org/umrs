"""Bounded serving windows (ADR-122 amendment, 2026-12-04).

On a site with ``scheduler.serve_max_sec`` (RIKYU bills GPU hours) a
non-admin's endpoint gets a window: the request's ``serve_sec`` (or a chosen
``ttl_sec``, else the site default), raised to ``serve_min_sec``, refused
above the ceiling. Its clock starts at its first READY, the janitor never
renews it and reaps it at the deadline, ``POST /{job_id}/extend`` moves the
deadline up to the ceiling, and its Slurm job asks for ceiling + load margin
with no ``--time-min``.

Option 1 (2026-12-04): a named ``serve_sec`` is a hard deadline on every
site, for admins too; where the site sets no ``serve_max_sec`` the ceiling
is its Slurm ``time_limit`` (30 days when unlimited). Requests without
``serve_sec`` keep the old TTL behaviour on uncapped sites and for admins.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import endpoints as endpoints_api
from umrs.api import models as models_api
from umrs.orchestrator.base import JobInfo, JobStatus
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus, get_registry
from umrs.orchestrator.janitor import Janitor, JanitorConfig
from umrs.orchestrator.remote_slurm_backend import RemoteSlurmBackend
from umrs.orchestrator.site_config import SchedulerConfig, SiteConfig

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "serve-window-secret"
PROJECT = "proj-a"
MODEL = "own-model"
RIKYU = {
    "serve_default_sec": 3600,
    "serve_max_sec": 14400,
    "serve_load_margin_sec": 1800,
    "serve_min_sec": 300,
}


# ── helpers ─────────────────────────────────────────────────────────────


def _site(**scheduler: Any) -> SiteConfig:
    site = SiteConfig(name="rikyu-test")
    for key, value in scheduler.items():
        setattr(site.scheduler, key, value)
    return site


def _signed(user: str, admin: bool = False) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": PROJECT,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, PROJECT, admin),
    }


class _Store:
    """The model store, honouring the caller's context like the real ACL:
    system for all, project for members, user scope for its owner."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self._entries = entries

    @staticmethod
    def _visible(entry: dict[str, Any], ctx: Any) -> bool:
        scope = entry.get("scope")
        if ctx.is_admin or scope == "system":
            return True
        if scope == "project":
            return entry.get("project_id") in ctx.project_memberships
        return entry.get("owner_id") == ctx.user_id

    def list_models(self, ctx: Any, limit: int = 100) -> list[Any]:
        return [
            SimpleNamespace(name=e["name"], to_dict=lambda e=e: dict(e))
            for e in self._entries[:limit]
            if self._visible(e, ctx)
        ]


def _entry(name: str = MODEL, scope: str = "system", owner: str | None = None, **extra):
    return {
        "name": name,
        "scope": scope,
        "owner_id": owner,
        "project_id": None,
        "storage_ref": f"/models/{scope}/{owner or 'site'}/{name}",
        "model_type": "llm",
        **extra,
    }


class _Service:
    """Records the service request; registers the row as the real one does."""

    def __init__(self, registry: EndpointRegistry) -> None:
        self.registry = registry
        self.requests: list[Any] = []

    async def provision(self, request):
        from umrs.orchestrator.service import ProvisionResult

        self.requests.append(request)
        job = f"job-{len(self.requests)}"
        self.registry.register(
            project_id=request.project_id,
            model=request.model,
            job_id=job,
            host="node",
            port=4000,
            backend="slurm-remote",
            ttl_sec=request.ttl_sec,
            metadata=dict(request.metadata),
        )
        return ProvisionResult(success=True, job_id=job)


@pytest.fixture
def registry() -> EndpointRegistry:
    return EndpointRegistry()


@pytest.fixture
def site(monkeypatch):
    holder = {"site": _site(**RIKYU)}
    monkeypatch.setattr(
        "umrs.orchestrator.site_config.get_site_config", lambda *_a, **_k: holder["site"]
    )
    return holder


@pytest.fixture
def service(monkeypatch, registry, site):
    async def alive(_service, _job_id):
        return True

    stub = _Service(registry)
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setattr(endpoints_api, "_check_requesting_user_gate", lambda _user: None)
    monkeypatch.setattr(endpoints_api, "_is_backend_job_alive", alive)
    monkeypatch.setattr("umrs.orchestrator.service.get_orchestration_service", lambda: stub)
    monkeypatch.setattr("umrs.api._endpoint_access.widest_access_cap", lambda: "project")
    monkeypatch.setattr(models_api, "_model_store", _Store([_entry()]))
    return stub


@pytest.fixture
def client(registry):
    app = FastAPI()
    app.include_router(endpoints_api.router)
    app.dependency_overrides[get_registry] = lambda: registry
    return TestClient(app, raise_server_exceptions=False)


def _provision(client, user="alice", admin=False, **body):
    payload = {"model": MODEL, "wait": False, **body}
    return client.post("/umrs/endpoints/provision", json=payload, headers=_signed(user, admin))


def _window(service) -> tuple[int, int | None, dict[str, Any]]:
    request = service.requests[-1]
    return request.ttl_sec, request.time_limit_sec, request.metadata


# ── the window a provision gets ─────────────────────────────────────────


def test_a_capped_site_gives_the_default_window(service, client):
    assert _provision(client).status_code == 202
    ttl, time_limit, metadata = _window(service)
    assert (ttl, time_limit) == (0, 14400 + 1800)
    assert (metadata["serve_sec"], metadata["serve_ceiling_sec"]) == (3600, 14400)
    assert metadata["hard_deadline"] is True


@pytest.mark.parametrize(("serve_sec", "window"), [(7200, 7200), (14400, 14400), (60, 300)])
def test_serve_sec_names_the_window_and_a_short_one_is_raised(service, client, serve_sec, window):
    assert _provision(client, serve_sec=serve_sec).status_code == 202
    assert _window(service)[2]["serve_sec"] == window


@pytest.mark.parametrize(("ttl_sec", "window"), [(5400, 5400), (0, 3600), (3600, 3600)])
def test_a_chosen_ttl_is_the_window_and_zero_or_default_take_the_site_default(
    service, client, ttl_sec, window
):
    assert _provision(client, ttl_sec=ttl_sec).status_code == 202
    ttl, _time_limit, metadata = _window(service)
    assert (ttl, metadata["serve_sec"]) == (0, window)


@pytest.mark.parametrize("body", [{"serve_sec": 14401}, {"ttl_sec": 86400}])
def test_a_window_above_the_ceiling_is_refused_with_422(service, client, body):
    response = _provision(client, **body)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "14400" in detail and "--for" in detail
    assert response.headers["x-platform-error-code"] == "endpoints.unprocessable"
    assert service.requests == []


def test_an_admin_is_not_capped(service, client):
    """An admin naming no window keeps the old TTL on a capped site."""
    assert _provision(client, user="root", admin=True).status_code == 202
    ttl, time_limit, metadata = _window(service)
    assert (ttl, time_limit) == (3600, None)
    assert "hard_deadline" not in metadata


def test_an_admin_window_is_honoured_up_to_the_site_walltime(service, client):
    """Option 1 (2026-12-04): an admin's --for is a deadline, not the cap."""
    assert _provision(client, user="root", admin=True, serve_sec=7200).status_code == 202
    ttl, time_limit, metadata = _window(service)
    assert (ttl, time_limit) == (0, 4 * 3600)  # the site time_limit 04:00:00
    assert metadata["hard_deadline"] is True
    assert (metadata["serve_sec"], metadata["serve_ceiling_sec"]) == (7200, 4 * 3600)


def test_an_uncapped_site_without_a_window_is_unchanged(service, client, site):
    site["site"] = _site()  # every serve_* key at its default 0
    assert _provision(client).status_code == 202
    ttl, time_limit, metadata = _window(service)
    assert (ttl, time_limit) == (3600, None)
    assert "hard_deadline" not in metadata


def test_an_uncapped_site_keeps_a_chosen_ttl_as_a_ttl(service, client, site):
    """Only serve_sec names a window where the site caps nothing."""
    site["site"] = _site()
    assert _provision(client, ttl_sec=7200).status_code == 202
    ttl, time_limit, metadata = _window(service)
    assert (ttl, time_limit) == (7200, None)
    assert "hard_deadline" not in metadata


def test_an_uncapped_site_honours_a_named_window(service, client, site):
    """--for on rccs/bdrt/octopus: a deadline from READY, ceiling = walltime."""
    site["site"] = _site(time_limit="1-00:00:00")
    assert _provision(client, serve_sec=1800).status_code == 202
    ttl, time_limit, metadata = _window(service)
    assert (ttl, time_limit) == (0, 86400)
    assert metadata["hard_deadline"] is True
    assert (metadata["serve_sec"], metadata["serve_ceiling_sec"]) == (1800, 86400)


def test_an_uncapped_site_refuses_a_window_above_its_walltime(service, client, site):
    site["site"] = _site(time_limit="02:00:00")
    response = _provision(client, serve_sec=3 * 3600)
    assert response.status_code == 422, response.text
    assert "7200" in response.json()["detail"]
    assert service.requests == []


@pytest.mark.parametrize("time_limit", ["0", "UNLIMITED", ""])
def test_an_unlimited_site_bounds_a_named_window_at_thirty_days(time_limit):
    from umrs.orchestrator.serve_window import CHOSEN_WINDOW_FALLBACK_SEC, resolve_window

    sched = _site(time_limit=time_limit).scheduler
    window = resolve_window(sched, serve_sec=3600, ttl_sec=3600, is_admin=False)
    assert window is not None
    assert (window.serve_sec, window.ceiling_sec) == (3600, CHOSEN_WINDOW_FALLBACK_SEC)
    assert window.load_margin_sec == 0


# ── the clock starts at the first READY ─────────────────────────────────


def _hard_row(registry, job="j1", serve_sec=1800, ceiling=14400, **metadata):
    registry.register(
        project_id=PROJECT,
        model=MODEL,
        job_id=job,
        host="node",
        port=4000,
        ttl_sec=0,
        metadata={
            "serve_sec": serve_sec,
            "serve_ceiling_sec": ceiling,
            "hard_deadline": True,
            "owner_id": "alice",
            **metadata,
        },
    )
    return registry.get_by_job_id(job)


def _assert_clock_from_ready(row, serve_sec=1800, ceiling=14400):
    assert row.ready_at is not None
    assert row.expires_at == row.ready_at + timedelta(seconds=serve_sec)
    expected = (row.ready_at + timedelta(seconds=ceiling)).isoformat() + "Z"
    assert row.metadata["serve_ceiling_at"] == expected


def test_the_clock_starts_at_ready_after_a_long_pending(registry):
    row = _hard_row(registry)
    row.created_at = datetime.utcnow() - timedelta(hours=10)  # queued ten hours
    registry.update_status("j1", EndpointStatus.STARTING)
    assert row.expires_at is None  # nothing expires while queued or loading
    registry.mark_ready("j1")
    _assert_clock_from_ready(row)
    assert row.expires_at > datetime.utcnow() + timedelta(seconds=1700)


def test_a_ready_after_degraded_starts_the_clock(registry):
    row = _hard_row(registry)
    registry.mark_degraded("j1")
    assert row.expires_at is None
    registry.mark_ready("j1")
    _assert_clock_from_ready(row)
    first = row.expires_at
    registry.mark_degraded("j1")
    registry.mark_ready("j1")  # a later READY never restarts it
    assert row.expires_at == first


def test_a_co_served_row_follows_its_primarys_clock(registry):
    primary = _hard_row(registry)
    registry.register(
        project_id=PROJECT,
        model="vision",
        job_id="j1:vision",
        host="node",
        port=4100,
        ttl_sec=0,
        metadata={"co_served_by": "j1"},
    )
    registry.mark_ready("j1")
    assert primary.expires_at is not None
    assert registry.get_by_job_id("j1:vision").expires_at == primary.expires_at


def test_a_plain_row_keeps_its_ttl_at_ready(registry):
    registry.register(project_id=PROJECT, model=MODEL, job_id="p", host="n", port=1, ttl_sec=0)
    assert registry.mark_ready("p").expires_at is None


# ── the janitor never renews a hard deadline, and reaps it ──────────────


class _Backend:
    def __init__(self) -> None:
        self.cleaned: list[str] = []

    async def get_job_status(self, job_id: str) -> JobInfo:
        return JobInfo(job_id=job_id, status=JobStatus.RUNNING)

    async def cleanup(self, job_id: str, **_kwargs: Any) -> None:
        self.cleaned.append(job_id)


def test_the_janitor_skips_then_reaps_a_hard_deadline_row(registry, caplog):
    row = _hard_row(registry)
    registry.mark_ready("j1")
    row.expires_at = datetime.utcnow() + timedelta(seconds=30)  # inside the renew window
    backend = _Backend()
    janitor = Janitor(config=JanitorConfig(ttl_grace_sec=0), registry=registry, backend=backend)
    before = row.expires_at
    assert asyncio.run(janitor._auto_extend_ttl()) == 0
    assert row.expires_at == before
    row.expires_at = datetime.utcnow() - timedelta(seconds=5)
    with caplog.at_level(logging.INFO, logger="umrs.orchestrator.janitor"):
        assert asyncio.run(janitor._cleanup_ttl_expired()) == 1
    assert backend.cleaned == ["j1"]
    assert registry.get_by_job_id("j1") is None
    assert "reason=deadline" in caplog.text


def test_the_janitor_still_renews_a_plain_row(registry):
    registry.register(project_id=PROJECT, model=MODEL, job_id="p", host="n", port=1, ttl_sec=60)
    registry.mark_ready("p")
    janitor = Janitor(config=JanitorConfig(), registry=registry, backend=_Backend())
    assert asyncio.run(janitor._auto_extend_ttl()) == 1


# ── the Slurm walltime of a hard-deadline job ───────────────────────────


def _sbatch(time_limit_sec, time_limit="4-00:00:00", time_min="01:00:00"):
    backend = RemoteSlurmBackend.__new__(RemoteSlurmBackend)
    sched = SchedulerConfig(time_limit=time_limit, time_min=time_min, gpus=0, memory="")
    return backend._build_wrapper_sbatch_args(
        site=SimpleNamespace(scheduler=sched, partition_profiles={}),
        output_dir="/jobs",
        gpu_count=None,
        node_count=None,
        partition_override="single",
        slurm_account=None,
        nodelist_hint=None,
        time_limit_sec=time_limit_sec,
    )


def test_a_hard_deadline_job_asks_for_ceiling_plus_margin_and_no_time_min():
    args = _sbatch(16200)
    assert "--time=04:30:00" in args
    assert not [a for a in args if a.startswith("--time-min")]
    assert [a for a in args if a.startswith("--time=")] == ["--time=04:30:00"]


def test_the_site_time_limit_still_caps_it_and_other_jobs_are_unchanged():
    assert "--time=02:00:00" in _sbatch(16200, time_limit="02:00:00")
    plain = _sbatch(None)
    assert ("--time=4-00:00:00" in plain, "--time-min=01:00:00" in plain) == (True, True)


class _SSH:
    def __init__(self) -> None:
        self.cmds: list[str] = []

    async def run_remote(self, cmd, **_kwargs):
        self.cmds.append(cmd)
        return SimpleNamespace(ok=True, stdout="777", stderr="", returncode=0)


def test_the_wrapper_submit_carries_time_limit_sec_to_sbatch():
    ssh = _SSH()
    backend = RemoteSlurmBackend.__new__(RemoteSlurmBackend)
    backend._job_info_dir = lambda: "/jobs"

    async def _get_ssh():
        return ssh

    backend._get_ssh = _get_ssh
    site = SimpleNamespace(
        scheduler=SchedulerConfig(time_limit="4-00:00:00", gpus=0, memory="", partition="p"),
        partition_profiles={},
        extra={},
    )
    with patch("umrs.orchestrator.site_config.load_site_config", return_value=site):
        asyncio.run(
            backend._submit_wrapper_job(
                model_path="/models/m",
                wrapper_script="/deploy/serve-model.slurm",
                env={"MODEL_NAME": "m"},
                time_limit_sec=16200,
            )
        )
    assert "--time=04:30:00" in ssh.cmds[-1]


def test_the_service_passes_time_limit_sec_only_when_set():
    from umrs.orchestrator.service import ProvisionRequest, _time_limit_kwargs

    assert _time_limit_kwargs(ProvisionRequest(project_id="p", model="m")) == {}
    hard = ProvisionRequest(project_id="p", model="m", time_limit_sec=16200)
    assert _time_limit_kwargs(hard) == {"time_limit_sec": 16200}


# ── extend ──────────────────────────────────────────────────────────────


def _ready_hard_row(registry, job="j1", serve_sec=1800, ceiling=3600, **metadata):
    row = _hard_row(registry, job=job, serve_sec=serve_sec, ceiling=ceiling, **metadata)
    registry.mark_ready(job)
    return row


def _extend(client, job="j1", add_sec=600, user="alice"):
    return client.post(
        f"/umrs/endpoints/{job}/extend", json={"add_sec": add_sec}, headers=_signed(user)
    )


def test_extend_moves_the_deadline_and_stops_at_the_ceiling(service, client, registry):
    row = _ready_hard_row(registry)
    ceiling = row.ready_at + timedelta(seconds=3600)
    first = _extend(client, add_sec=600)
    assert first.status_code == 200, first.text
    assert first.json()["granted_sec"] == 600
    clamped = _extend(client, add_sec=99999)
    assert clamped.status_code == 200, clamped.text
    body = clamped.json()
    assert body["granted_sec"] == 1200
    assert row.expires_at == ceiling
    assert body["serve_ceiling_at"] == body["expires_at"]
    at_ceiling = _extend(client, add_sec=60)
    assert at_ceiling.status_code == 409, at_ceiling.text


def test_extend_refuses_a_row_without_a_window(service, client, registry):
    registry.register(project_id=PROJECT, model=MODEL, job_id="p", host="n", port=1, ttl_sec=600)
    registry.mark_ready("p")
    assert _extend(client, job="p").status_code == 409


def test_extend_refuses_a_co_served_row(service, client, registry):
    _ready_hard_row(registry, job="j1:vision", co_served_by="j1")
    assert _extend(client, job="j1:vision").status_code == 409


def test_extend_is_refused_for_a_non_manager_of_an_owner_base_row(service, client, registry):
    row = _ready_hard_row(registry, access_base="owner")
    before = row.expires_at
    assert _extend(client, user="bob").status_code == 404
    assert row.expires_at == before
    assert _extend(client, user="alice").status_code == 200


def test_extend_takes_a_positive_add_sec(service, client, registry):
    _ready_hard_row(registry)
    assert _extend(client, add_sec=0).status_code == 422


# ── status and list carry the window ────────────────────────────────────


def test_status_and_list_show_remaining_time_and_ceiling(service, client, registry, monkeypatch):
    async def same(_registry, endpoints):
        return endpoints

    async def unrefreshed(_registry, endpoint):
        return endpoint

    monkeypatch.setattr(endpoints_api, "_prune_ghost_ready", same)
    monkeypatch.setattr(endpoints_api, "_refresh_endpoint_readiness", unrefreshed)
    row = _ready_hard_row(registry)
    status = client.get("/umrs/endpoints/j1", headers=_signed("alice")).json()
    assert status["hard_deadline"] is True
    assert 1700 < status["serve_remaining_sec"] <= 1800
    assert status["serve_ceiling_at"] == row.metadata["serve_ceiling_at"]
    listed = client.get("/umrs/endpoints", headers=_signed("alice")).json()["endpoints"]
    assert [(e["job_id"], e["hard_deadline"]) for e in listed] == [("j1", True)]
    assert listed[0]["serve_remaining_sec"] == status["serve_remaining_sec"]


def test_a_plain_row_reports_no_window(registry):
    registry.register(project_id=PROJECT, model=MODEL, job_id="p", host="n", port=1)
    fields = registry.get_by_job_id("p").to_dict()
    assert (fields["hard_deadline"], fields["serve_remaining_sec"]) == (False, None)
    assert fields["serve_ceiling_at"] is None


# ── trigger-time ensure on a capped site ────────────────────────────────


def test_ensure_on_a_capped_site_starts_a_finite_endpoint(service, registry, monkeypatch):
    """ADR-109 D-4 asks for ttl_sec=0; on a capped site that is the default
    window, so the endpoint it starts stops on its own once it has served."""
    from umrs.server import step_endpoint_ensure as ensure

    monkeypatch.delenv("UMRS_AUTH_MODE", raising=False)
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: registry)
    answer = asyncio.run(ensure._provision_user_tier(MODEL, project_id=PROJECT, user_id="alice"))
    assert answer["outcome"] == "provisioned", answer
    row = registry.mark_ready(answer["job_id"])
    assert row.metadata["hard_deadline"] is True
    assert row.expires_at == row.ready_at + timedelta(seconds=3600)


# ── refix (review B1, M1, m1-m3) ────────────────────────────────────────


def test_extend_with_a_huge_add_sec_stops_at_the_ceiling(service, client, registry):
    row = _ready_hard_row(registry)
    response = _extend(client, add_sec=30 * 24 * 3600)
    assert response.status_code == 200, response.text
    assert row.expires_at == row.ready_at + timedelta(seconds=3600)
    assert response.json()["granted_sec"] == 1800


def test_extend_refuses_a_failed_row(service, client, registry):
    row = _ready_hard_row(registry)
    registry.mark_failed("j1", "gone")
    before = row.expires_at
    assert _extend(client).status_code == 409
    assert row.expires_at == before


def test_extend_never_revives_a_row_past_its_deadline(service, client, registry):
    row = _ready_hard_row(registry)
    row.expires_at = datetime.utcnow() - timedelta(seconds=5)
    before = row.expires_at
    assert _extend(client).status_code == 409
    assert row.expires_at == before


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ({"serve_max_sec": 14400}, 14400),  # no default: the ceiling, not 0
        ({"serve_max_sec": 600, "serve_min_sec": 3600}, 600),  # min above max
    ],
)
def test_a_misconfigured_site_never_gives_a_zero_or_above_ceiling_window(keys, expected):
    from umrs.orchestrator.serve_window import resolve_window

    sched = _site(**keys).scheduler
    window = resolve_window(sched, serve_sec=None, ttl_sec=3600, is_admin=False)
    assert window is not None
    assert window.serve_sec == expected


def _durable_spec_refusal(is_admin: bool) -> Any:
    from fastapi import HTTPException
    from umrs.api.endpoint_policy import enforce_job_endpoint_policy
    from umrs.jobs.models import JobType

    spec = {"model": MODEL, "ttl_sec": 0, "idle_ttl_sec": 0}
    try:
        enforce_job_endpoint_policy(
            JobType.ENDPOINT_PROVISION,
            spec,
            user_id="alice",
            project_id=PROJECT,
            is_admin=is_admin,
        )
    except HTTPException as exc:
        return exc
    return None


def test_a_durable_endpoint_job_cannot_skip_the_window_on_a_capped_site(service):
    refusal = _durable_spec_refusal(is_admin=False)
    assert refusal is not None and refusal.status_code == 422
    assert "--for" in str(refusal.detail) and "14400" in str(refusal.detail)
    assert _durable_spec_refusal(is_admin=True) is None


def test_a_durable_endpoint_job_is_unchanged_on_an_uncapped_site(service, site):
    site["site"] = _site()
    assert _durable_spec_refusal(is_admin=False) is None


def test_a_hard_deadline_row_is_not_upgraded_in_place(service, client, registry):
    _ready_hard_row(registry)
    response = client.post(
        "/umrs/endpoints/j1/upgrade",
        json={"model_path": "s3://models/new"},
        headers=_signed("root", admin=True),
    )
    assert response.status_code == 409, response.text
    assert "serving window" in response.json()["detail"]


def test_serve_and_extend_fields_refuse_values_past_thirty_days() -> None:
    """A request value past 30 days is a 422 at the model, never arithmetic."""
    import pydantic
    from umrs.api.endpoints import (
        MAX_SERVE_FIELD_SEC,
        ProvisionRequest,
        ServeExtendRequest,
    )

    with pytest.raises(pydantic.ValidationError):
        ServeExtendRequest(add_sec=MAX_SERVE_FIELD_SEC + 1)
    assert ServeExtendRequest(add_sec=MAX_SERVE_FIELD_SEC).add_sec == MAX_SERVE_FIELD_SEC
    fields = ProvisionRequest.model_fields["serve_sec"].metadata
    assert any(getattr(m, "le", None) == MAX_SERVE_FIELD_SEC for m in fields)


# ── run-started endpoints (per-step endpoint policy, 2026-12-05) ─────────


def _run_started(registry, monkeypatch, serve_sec=7200):
    from umrs.server import step_endpoint_ensure as ensure

    monkeypatch.delenv("UMRS_AUTH_MODE", raising=False)
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: registry)
    return asyncio.run(
        ensure._provision_user_tier(MODEL, project_id=PROJECT, user_id="alice", serve_sec=serve_sec)
    )


@pytest.mark.parametrize("time_limit", ["", "1-00:00:00"])
def test_run_started_walltime_capped_on_uncapped_site(
    service, registry, site, monkeypatch, time_limit
):
    """Before, a run-started endpoint on a site without serve_max_sec asked
    for the site's whole walltime (30 days when unlimited)."""
    site["site"] = _site(time_limit=time_limit)
    answer = _run_started(registry, monkeypatch)
    assert answer["outcome"] == "provisioned", answer
    ttl, time_limit_sec, metadata = _window(service)
    assert (ttl, time_limit_sec) == (0, 7200 + 3600)
    assert (metadata["serve_sec"], metadata["serve_ceiling_sec"]) == (7200, 10800)


def test_run_started_headroom_is_a_site_setting(service, registry, site, monkeypatch):
    site["site"] = _site(time_limit="1-00:00:00", run_endpoint_extend_headroom_sec=600)
    _run_started(registry, monkeypatch, serve_sec=1800)
    assert _window(service)[1] == 2400


def test_run_started_on_a_capped_site_keeps_the_lower_ceiling(service, registry, monkeypatch):
    """serve + headroom above the site ceiling: the site ceiling stays."""
    _run_started(registry, monkeypatch, serve_sec=14000)
    ttl, time_limit_sec, metadata = _window(service)
    assert metadata["serve_ceiling_sec"] == 14400
    assert time_limit_sec == 14400 + 1800


def test_run_started_extend_stops_at_walltime(service, client, registry, site, monkeypatch):
    site["site"] = _site(time_limit="")
    answer = _run_started(registry, monkeypatch, serve_sec=1800)
    row = registry.mark_ready(answer["job_id"])
    response = _extend(client, job=answer["job_id"], add_sec=30 * 24 * 3600)
    assert response.status_code == 200, response.text
    assert row.expires_at == row.ready_at + timedelta(seconds=1800 + 3600)


def test_http_request_cannot_set_run_started(service, client, site):
    site["site"] = _site(time_limit="")
    response = _provision(client, serve_sec=7200, _run_started=True)
    assert response.status_code == 202, response.text
    _ttl, time_limit_sec, _metadata = _window(service)
    assert time_limit_sec == 30 * 24 * 3600  # the ordinary --for ceiling, not capped


def test_dedupe_answer_marks_reused(service, client):
    """The 202 for a (model, variant) already in flight says it started
    nothing; a run's ensure used to tag that row as its own."""
    first = _provision(client)
    second = _provision(client)
    assert (first.status_code, second.status_code) == (202, 202)
    assert "reused" not in first.json()
    assert (second.json()["job_id"], second.json()["reused"]) == (first.json()["job_id"], True)
    assert len(service.requests) == 1


@pytest.mark.parametrize(
    ("scheduler", "wanted", "expected"),
    [
        ({}, None, (4 * 3600, "")),  # time_limit 04:00:00 is the ceiling
        ({"time_limit": ""}, 5 * 3600, (5 * 3600, "")),
        ({"time_limit": "02:00:00"}, None, (7200, "serve clamped to 7200s (site ceiling)")),
        ({"serve_max_sec": 3600, "serve_default_sec": 600}, None, (600, "")),
        (
            {"serve_max_sec": 3600, "run_endpoint_max_sec": 1800},
            3600,
            (1800, "serve clamped to 1800s (site ceiling)"),
        ),
        ({"run_endpoint_default_sec": 900, "serve_default_sec": 600}, None, (900, "")),
    ],
)
def test_run_endpoint_serve_defaults_and_ceiling(scheduler, wanted, expected):
    from umrs.orchestrator.serve_window import run_endpoint_serve

    assert run_endpoint_serve(wanted, _site(**scheduler).scheduler) == expected
