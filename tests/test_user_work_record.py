"""User work on a hosted front (ADR-137 D-13).

``UMRS_USER_WORK_REQUIRES_RECORD=enforce`` asks for an enabled user record at
this venue before user work runs on the service account. A front that allows
only ``user_account`` and lists no project runs user work under the person's
own login. Platform lanes keep the site's login in both cases.
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from site_fixtures import (
    FRONTS,
    SERVICE_DEFAULT_FRONTS,
    site_file,
    user_only_site_file,
)
from umrs.admin import venue_admin
from umrs.admin.user_store import UserStore
from umrs.hpc_accounts.store import InMemorySiteAccountStore
from umrs.jobs import fine_tune
from umrs.jobs.models import Job, JobAttempt, JobType
from umrs.orchestrator.hpc_identity import HpcAccessRefused, Lane, resolve_hpc_identity
from umrs.orchestrator.site_config import load_site_config
from umrs.shared import hpc_user_work_access as access

ENV = "UMRS_USER_WORK_REQUIRES_RECORD"
SECRET = "user-work-record-test-secret"


@pytest.fixture(autouse=True)
def tables(tmp_path, monkeypatch):
    """This venue's user records and (empty) site account tables."""
    monkeypatch.setenv("UMRS_USER_FILES_DIR", str(tmp_path))
    monkeypatch.delenv(ENV, raising=False)
    store = UserStore(tmp_path)
    store.create("alice", role="user")
    store.create("ops", role="admin")
    store.create("gone", role="admin")
    store.set_disabled("gone", True)
    store.set_oidc_subject("alice", "0012345")
    store.set_oidc_subject("ops", "0067890")
    store.set_oidc_subject("gone", "0099999")
    shared = {"accounts": {}, "links": {}}
    monkeypatch.setattr(
        access, "_store_factory", lambda venue: InMemorySiteAccountStore(venue, shared)
    )
    return shared


def _at(monkeypatch, path):
    site = load_site_config(str(path))
    monkeypatch.setattr(access, "current_site", lambda: site)
    return site


def _enforced(monkeypatch, front="rccs-front"):
    monkeypatch.setenv(ENV, "enforce")
    return _at(monkeypatch, site_file(front))


def _unreadable(monkeypatch) -> None:
    def fail(_identity):
        raise RuntimeError("database down")

    monkeypatch.setattr(venue_admin, "read_record", fail)


def _code(user, project="default", **kw) -> str | None:
    refused = access.user_work_refusal(user_id=user, project_id=project, **kw)
    return None if refused is None else refused.code


def _link(tables, site, user, project) -> None:
    store = InMemorySiteAccountStore(site.name, tables)
    store.issue_key(user, "tk-000000000001", "SHA256:x")
    store.record_verified(
        user,
        "tk-000000000001",
        {
            "site_login": "alice_hpc",
            "verified_login": "alice_hpc",
            "verified_assocs": [{"account": "grp-a"}],
            "gate_version": "2",
            "gate_sha256": "0" * 64,
            "signer_fingerprints": [],
            "uv_required": False,
        },
    )
    store.upsert_link(user, project, "grp-a")


# ── the setting ─────────────────────────────────────────────────────────────


def test_the_default_is_off_and_leaves_the_site_rules_alone(monkeypatch):
    site = _at(monkeypatch, site_file("rccs-front"))
    monkeypatch.setattr(venue_admin, "read_record", lambda _u: pytest.fail("record read"))
    assert access.user_work_record_mode() == "off"
    ident = access.resolve_user_work(user_id="alice", project_id="default")
    assert ident.login == site.extra["ssh_user"]


def test_a_misspelt_mode_never_means_off(monkeypatch):
    _at(monkeypatch, site_file("rccs-front"))
    monkeypatch.setenv(ENV, "enforced")
    with pytest.raises(access.UserWorkRecordModeError, match=ENV):
        access.user_work_refusal(user_id="alice", project_id="default")


def test_a_misspelt_mode_stops_the_server(monkeypatch):
    pytest.importorskip("fastapi")
    from umrs.server import http_sidecar

    class Exited(BaseException):
        pass

    def leave(code):
        raise Exited(code)

    monkeypatch.setenv(ENV, "enforced")
    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    monkeypatch.setattr(http_sidecar.logging, "shutdown", lambda: None)
    monkeypatch.setattr(http_sidecar.os, "_exit", leave)
    with pytest.raises(Exited, match=str(http_sidecar.REFUSE_TO_START_EXIT_CODE)):
        http_sidecar._create_app_or_refuse()


# ── enforce and report on a service_account front ───────────────────────────


@pytest.mark.parametrize("front", SERVICE_DEFAULT_FRONTS)
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("user", ["nobody", "gone", "0099999", "", None])
def test_enforce_refuses_a_caller_without_an_enabled_record(monkeypatch, front, gated, user):
    _enforced(monkeypatch, front)
    assert _code(user, gated=gated) == "hpcaccess.not_enrolled"


@pytest.mark.parametrize("user", ["alice", "ops"])
def test_enforce_admits_an_enabled_record_by_its_username(monkeypatch, user):
    site = _enforced(monkeypatch)
    ident = access.resolve_user_work(user_id=user, project_id="default")
    assert (ident.mode, ident.login) == ("service_account", site.extra["ssh_user"])


def test_enforce_refuses_when_the_record_store_is_unreadable(monkeypatch):
    _enforced(monkeypatch)
    _unreadable(monkeypatch)
    refused = access.user_work_refusal(user_id="alice", project_id="default")
    assert refused is not None and refused.code == "hpcaccess.not_enrolled"
    assert "unknown" in refused.detail


@pytest.mark.parametrize(
    ("user", "state"), [("nobody", "absent"), ("alice", "user"), ("0012345", "other_id")]
)
def test_report_only_logs_the_record_state(monkeypatch, caplog, user, state):
    _at(monkeypatch, site_file("rccs-front"))
    monkeypatch.setenv(ENV, "report")
    with caplog.at_level(logging.INFO, logger=access.logger.name):
        assert _code(user) is None
    assert f"mode=report user={user!r} site=rccs-front record={state}" in caplog.text


@pytest.mark.parametrize("front", SERVICE_DEFAULT_FRONTS)
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("subject", ["0012345", "0067890"])
def test_the_service_account_never_pays_for_a_record_found_by_subject(
    tables, monkeypatch, front, gated, subject
):
    site = _enforced(monkeypatch, front)
    _link(tables, site, "alice", "proj-a")
    refused = access.user_work_refusal(user_id=subject, project_id="proj-a", gated=gated)
    assert refused is not None and refused.code == "hpcaccess.not_enrolled"
    assert "Sign in with your UMRS account name" in refused.detail


def test_a_subject_admin_is_refused_on_an_undeclared_site_too(monkeypatch):
    site = _enforced(monkeypatch)
    site.scheduler.hpc_access = None
    assert _code("ops") is None
    assert _code("0067890") == "hpcaccess.not_enrolled"


@pytest.mark.parametrize("mode", ["off", "report"])
@pytest.mark.parametrize("subject", ["0012345", "0067890"])
def test_off_and_report_leave_a_caller_known_by_subject_alone(monkeypatch, mode, subject):
    site = _at(monkeypatch, site_file("rccs-front"))
    monkeypatch.setenv(ENV, mode)
    ident = access.resolve_user_work(user_id=subject, project_id="default")
    assert (ident.mode, ident.login) == ("service_account", site.extra["ssh_user"])


@pytest.mark.parametrize("path_of", [site_file, user_only_site_file])
@pytest.mark.parametrize("user", ["alice", "0012345", "ops", "0067890"])
def test_an_account_under_the_callers_own_id_keeps_its_login(tables, monkeypatch, path_of, user):
    monkeypatch.setenv(ENV, "enforce")
    site = _at(monkeypatch, path_of("rccs-front"))
    _link(tables, site, user, "proj-a")
    ident = access.resolve_user_work(user_id=user, project_id="proj-a", gated=True)
    assert (ident.mode, ident.login, ident.principal) == ("user_account", "alice_hpc", user)


@pytest.mark.parametrize("subject", ["0012345", "0067890"])
def test_a_listed_project_on_a_user_only_front_needs_the_username_too(monkeypatch, subject):
    monkeypatch.setenv(ENV, "enforce")
    site = _at(monkeypatch, user_only_site_file("rccs-front"))
    site.scheduler.hpc_access.service_account.allowed_projects = ["shared-demo"]
    assert _code("alice", "shared-demo") is None
    assert _code(subject, "shared-demo") == "hpcaccess.not_enrolled"


def test_enforce_leaves_a_persons_own_account_alone(tables, monkeypatch):
    site = _enforced(monkeypatch)
    _link(tables, site, "alice", "proj-a")
    _unreadable(monkeypatch)
    ident = access.resolve_user_work(user_id="alice", project_id="proj-a", gated=True)
    assert (ident.mode, ident.login) == ("user_account", "alice_hpc")


# ── the target state of every front: own account only, no listed project ────


@pytest.mark.parametrize("front", FRONTS)
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("project", ["proj-a", "default", None, "shared-demo"])
@pytest.mark.parametrize("user", ["alice", "0012345", "ops", "0067890", "shared-demo-user"])
def test_a_user_only_front_refuses_everyone_without_an_account(
    monkeypatch, front, gated, project, user
):
    _at(monkeypatch, user_only_site_file(front))
    assert _code(user, project, gated=gated) == "hpcaccess.not_enrolled"


@pytest.mark.parametrize("front", FRONTS)
@pytest.mark.parametrize("mode", ["off", "enforce"])
def test_a_user_only_front_runs_a_linked_user_under_their_own_login(
    tables, monkeypatch, front, mode
):
    site = _at(monkeypatch, user_only_site_file(front))
    monkeypatch.setenv(ENV, mode)
    _link(tables, site, "alice", "proj-a")
    ident = access.resolve_user_work(user_id="alice", project_id="proj-a", gated=True)
    assert (ident.mode, ident.login, ident.slurm_account, ident.principal) == (
        "user_account",
        "alice_hpc",
        "grp-a",
        "alice",
    )


@pytest.mark.parametrize("front", FRONTS)
@pytest.mark.parametrize("path_of", [site_file, user_only_site_file])
def test_the_platform_lane_keeps_the_service_login(monkeypatch, front, path_of):
    monkeypatch.setenv(ENV, "enforce")
    site = load_site_config(str(path_of(front)))
    ident = resolve_hpc_identity(
        site, lane=Lane.PLATFORM, user_id=None, project_id=None, is_admin=False
    )
    assert (ident.mode, ident.login) == ("service_account", site.extra["ssh_user"])


# ── admission: POST /umrs/jobs ──────────────────────────────────────────────


def _create(monkeypatch, user, project):
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from umrs.api import jobs as jobs_api

    from umrs_protocol.handshake_hmac import sign_claims

    class _Store:
        _get_conn = None
        site_name = ""

        def create_job(self, **_kwargs):
            return "job-1"

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    app = FastAPI()
    app.include_router(jobs_api.router)
    app.dependency_overrides[jobs_api.get_job_store] = _Store
    body = {
        "project_id": project,
        "user_id": user,
        "job_type": "hpc_script",
        "spec": {"script_path": "/x/run.sh"},
        "enqueue_immediately": False,
    }
    headers = {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, False),
    }
    return TestClient(app).post("/umrs/jobs", json=body, headers=headers)


def test_admission_refuses_an_unregistered_identity_in_the_default_project(monkeypatch):
    _enforced(monkeypatch)
    refused = _create(monkeypatch, "9999999", "default")
    assert refused.status_code == 403, refused.text
    assert refused.headers["x-platform-error-code"] == "hpcaccess.not_enrolled"
    by_subject = _create(monkeypatch, "0012345", "default")
    assert by_subject.status_code == 403, by_subject.text
    assert "UMRS account name" in by_subject.text
    admitted = _create(monkeypatch, "alice", "default")
    assert admitted.status_code == 201, admitted.text


# ── fine_tune is user work ──────────────────────────────────────────────────


def _submit_fine_tune(monkeypatch, user):
    """Submit one training job; returns the wrapper submissions it made."""
    submitted: list[str] = []

    async def submit(_self, ctx):
        submitted.append(ctx.user_id)

    monkeypatch.setattr(fine_tune, "_site_extra", lambda: {"finetune_site": "ai4s"})
    monkeypatch.setattr(fine_tune.FineTuneBackend, "_submit_via_wrapper", submit)
    job = Job(
        job_id="job-1",
        project_id="default",
        user_id=user,
        job_type=JobType.FINE_TUNE,
        spec={"target_model": "m", "dataset_ref": "s3://b/k.jsonl", "adapter_name": "a"},
        idempotency_key="k1",
    )
    attempt = JobAttempt(attempt_id="att-1", job_id="job-1", attempt_no=1, backend="fine_tune")

    async def run():
        backend = fine_tune.FineTuneBackend(fine_tune.FineTuneTaskRegistry())
        await backend.submit_job(job, attempt)
        await asyncio.gather(*backend._handles.values())

    return submitted, attempt, run


def test_fine_tune_counts_as_user_work():
    assert access.is_user_work_job(JobType.FINE_TUNE, {})
    assert not access.is_user_work_job(JobType.MODEL_EVAL, {})


def test_fine_tune_is_refused_before_it_reaches_the_cluster(monkeypatch):
    _at(monkeypatch, user_only_site_file("ai4s-front"))
    submitted, attempt, run = _submit_fine_tune(monkeypatch, "alice")
    with pytest.raises(HpcAccessRefused) as info:
        asyncio.run(run())
    assert info.value.code == "hpcaccess.not_enrolled"
    assert submitted == [] and "hpc_identity" not in attempt.metrics


def test_an_admitted_fine_tune_records_its_identity(monkeypatch):
    site = _enforced(monkeypatch)
    submitted, attempt, run = _submit_fine_tune(monkeypatch, "alice")
    asyncio.run(run())
    assert submitted == ["alice"]
    assert attempt.metrics["hpc_identity"]["site_login"] == site.extra["ssh_user"]
