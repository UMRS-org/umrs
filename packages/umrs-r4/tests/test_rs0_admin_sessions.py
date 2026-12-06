"""RS-0 C-1: admin session list / show / stop over the frontend venue service.

Same fakes as the owner-route tests (in-memory broker + registry, FakePodman
provisioner, snapshot pool, fake job store); the admin credential is an
HS256 JWT signed with a test secret, or a gateway-signed admin identity.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt as jose_jwt
from test_companion_venue_routes import (
    READY_ENV,
    FakeJobStore,
    FakePodman,
    FakeSealed,
    _meta,
    _Pool,
    _run_lane,
)
from tests.fake_pg_pool import FakePool
from tests.rs0_auth_helpers import SECRET, _bearer
from umrs.api import audit_events
from umrs.jobs.secret_broker import SecretBroker
from umrs.shared.handshake import ENV_VAR as HMAC_ENV
from umrs_protocol.handshake_hmac import sign_claims

from umrs_r4.api.admin_sessions import router as admin_router
from umrs_r4.api.companion_venue import router as venue_router
from umrs_r4.venues.frontend_config import FrontendVenueConfig
from umrs_r4.venues.frontend_podman import FrontendPodmanProvisioner
from umrs_r4.venues.frontend_service import FrontendVenueService
from umrs_r4.venues.venue_sessions import VenueSessionStore

ADMIN_URL = "/umrs/admin/sessions"


class _AuditSink:
    def __init__(self):
        self.rows: list[dict] = []

    def write(self, record):
        self.rows.append(record)

    def events(self, prefix: str = "venue.") -> list[str]:
        return [r["event"] for r in self.rows if r["event"].startswith(prefix)]


@pytest.fixture
def audit(monkeypatch):
    sink = _AuditSink()
    monkeypatch.setattr(audit_events, "_audit_store", sink)
    return sink


@pytest.fixture
def admin_h(monkeypatch, audit, tmp_path):
    monkeypatch.setenv("JWT_SECRET", SECRET)
    pool = _Pool()
    broker = SecretBroker()
    podman = FakePodman()
    provisioner = FrontendPodmanProvisioner(
        broker, podman=podman, session_root=tmp_path / "admin-venue"
    )
    jobs = FakeJobStore()
    sealed = FakeSealed(
        {
            ("alice", "openai-main"): _meta("openai-main"),
            ("bob", "openai-main"): _meta("openai-main"),
        }
    )
    service = FrontendVenueService(
        config=FrontendVenueConfig.from_env(READY_ENV),
        broker=broker,
        store=VenueSessionStore(),
        provisioner=provisioner,
        pool=pool,
        sealed_store=sealed,
        job_store=jobs,
        site_name="rccs",
    )
    app = FastAPI()
    app.include_router(venue_router)
    app.include_router(admin_router)
    app.state.umrs_db_pool = pool
    app.state.companion_venue_service = service
    h = SimpleNamespace(
        client=TestClient(app), pool=pool, broker=broker, service=service, jobs=jobs, audit=audit
    )
    for owner, sid in (("alice", "sess-a"), ("bob", "sess-b")):
        pool.seed(owner, sid)
        r = h.client.post(
            f"/umrs/companion/sessions/{sid}/venue/start",
            json={"source_refs": ["openai-main"], "web_policy": "public"},
            headers={"x-user-id": owner},
        )
        assert r.status_code == 200, r.text
    _run_lane(h)
    for job in jobs.jobs.values():
        job.project_id = "proj-" + job.spec["owner"]
    service.store.update_runtime("sess-a", {"phase": "running", "partial": "secret draft"})
    return h


class TestAdminList:
    def test_admin_lists_every_users_sessions(self, admin_h):
        r = admin_h.client.get(ADMIN_URL, headers=_bearer())
        assert r.status_code == 200, r.text
        body = r.json()
        owners = sorted((s["session_id"], s["user_id"], s["state"]) for s in body["sessions"])
        assert owners == [("sess-a", "alice", "running"), ("sess-b", "bob", "running")]
        assert body["total"] == 2 and body["hosts"] == ["local"]
        assert all(s["host"] == "local" for s in body["sessions"])

    def test_filters_user_and_state(self, admin_h):
        admin_h.service.stop(owner="bob", session_id="sess-b")
        by_user = admin_h.client.get(ADMIN_URL, params={"user": "bob"}, headers=_bearer())
        assert [s["session_id"] for s in by_user.json()["sessions"]] == ["sess-b"]
        running = admin_h.client.get(ADMIN_URL, params={"state": "running"}, headers=_bearer())
        assert [s["session_id"] for s in running.json()["sessions"]] == ["sess-a"]

    def test_unknown_host_lists_nothing_and_bad_state_is_400(self, admin_h):
        other = admin_h.client.get(ADMIN_URL, params={"host": "cpu-01"}, headers=_bearer())
        assert other.status_code == 200 and other.json()["sessions"] == []
        bad = admin_h.client.get(ADMIN_URL, params={"state": "zombie"}, headers=_bearer())
        assert bad.status_code == 400
        assert bad.headers["x-platform-error-code"] == "companionvenue.bad_request"

    def test_list_hides_the_users_live_text(self, admin_h):
        rows = admin_h.client.get(ADMIN_URL, headers=_bearer()).json()["sessions"]
        alice = next(s for s in rows if s["user_id"] == "alice")
        assert alice["runtime"]["phase"] == "running"
        assert "partial" not in alice["runtime"]

    def test_list_is_audited(self, admin_h):
        admin_h.client.get(ADMIN_URL, params={"user": "bob"}, headers=_bearer("root"))
        row = [r for r in admin_h.audit.rows if r["event"] == "venue.admin.list"][-1]
        assert row["actor"] == "root" and row["scope"] == "system"
        assert row["details"]["filters"]["user"] == "bob" and row["details"]["count"] == 1


class TestAdminAuth:
    def test_no_credential_is_401(self, admin_h):
        r = admin_h.client.get(ADMIN_URL)
        assert r.status_code == 401
        assert r.headers["x-platform-error-code"] == "companionvenue.unauthorized"

    def test_non_admin_jwt_is_403_and_audited(self, admin_h):
        r = admin_h.client.get(ADMIN_URL, headers=_bearer("mallory", ["user"]))
        assert r.status_code == 403
        assert r.headers["x-platform-error-code"] == "companionvenue.forbidden"
        denied = [r for r in admin_h.audit.rows if r["event"] == "venue.admin.denied"]
        assert denied and denied[-1]["actor"] == "mallory" and denied[-1]["outcome"] == "denied"

    def test_non_admin_cannot_stop_another_users_session(self, admin_h):
        r = admin_h.client.post(f"{ADMIN_URL}/sess-a/stop", headers=_bearer("mallory", ["user"]))
        assert r.status_code == 403
        assert admin_h.service.store.get("sess-a").state == "running"

    def test_forged_jwt_is_401(self, admin_h):
        forged = jose_jwt.encode(
            {"sub": "x", "roles": ["admin"], "project_id": "p", "exp": int(time.time()) + 60},
            "some-other-secret",
            algorithm="HS256",
        )
        r = admin_h.client.get(ADMIN_URL, headers={"Authorization": f"Bearer {forged}"})
        assert r.status_code == 401

    def test_owner_identity_header_alone_is_not_admin(self, admin_h):
        r = admin_h.client.get(ADMIN_URL, headers={"x-user-id": "alice"})
        assert r.status_code == 401

    def test_gateway_signed_admin_passes_and_unsigned_flag_fails(self, admin_h, monkeypatch):
        monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
        monkeypatch.setenv(HMAC_ENV, "hmac-test-secret")
        signed = {
            "x-user-id": "ops-admin",
            "x-verified-project-id": "ops",
            "x-verified-is-admin": "true",
            "x-verified-hmac": sign_claims("hmac-test-secret", "ops-admin", "ops", True),
        }
        assert admin_h.client.get(ADMIN_URL, headers=signed).status_code == 200
        forged = {
            **signed,
            "x-verified-hmac": sign_claims("hmac-test-secret", "ops-admin", "ops", False),
        }
        assert admin_h.client.get(ADMIN_URL, headers=forged).status_code == 401
        user = {
            "x-user-id": "alice",
            "x-verified-project-id": "ops",
            "x-verified-is-admin": "false",
            "x-verified-hmac": sign_claims("hmac-test-secret", "alice", "ops", False),
        }
        assert admin_h.client.get(ADMIN_URL, headers=user).status_code == 403


class TestDisabledAdmin:
    """ADR-097 Amendment D-8 (2026-10-23): an admin JWT outlived its owner's
    disable for its whole lifetime; a disabled account's credential is now
    a typed 403 on the admin routes, whatever its roles say."""

    @pytest.fixture
    def users(self, tmp_path, monkeypatch):
        from umrs.admin.user_store import UserStore

        monkeypatch.setenv("UMRS_USER_FILES_DIR", str(tmp_path))
        store = UserStore(tmp_path)
        store.create("root", role="admin")
        store.create("ops-admin", role="admin")
        return store

    def test_a_disabled_admins_jwt_is_403_and_audited(self, admin_h, users):
        assert admin_h.client.get(ADMIN_URL, headers=_bearer("root")).status_code == 200
        users.set_disabled("root", True)
        r = admin_h.client.get(ADMIN_URL, headers=_bearer("root"))
        assert r.status_code == 403
        assert r.headers["x-platform-error-code"] == "companionvenue.forbidden"
        assert "disabled" in r.json()["detail"]
        denied = [row for row in admin_h.audit.rows if row["event"] == "venue.admin.denied"]
        assert denied[-1]["actor"] == "root"
        assert denied[-1]["details"]["reason"] == "account_disabled"

    def test_a_disabled_admin_cannot_stop_a_session(self, admin_h, users):
        users.set_disabled("root", True)
        r = admin_h.client.post(f"{ADMIN_URL}/sess-a/stop", headers=_bearer("root"))
        assert r.status_code == 403
        assert admin_h.service.store.get("sess-a").state == "running"

    def test_re_enabling_restores_the_admin(self, admin_h, users):
        users.set_disabled("root", True)
        users.set_disabled("root", False)
        assert admin_h.client.get(ADMIN_URL, headers=_bearer("root")).status_code == 200

    def test_a_disabled_gateway_signed_admin_is_403(self, admin_h, users, monkeypatch):
        monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
        monkeypatch.setenv(HMAC_ENV, "hmac-test-secret")
        signed = {
            "x-user-id": "ops-admin",
            "x-verified-project-id": "ops",
            "x-verified-is-admin": "true",
            "x-verified-hmac": sign_claims("hmac-test-secret", "ops-admin", "ops", True),
        }
        users.set_disabled("ops-admin", True)
        assert admin_h.client.get(ADMIN_URL, headers=signed).status_code == 403

    @pytest.mark.usefixtures("users")
    def test_an_unreadable_record_keeps_the_admin(self, admin_h, monkeypatch):
        from umrs.admin import account_cascade

        def _boom(user: str) -> None:
            raise RuntimeError("users table unreachable")

        monkeypatch.setattr(account_cascade, "load_record", _boom)
        assert admin_h.client.get(ADMIN_URL, headers=_bearer("root")).status_code == 200


class TestDisabledAdminReviewFixes:
    """ADR-097 Amendment D-8 review fixes (2026-10-23): an admin whose JWT
    ``sub`` is an IdP subject, and a JSON-lane disable while the ``users``
    row cannot be read, are refused too."""

    @pytest.fixture
    def users(self, tmp_path, monkeypatch):
        from umrs.admin.user_store import UserStore

        monkeypatch.setenv("UMRS_USER_FILES_DIR", str(tmp_path))
        store = UserStore(tmp_path)
        store.create("root", role="admin")
        store.create("ops-lead", role="admin", oidc_subject="241723")
        return store

    def test_a_disabled_idp_subject_admin_is_403(self, admin_h, users):
        assert admin_h.client.get(ADMIN_URL, headers=_bearer("241723")).status_code == 200
        users.set_disabled("ops-lead", True)
        r = admin_h.client.get(ADMIN_URL, headers=_bearer("241723"))
        assert r.status_code == 403
        assert "disabled" in r.json()["detail"]

    def test_a_json_disable_holds_while_postgres_is_down(self, admin_h, users, monkeypatch):
        from unittest.mock import MagicMock

        from umrs.admin import user_store

        users.set_disabled("root", True)
        pool = MagicMock()
        pool.getconn.side_effect = RuntimeError("users table unreachable")
        monkeypatch.setattr(user_store, "_PG_POOL", pool)
        assert admin_h.client.get(ADMIN_URL, headers=_bearer("root")).status_code == 403

    @pytest.mark.usefixtures("users")
    def test_postgres_down_without_a_json_disable_keeps_the_admin(self, admin_h, monkeypatch):
        from unittest.mock import MagicMock

        from umrs.admin import user_store

        pool = MagicMock()
        pool.getconn.side_effect = RuntimeError("users table unreachable")
        monkeypatch.setattr(user_store, "_PG_POOL", pool)
        assert admin_h.client.get(ADMIN_URL, headers=_bearer("root")).status_code == 200


class TestAdminShowAndStop:
    def test_show_any_owner_with_project_and_lease(self, admin_h):
        r = admin_h.client.get(f"{ADMIN_URL}/sess-b", headers=_bearer())
        assert r.status_code == 200, r.text
        body = r.json()
        assert (body["user_id"], body["project"], body["state"]) == ("bob", "proj-bob", "running")
        assert body["lease"]["is_valid"] is True and body["job"]["job_id"]
        row = [r for r in admin_h.audit.rows if r["event"] == "venue.admin.show"][-1]
        assert row["details"]["owner"] == "bob" and row["project_id"] == "proj-bob"

    def test_show_unknown_is_404(self, admin_h):
        r = admin_h.client.get(f"{ADMIN_URL}/nope", headers=_bearer())
        assert r.status_code == 404
        assert r.headers["x-platform-error-code"] == "companionvenue.not_found"

    @staticmethod
    def _admin_stop(admin_h) -> dict:
        r = admin_h.client.post(
            f"{ADMIN_URL}/sess-a/stop", json={"note": "policy breach"}, headers=_bearer("root")
        )
        assert r.status_code == 200, r.text
        return r.json()

    def test_admin_stops_another_users_session(self, admin_h):
        body = self._admin_stop(admin_h)
        assert (body["state"], body["user_id"], body["project"]) == (
            "stopped",
            "alice",
            "proj-alice",
        )
        assert "admin root: policy breach" in body["reason"]
        # bob's session is untouched
        assert admin_h.service.store.get("sess-b").state == "running"

    def test_admin_stop_revokes_the_lease_and_settles_the_job(self, admin_h):
        self._admin_stop(admin_h)
        leases = admin_h.broker.list_leases(scope="inference")
        assert [lease.is_valid for lease in leases if lease.session_id == "sess-a"] == [False]
        reasons = [reason for _job, reason in admin_h.jobs.cancelled]
        assert reasons == ["stopped by admin root: policy breach"]

    def test_admin_stop_writes_one_stop_row_with_cause_admin(self, admin_h):
        self._admin_stop(admin_h)
        (stop,) = [r for r in admin_h.audit.rows if r["event"] == "venue.session.stop"]
        got = (stop["actor"], stop["details"]["cause"], stop["details"]["owner"])
        assert got == ("root", "admin", "alice")

    def test_admin_stop_is_idempotent_and_unknown_is_404(self, admin_h):
        admin_h.client.post(f"{ADMIN_URL}/sess-a/stop", headers=_bearer())
        again = admin_h.client.post(f"{ADMIN_URL}/sess-a/stop", headers=_bearer())
        assert (again.status_code, again.json()["state"]) == (200, "stopped")
        assert admin_h.audit.events("venue.session.stop") == ["venue.session.stop"]
        assert admin_h.client.post(f"{ADMIN_URL}/ghost/stop", headers=_bearer()).status_code == 404


def _drain_terminal_job_fixture(admin_h):
    from umrs.jobs.models import JobStatus

    terminal = admin_h.jobs.jobs["job-1"]
    terminal.status = SimpleNamespace(value=JobStatus.COMPLETED.value)
    terminal.next_run_at = "preserve-next-run"
    terminal.commit_attempt_id = "preserve-commit"
    stopped = admin_h.jobs.jobs["job-2"]
    stopped.status = SimpleNamespace(value=JobStatus.CANCELLED.value)
    admin_h.jobs.attempts["job-2"] = []
    return admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))


def _assert_drained_resources(admin_h, body: dict) -> None:
    assert body["safe_to_disable"] is True
    assert set(body["drained_session_ids"]) == {"sess-a", "sess-b"}
    assert not any(body["remaining"].values())
    assert all(lease.is_valid is False for lease in admin_h.broker.list_leases())
    calls = set(admin_h.service.provisioner._podman.calls)
    for session_id in ("sess-a", "sess-b"):
        assert {
            ("rm", "-f", f"worker-{session_id}"),
            ("pod", "rm", "-f", f"egress-{session_id}"),
            ("network", "rm", f"sess-{session_id}"),
            ("secret", "rm", f"sess-{session_id}-token"),
        } <= calls


def _seed_live_session_on_other_site(admin_h):
    session_id = "sess-other"
    job_id = "job-other"
    job = SimpleNamespace(
        job_id=job_id,
        project_id="proj-other",
        status=SimpleNamespace(value="running"),
        venue="site-b",
        spec={"session_id": session_id, "owner": "carol", "venue": "site-b"},
    )
    admin_h.jobs.jobs[job_id] = job
    attempt = SimpleNamespace(
        status=SimpleNamespace(value="running"), exit_reason=None, status_detail=None
    )
    admin_h.jobs.attempts[job_id] = [attempt]
    lease, _secret = admin_h.broker.issue_lease(
        job_id,
        "worker",
        "inference",
        session_id=session_id,
        owner_id="carol",
    )
    admin_h.service.store.upsert_provisioning(
        session_id=session_id,
        user_id="carol",
        subnet="172.30.98.0/24",
        source_names=(),
        source_ids=(),
        default_source_id="",
        default_source_name="",
        web_policy="public",
        job_id=job_id,
    )
    admin_h.service.store.mark_running(session_id, lease_id=lease.lease_id, egress_ip="172.20.98.2")
    return job, attempt, lease


def test_admin_drain_never_touches_another_sites_live_session(admin_h):
    job, attempt, lease = _seed_live_session_on_other_site(admin_h)
    podman = admin_h.service.provisioner._podman
    calls_before = list(podman.calls)

    result = admin_h.service.admin_drain(admin="root")

    other_state = (
        admin_h.service.store.get("sess-other").state,
        job.status.value,
        attempt.status.value,
        admin_h.broker.get_lease(lease.lease_id).is_valid,
    )
    assert other_state == ("running", "running", "running", True)
    assert "job-other" not in {job_id for job_id, _reason in admin_h.jobs.cancelled}
    for call in podman.calls[len(calls_before) :]:
        assert "sess-other" not in " ".join(call)
    assert result == {
        "action": "extension_drain",
        "safe_to_disable": True,
        "drained_session_ids": ["sess-a", "sess-b"],
        "drained_job_ids": ["job-1", "job-2"],
        "remaining": {"session_ids": [], "job_ids": [], "lease_session_ids": []},
    }


def test_admin_stop_refuses_another_sites_session_without_side_effects(admin_h):
    job, _attempt, lease = _seed_live_session_on_other_site(admin_h)
    podman = admin_h.service.provisioner._podman
    calls_before = list(podman.calls)

    response = admin_h.client.post(f"{ADMIN_URL}/sess-other/stop", headers=_bearer("root"))

    assert response.status_code == 404
    assert admin_h.service.store.get("sess-other").state == "running"
    assert job.status.value == "running"
    assert admin_h.broker.get_lease(lease.lease_id).is_valid is True
    assert admin_h.jobs.cancelled == []
    assert podman.calls == calls_before


class TestExtensionDrainLifecycle:
    def test_terminal_active_attempt_preserves_job_outcome_and_repeat_converges(self, admin_h):
        from umrs.jobs.models import AttemptStatus, JobStatus

        response = _drain_terminal_job_fixture(admin_h)
        terminal = admin_h.jobs.jobs["job-1"]
        attempt = admin_h.jobs.attempts["job-1"][0]
        assert (response.status_code, response.json()["drained_job_ids"]) == (200, ["job-1"]), (
            response.text
        )
        assert (terminal.status.value, terminal.next_run_at, terminal.commit_attempt_id) == (
            JobStatus.COMPLETED.value,
            "preserve-next-run",
            "preserve-commit",
        )
        assert (attempt.status.value, attempt.ignore_reason, admin_h.jobs.cancelled) == (
            AttemptStatus.LOST.value,
            "extension_drain",
            [],
        )
        _assert_drained_resources(admin_h, response.json())

        repeated = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
        assert (
            repeated.status_code,
            repeated.json()["safe_to_disable"],
            repeated.json()["drained_job_ids"],
            repeated.json()["drained_session_ids"],
            attempt.status.value,
        ) == (200, True, [], [], AttemptStatus.LOST.value), repeated.text

    def test_unlinked_and_dangling_session_resources_are_drained(self, admin_h):
        for session_id, job_id in (("sess-unlinked", ""), ("sess-dangling", "job-missing")):
            admin_h.service.store.upsert_provisioning(
                session_id=session_id,
                user_id="alice",
                subnet="172.30.99.0/24",
                source_names=(),
                source_ids=(),
                default_source_id="",
                default_source_name="",
                web_policy="public",
                job_id=job_id,
            )
        response = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
        assert response.status_code == 200, response.text
        assert {"sess-unlinked", "sess-dangling"} <= set(response.json()["drained_session_ids"])
        for session_id in ("sess-unlinked", "sess-dangling"):
            assert admin_h.service.store.get(session_id).state == "stopped"
            assert (
                "rm",
                "-f",
                f"worker-{session_id}",
            ) in admin_h.service.provisioner._podman.calls

    def test_host_lost_session_never_drives_podman(self, admin_h):
        row = admin_h.service.store.get("sess-a")
        admin_h.service.store._transition(
            row.session_id, state="host_lost", reason="host_lost: down", stopped=True
        )
        job = admin_h.jobs.jobs[row.job_id]
        job.status = SimpleNamespace(value="failed")
        for lease in admin_h.broker.list_leases():
            if lease.session_id == "sess-a":
                admin_h.broker.revoke_lease(lease.lease_id, actor="hosts-janitor")
        admin_h.service.provisioner._podman.calls.clear()
        response = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
        assert response.status_code == 200, response.text
        flattened = [" ".join(call) for call in admin_h.service.provisioner._podman.calls]
        assert not any("sess-a" in call for call in flattened)
        assert admin_h.service.store.get("sess-a").state == "host_lost"


@pytest.mark.parametrize("degradation", ["missing", "unreadable"])
def test_degraded_initial_job_store_blocks_drain_and_retry_finishes(
    admin_h, monkeypatch, degradation
):
    jobs = admin_h.jobs
    original_read = jobs.live_extension_jobs
    if degradation == "missing":
        admin_h.service.job_store = None
    else:

        def unreadable(_job_type):
            raise RuntimeError("session_token=do-not-expose")

        monkeypatch.setattr(jobs, "live_extension_jobs", unreadable)
    calls_before = list(admin_h.service.provisioner._podman.calls)

    response = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))

    assert (response.status_code, response.headers["x-platform-error-code"]) == (
        503,
        "companionvenue.unavailable",
    )
    assert "could not verify durable jobs" in response.text
    assert all(text not in response.text for text in ("safe_to_disable", "do-not-expose"))
    assert admin_h.service.provisioner._podman.calls == calls_before
    assert (
        admin_h.service.store.get("sess-a").state,
        admin_h.service.store.get("sess-b").state,
        jobs.cancelled,
    ) == ("running", "running", [])

    admin_h.service.job_store = jobs
    monkeypatch.setattr(jobs, "live_extension_jobs", original_read)
    retry = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
    assert retry.status_code == 200, retry.text
    _assert_drained_resources(admin_h, retry.json())


def test_empty_sessions_still_require_job_storage_for_drain_certification(admin_h):
    assert admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root")).status_code == 200
    assert admin_h.service.store.list_for_drain() == []
    admin_h.service.job_store = None

    response = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))

    assert response.status_code == 503
    assert response.headers["x-platform-error-code"] == "companionvenue.unavailable"
    assert "safe_to_disable" not in response.text

    admin_h.service.job_store = admin_h.jobs
    retry = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
    assert retry.status_code == 200 and retry.json()["safe_to_disable"] is True


def _fail_session_dir_removal_once(monkeypatch, admin_h, session_id: str):
    from pathlib import Path

    from umrs.hosts import inline

    target = admin_h.service.provisioner._root / session_id
    original = inline.shutil.rmtree
    failed = []

    def fail_once(path, *args, **kwargs):
        if Path(path) == target and not failed:
            failed.append(target)
            raise PermissionError("session_token=do-not-expose")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(inline.shutil, "rmtree", fail_once)
    return target


def test_unexpected_drain_failure_is_typed_and_secret_free(admin_h, monkeypatch):
    def fail_read():
        raise RuntimeError("session_token=do-not-expose")

    monkeypatch.setattr(admin_h.service.store, "list_for_drain", fail_read)
    response = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
    assert (response.status_code, response.headers["x-platform-error-code"]) == (
        503,
        "companionvenue.unavailable",
    )
    assert "do-not-expose" not in response.text and "session_token" not in response.text
    assert admin_h.service.store.get("sess-a").state == "running"


@pytest.mark.parametrize("fail_at", ["worker-sess-a", "egress-sess-a", "network", "secret"])
def test_stop_cleanup_failure_is_typed_503_without_metadata_and_retry_finishes(admin_h, fail_at):
    podman = admin_h.service.provisioner._podman
    podman.fail_at = fail_at
    podman.failure_stderr = "session_token=do-not-expose"
    response = admin_h.client.post(f"{ADMIN_URL}/sess-a/stop", headers=_bearer("root"))
    assert (response.status_code, response.headers["x-platform-error-code"]) == (
        503,
        "companionvenue.unavailable",
    )
    assert all(text not in response.text for text in ("do-not-expose", "session_token"))
    assert (
        admin_h.service.store.get("sess-a").state,
        admin_h.jobs.cancelled,
        admin_h.audit.events("venue.session.stop"),
        all(lease.is_valid for lease in admin_h.broker.list_leases()),
    ) == ("running", [], [], True)

    podman.fail_at = None
    retry = admin_h.client.post(f"{ADMIN_URL}/sess-a/stop", headers=_bearer("root"))
    assert (retry.status_code, retry.json()["state"]) == (200, "stopped"), retry.text
    assert [job_id for job_id, _reason in admin_h.jobs.cancelled] == ["job-1"]


@pytest.mark.parametrize("fail_at", ["worker-sess-a", "egress-sess-a", "network", "secret"])
def test_drain_cleanup_failure_never_claims_safe_and_clean_retry_finishes(admin_h, fail_at):
    podman = admin_h.service.provisioner._podman
    podman.fail_at = fail_at
    podman.failure_stderr = "session_token=do-not-expose"
    response = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
    assert (response.status_code, response.headers["x-platform-error-code"]) == (
        503,
        "companionvenue.unavailable",
    )
    assert all(text not in response.text for text in ("safe_to_disable", "do-not-expose"))
    assert (
        admin_h.service.store.get("sess-a").state,
        admin_h.service.store.get("sess-b").state,
        admin_h.jobs.cancelled,
        all(lease.is_valid for lease in admin_h.broker.list_leases()),
    ) == ("running", "running", [], True)

    podman.fail_at = None
    retry = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
    assert retry.status_code == 200, retry.text
    _assert_drained_resources(admin_h, retry.json())


def test_stop_filesystem_cleanup_failure_is_live_and_clean_retry_finishes(admin_h, monkeypatch):
    target = _fail_session_dir_removal_once(monkeypatch, admin_h, "sess-a")
    response = admin_h.client.post(f"{ADMIN_URL}/sess-a/stop", headers=_bearer("root"))
    assert response.status_code == 503
    assert (
        admin_h.service.store.get("sess-a").state,
        admin_h.jobs.cancelled,
        all(lease.is_valid for lease in admin_h.broker.list_leases()),
    ) == ("running", [], True)

    retry = admin_h.client.post(f"{ADMIN_URL}/sess-a/stop", headers=_bearer("root"))
    assert (retry.status_code, retry.json()["state"]) == (200, "stopped"), retry.text
    assert not target.exists()
    assert [job_id for job_id, _reason in admin_h.jobs.cancelled] == ["job-1"]


def test_drain_filesystem_cleanup_failure_is_live_and_clean_retry_finishes(admin_h, monkeypatch):
    target = _fail_session_dir_removal_once(monkeypatch, admin_h, "sess-a")
    response = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
    assert response.status_code == 503
    assert all(text not in response.text for text in ("safe_to_disable", "do-not-expose"))
    assert (
        admin_h.service.store.get("sess-a").state,
        admin_h.service.store.get("sess-b").state,
        admin_h.jobs.cancelled,
        all(lease.is_valid for lease in admin_h.broker.list_leases()),
    ) == ("running", "running", [], True)

    retry = admin_h.client.post(f"{ADMIN_URL}/drain", headers=_bearer("root"))
    assert retry.status_code == 200, retry.text
    _assert_drained_resources(admin_h, retry.json())
    assert not target.exists()


class TestAdminListStore:
    def test_memory_rows_newest_first_with_filters(self):
        store = VenueSessionStore()
        for sid, owner in (("s1", "alice"), ("s2", "bob")):
            store.upsert_provisioning(
                session_id=sid,
                user_id=owner,
                subnet="172.30.0.0/24",
                source_names=(),
                source_ids=(),
                default_source_id="",
                default_source_name="",
                web_policy="public",
            )
        assert [r.session_id for r, _ in store.list_for_admin()] == ["s2", "s1"]
        assert [r.session_id for r, _ in store.list_for_admin(user_id="alice")] == ["s1"]
        assert store.list_for_admin(project="p") == []

    def test_pg_query_joins_the_session_job_for_the_project(self):
        from test_venue_sessions_store import _pg_row

        pool = FakePool(script=[[(*_pg_row(), "proj-1")]])
        rows = VenueSessionStore(pool).list_for_admin(user_id="alice", project="proj-1", limit=5)
        assert [(r.session_id, p) for r, p in rows] == [("s1", "proj-1")]
        sql, params = pool.record[-1]
        assert "LEFT JOIN jobs j ON j.job_id = s.job_id" in sql
        assert "ORDER BY s.started_at DESC" in sql
        assert params == ("alice", "alice", "", "", "proj-1", "proj-1", 5)


def _venue_rows(audit, *events: str) -> list[dict]:
    return [r for r in audit.rows if r["event"] in events]


class TestAdminPauseResume:
    """RS-0 P-4 residual (2026-11-24): an admin pauses or resumes any user's
    session; the audit row names the admin, not the owner."""

    @staticmethod
    def _post(admin_h, verb: str, sid: str = "sess-a", headers=None, **kw):
        return admin_h.client.post(
            f"{ADMIN_URL}/{sid}/{verb}", headers=headers or _bearer("root"), **kw
        )

    def test_admin_pauses_another_users_session(self, admin_h):
        r = self._post(admin_h, "pause", json={"note": "maintenance"})
        assert r.status_code == 200, r.text
        body = r.json()
        got = (body["state"], body["user_id"], body["project"], body["host"])
        assert got == ("paused", "alice", "proj-alice", "local")
        assert "admin root: maintenance" in body["reason"]
        assert "partial" not in body["runtime"]
        assert admin_h.service.store.get("sess-b").state == "running"

    def test_admin_resumes_a_paused_session(self, admin_h):
        self._post(admin_h, "pause")
        r = self._post(admin_h, "resume")
        assert r.status_code == 200, r.text
        assert (r.json()["state"], r.json()["user_id"]) == ("running", "alice")

    def test_audit_actor_is_the_admin_with_cause_admin(self, admin_h):
        self._post(admin_h, "pause")
        self._post(admin_h, "resume")
        rows = _venue_rows(admin_h.audit, "venue.session.pause", "venue.session.resume")
        got = [(r["event"], r["actor"], r["details"]["owner"], r["details"]["cause"]) for r in rows]
        assert got == [
            ("venue.session.pause", "root", "alice", "admin"),
            ("venue.session.resume", "root", "alice", "admin"),
        ]

    def test_owner_pause_and_resume_still_audit_the_owner(self, admin_h):
        admin_h.service.pause(owner="bob", session_id="sess-b")
        admin_h.service.resume(owner="bob", session_id="sess-b")
        rows = _venue_rows(admin_h.audit, "venue.session.pause", "venue.session.resume")
        assert [(r["actor"], r["details"]["cause"]) for r in rows] == [
            ("bob", "owner"),
            ("bob", "owner"),
        ]

    def test_unknown_is_404_and_bad_transition_is_409(self, admin_h):
        assert self._post(admin_h, "pause", sid="ghost").status_code == 404
        assert self._post(admin_h, "resume", sid="ghost").status_code == 404
        r = self._post(admin_h, "resume")  # running, not paused
        assert r.status_code == 409
        assert r.headers["x-platform-error-code"] == "companionvenue.conflict"

    @pytest.mark.parametrize("verb", ["pause", "resume"])
    def test_no_credential_is_401(self, admin_h, verb):
        r = admin_h.client.post(f"{ADMIN_URL}/sess-a/{verb}")
        assert r.status_code == 401
        assert r.headers["x-platform-error-code"] == "companionvenue.unauthorized"

    @pytest.mark.parametrize("verb", ["pause", "resume"])
    def test_non_admin_is_403_audited_and_changes_nothing(self, admin_h, verb):
        if verb == "resume":
            admin_h.service.pause(owner="alice", session_id="sess-a")
        before = admin_h.service.store.get("sess-a").state
        r = self._post(admin_h, verb, headers=_bearer("mallory", ["user"]))
        assert r.status_code == 403
        assert r.headers["x-platform-error-code"] == "companionvenue.forbidden"
        assert admin_h.service.store.get("sess-a").state == before
        denied = _venue_rows(admin_h.audit, "venue.admin.denied")
        assert denied and denied[-1]["actor"] == "mallory"
