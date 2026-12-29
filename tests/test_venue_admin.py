"""An admin credential counts only with this venue's own user record.

``UMRS_VENUE_ADMIN=enforce`` asks this venue's record; ``report`` only logs;
``off`` uses the credential's role.
"""

from __future__ import annotations

import logging
import time

import jwt
import pytest

pytest.importorskip("fastapi")

from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from umrs.admin import account_cascade, venue_admin
from umrs.admin.user_store import UserStore
from umrs.api import endpoints as endpoints_api
from umrs.api import loop as loop_api
from umrs.api import zmq_sessions
from umrs.api.admin_auth import require_session_admin
from umrs.api.venue_admin_gate import VenueAdminMiddleware
from umrs.core.session_curve_provider import SessionCredentialsProvider

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "venue-admin-test-secret-0123456789abcdef"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_USER_FILES_DIR", str(tmp_path))
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_VENUE_ADMIN", "enforce")
    venue_admin._logged_at.clear()
    venue_admin._session_checked.clear()


@pytest.fixture
def users(tmp_path):
    store = UserStore(tmp_path)
    store.create("local-admin", role="admin")
    store.create("visitor", role="user")
    store.create("gone", role="admin")
    store.set_disabled("gone", True)
    return store


def _unreadable(monkeypatch) -> None:
    def fail(_identity):
        raise RuntimeError("database down")

    monkeypatch.setattr(venue_admin, "read_record", fail)


def _signed(user: str, *, admin: bool = True, flag: str | None = None) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": "p1",
        "X-Verified-Is-Admin": flag if flag is not None else ("true" if admin else "false"),
        "X-Verified-HMAC": sign_claims(SECRET, user, "p1", admin),
    }


def _endpoint_header_admin(headers: dict[str, str]) -> bool:
    return endpoints_api._caller_is_admin(
        authorization=None,
        x_user_id=headers["X-User-ID"],
        x_verified_is_admin=headers["X-Verified-Is-Admin"],
        x_verified_project_id=headers["X-Verified-Project-ID"],
        x_verified_hmac=headers["X-Verified-HMAC"],
    )


def _bearer(user: str, **claims) -> str:
    body = {"sub": user, "project_id": "p1", "exp": int(time.time()) + 86400, **claims}
    return "Bearer " + jwt.encode(body, SECRET, algorithm="HS256")


# ── the record ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("user", "role"),
    [
        ("local-admin", "admin"),
        ("visitor", "user"),
        ("gone", "disabled"),
        ("nobody", "absent"),
        ("", "absent"),
    ],
)
def test_the_role_comes_from_this_venues_record(users, user, role):
    assert venue_admin.venue_role(user) == role


def test_an_unreadable_record_is_unknown_not_absent(users, monkeypatch):
    _unreadable(monkeypatch)
    assert venue_admin.venue_role("local-admin") == "unknown"
    assert not venue_admin.venue_admin_allowed("local-admin", "t")


def test_an_idp_subject_maps_to_its_account(users):
    users.set_oidc_subject("local-admin", "0012345")
    assert venue_admin.venue_role("0012345") == "admin"


def test_a_misspelt_mode_is_refused(monkeypatch):
    monkeypatch.setenv("UMRS_VENUE_ADMIN", "enforced")
    with pytest.raises(ValueError, match="UMRS_VENUE_ADMIN"):
        venue_admin.venue_admin_mode()


def test_off_reads_no_record(monkeypatch):
    monkeypatch.setenv("UMRS_VENUE_ADMIN", "off")
    _unreadable(monkeypatch)
    assert venue_admin.venue_admin_allowed("anyone", "t")


def _report_lines(caplog) -> list[str]:
    messages = [record.getMessage() for record in caplog.records]
    return [line for line in messages if "venue_admin mode=" in line]


@pytest.mark.parametrize(("user", "role"), [("visitor", "user"), ("local-admin", "admin")])
def test_report_changes_nothing_and_logs_each_result_once(users, monkeypatch, caplog, user, role):
    monkeypatch.setenv("UMRS_VENUE_ADMIN", "report")
    with caplog.at_level(logging.INFO, logger=venue_admin.logger.name):
        allowed = [venue_admin.venue_admin_allowed(user, "t") for _ in range(3)]
    assert allowed == [True, True, True]
    assert [line.endswith(f"record={role}") for line in _report_lines(caplog)] == [True]


# ── bearer tokens ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("claim", ["roles", "groups"])
def test_a_bearer_admin_needs_the_local_role(users, claim):
    def admin(user: str) -> bool:
        return endpoints_api._caller_is_admin(_bearer(user, **{claim: ["admin"]}))

    assert admin("local-admin")
    assert not admin("visitor")
    assert not admin("nobody")
    assert not admin("gone")


def test_the_record_alone_adds_no_role(users):
    assert not endpoints_api._caller_is_admin(_bearer("local-admin", roles=["user"]))


def test_a_visiting_admin_cannot_name_a_foreign_project(users):
    claims = {"sub": "visitor", "roles": ["admin"], "project_id": "p1"}
    assert endpoints_api._claim_can_access_project(claims, "p1")
    assert not endpoints_api._claim_can_access_project(claims, "p2")


# ── signed headers ──────────────────────────────────────────────────────────


def test_signed_admin_header_requires_local_role_for_endpoint_dependency(users, monkeypatch):
    headers = _signed("visitor")
    assert _endpoint_header_admin(headers) is False

    users.set_role("visitor", "admin")
    assert _endpoint_header_admin(headers) is True
    assert _endpoint_header_admin(_signed("visitor", admin=False)) is False

    _unreadable(monkeypatch)
    assert _endpoint_header_admin(headers) is False


def _gated_app() -> TestClient:
    app = FastAPI()
    app.add_middleware(VenueAdminMiddleware)

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    def any_route(path: str, request: Request) -> dict[str, str]:
        return {"path": path}

    return TestClient(app)


@pytest.mark.parametrize("flag", ["true", "TRUE", "1", "yes", "on"])
def test_a_signed_admin_needs_the_local_role(users, flag):
    client = _gated_app()
    assert client.get("/x", headers=_signed("local-admin", flag=flag)).status_code == 200
    for user in ("visitor", "nobody", "gone"):
        refused = client.get("/x", headers=_signed(user, flag=flag))
        assert refused.status_code == 403, user
        assert refused.json()["detail"]["error"] == "venue_admin_required"


def test_an_unreadable_record_is_a_503(users, monkeypatch):
    _unreadable(monkeypatch)
    refused = _gated_app().get("/x", headers=_signed("local-admin"))
    assert refused.status_code == 503
    assert refused.json()["detail"]["error"] == "venue_role_unavailable"


def test_everyone_else_passes_the_gate(users):
    client = _gated_app()
    assert client.get("/x").status_code == 200
    assert client.get("/x", headers=_signed("visitor", admin=False)).status_code == 200
    forged = {**_signed("visitor"), "X-Verified-HMAC": "v1=00"}
    assert client.get("/x", headers=forged).status_code == 200  # the route's own 401


def test_outside_strict_mode_an_unsigned_admin_is_checked_too(users, monkeypatch):
    """The routes accept it there, so the gate asks the record."""
    headers = {k: v for k, v in _signed("visitor").items() if k != "X-Verified-HMAC"}
    assert _gated_app().get("/x", headers=headers).status_code == 200  # strict: route's 401
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    assert _gated_app().get("/x", headers=headers).status_code == 403


@pytest.mark.parametrize("mode", ["off", "report"])
def test_only_enforce_refuses(users, monkeypatch, mode):
    monkeypatch.setenv("UMRS_VENUE_ADMIN", mode)
    assert _gated_app().get("/x", headers=_signed("visitor")).status_code == 200


def _http_admin_client() -> TestClient:
    app = FastAPI()

    @app.get("/admin")
    def admin(user: str = Depends(require_session_admin)):
        return {"user": user}

    return TestClient(app)


def test_http_admin_enforce_requires_enabled_venue_record(users):
    client = _http_admin_client()
    for user in ("visitor", "gone", "absent"):
        credentials = (
            {"Authorization": _bearer(user, roles=["admin"])},
            _signed(user),
        )
        for headers in credentials:
            refused = client.get("/admin", headers=headers)
            assert refused.status_code == 403
            assert refused.json()["detail"] == {
                "error": "venue_admin_required",
                "message": "not an admin at this venue",
            }

    users.set_role("visitor", "admin")
    for headers in (
        {"Authorization": _bearer("visitor", roles=["admin"])},
        _signed("visitor"),
    ):
        accepted = client.get("/admin", headers=headers)
        assert accepted.status_code == 200
        assert accepted.json() == {"user": "visitor"}


def test_http_admin_non_admin_credential_cannot_be_promoted(users):
    client = _http_admin_client()
    users.set_role("visitor", "admin")
    assert client.get("/admin", headers=_signed("visitor", admin=False)).status_code == 403
    assert client.get(
        "/admin", headers={"Authorization": _bearer("visitor", roles=["user"])}
    ).status_code == 403


@pytest.mark.parametrize("mode", ["off", "report"])
def test_http_admin_off_and_report_preserve_answers(users, monkeypatch, caplog, mode):
    client = _http_admin_client()
    users.set_role("visitor", "user")
    monkeypatch.setenv("UMRS_VENUE_ADMIN", mode)
    venue_admin._logged_at.clear()
    with caplog.at_level(logging.WARNING, logger=venue_admin.__name__):
        for headers in (
            {"Authorization": _bearer("visitor", roles=["admin"])},
            _signed("visitor"),
        ):
            assert client.get("/admin", headers=headers).status_code == 200
    if mode == "report":
        assert "surface=http_session" in caplog.text
        assert "record=user" in caplog.text


def test_only_the_gateways_standing_question_is_exempt(users):
    client, headers = _gated_app(), _signed("visitor")
    assert client.get("/umrs/projects?standing_only=true", headers=headers).status_code == 200
    for method, url in (
        ("GET", "/umrs/projects"),
        ("GET", "/umrs/projects?standing_only=false"),
        ("GET", "/umrs/projects?standing_only=true&standing_only=false"),
        ("GET", "/umrs/projects/p1?standing_only=true"),
        ("POST", "/umrs/projects?standing_only=true"),
    ):
        assert client.request(method, url, headers=headers).status_code == 403, url


@pytest.mark.parametrize("flag", ["1", "True", "TRUE"])
def test_a_loop_caller_signed_as_a_user_is_not_an_admin(users, flag):
    """Only the exact value the signature covers is an admin."""
    headers = _signed("visitor", admin=False, flag=flag)
    caller = loop_api._loop_caller(
        headers["X-User-ID"], "p1", headers["X-Verified-Is-Admin"], headers["X-Verified-HMAC"]
    )
    assert not caller.is_admin


# ── ZMQ sessions ────────────────────────────────────────────────────────────


@pytest.fixture
def zmq_client():
    provider = SessionCredentialsProvider(max_ttl_seconds=86400, max_per_user=5)
    zmq_sessions.set_session_curve_provider(provider)
    app = FastAPI()
    app.include_router(zmq_sessions.router)
    yield TestClient(app), provider
    zmq_sessions.set_session_curve_provider(None)


def _register(client: TestClient, user: str) -> str:
    answer = client.post(
        "/umrs/zmq/session",
        json={"client_public_key": "A" * 40},
        headers={"Authorization": _bearer(user, roles=["admin"])},
    )
    assert answer.status_code in (200, 201), answer.text
    return answer.json()["session_id"]


def test_a_zmq_session_carries_the_local_role(users, zmq_client):
    client, provider = zmq_client
    assert not provider.get_session(_register(client, "visitor")).grants.is_admin


def test_a_refresh_does_not_outlive_the_role(users, zmq_client):
    client, provider = zmq_client
    session = _register(client, "local-admin")
    assert provider.get_session(session).grants.is_admin
    headers = {"Authorization": _bearer("local-admin", roles=["admin"])}
    url, body = f"/umrs/zmq/session/{session}/refresh", {"ttl_seconds": 3600}
    assert client.post(url, json=body, headers=headers).status_code == 200
    users.set_role("local-admin", "user")
    assert client.post(url, json=body, headers=headers).status_code == 403


def test_an_open_session_loses_admin_with_the_role(users, zmq_client, monkeypatch):
    client, provider = zmq_client
    entry = provider.get_session(_register(client, "local-admin"))
    assert venue_admin.session_is_admin(entry)
    users.set_role("local-admin", "user")
    assert venue_admin.session_is_admin(entry)  # inside the window
    monkeypatch.setattr(venue_admin, "SESSION_RECHECK_SEC", 0.0)
    assert not venue_admin.session_is_admin(entry)
    monkeypatch.setenv("UMRS_VENUE_ADMIN", "off")
    assert venue_admin.session_is_admin(entry)


@pytest.mark.parametrize("held", [True, False])
def test_the_message_queue_asks_at_use(users, zmq_client, held):
    from umrs.core.MessageQueue import MessageQueue
    from umrs.core.TaskCmdStatus import TaskCmd

    client, provider = zmq_client
    entry = provider.get_session(_register(client, "local-admin"))
    if not held:
        users.set_role("local-admin", "user")
    queue = MessageQueue.__new__(MessageQueue)
    queue._auth_sessions, queue._current_session_entry = {}, entry
    queue._sender_entries, queue._identity_provider = None, lambda: provider
    queue._session_entry = lambda _provider, _session: entry
    command = [TaskCmd.JOB_SUBMIT, "other"]
    fields = queue._bind_session_identity(TaskCmd.JOB_SUBMIT, command, b"z", entry.session_id)
    assert queue._session_is_admin(entry) is held
    assert queue.get_auth_context("other").is_admin is held
    assert fields[1] == ("other" if held else "local-admin")


def test_an_unreadable_record_asks_the_zmq_client_to_retry(users, zmq_client, monkeypatch):
    client, _provider = zmq_client
    session = _register(client, "local-admin")
    headers = {"Authorization": _bearer("local-admin", roles=["admin"])}
    _unreadable(monkeypatch)
    for url, body in (
        ("/umrs/zmq/session", {"client_public_key": "B" * 40}),
        (f"/umrs/zmq/session/{session}/refresh", {"ttl_seconds": 3600}),
    ):
        assert client.post(url, json=body, headers=headers).status_code == 503, url


# ── the server ──────────────────────────────────────────────────────────────


def test_the_real_app_has_the_gate(users, monkeypatch):
    from umrs.server import http_sidecar

    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    refused = TestClient(http_sidecar._create_app()).get("/umrs/jobs", headers=_signed("visitor"))
    assert refused.status_code == 403
    assert refused.json()["detail"]["error"] == "venue_admin_required"


def test_a_misspelt_mode_stops_the_server(monkeypatch):
    from umrs.server import http_sidecar

    class Exited(BaseException):
        pass

    def leave(code: int) -> None:
        raise Exited(code)

    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    monkeypatch.setattr(http_sidecar.os, "_exit", leave)
    monkeypatch.setattr(http_sidecar.logging, "shutdown", lambda: None)
    monkeypatch.setenv("UMRS_VENUE_ADMIN", "enforced")
    with pytest.raises(Exited, match=str(http_sidecar.REFUSE_TO_START_EXIT_CODE)):
        http_sidecar._create_app_or_refuse()


def test_a_disabled_admin_record_grants_no_role(users, monkeypatch, tmp_path):
    from umrs.shared import auth

    class _Ids:
        def get_or_create_user_id(self, name: str) -> str:
            return name

    monkeypatch.setattr(auth, "get_identity_store", lambda: _Ids())
    role = auth.create_auth_context_from_request("local-admin").role
    assert role == auth.UserRole.ADMIN
    assert auth.create_auth_context_from_request("gone").role != auth.UserRole.ADMIN


def test_the_helper_reads_the_cascades_record():
    """One reader of the record (JSON disable first, then the row)."""
    assert venue_admin.read_record is account_cascade.read_record
