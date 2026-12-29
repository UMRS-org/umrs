"""``GET /umrs/sites/me/capabilities`` and ``POST /umrs/sites/me/checkup``
(ADR-141 D-3, D-4).

The routes are driven through their module seams: the store, the flags, the
lane, the survey and the record builder are fakes, so no cluster, database or
site file is read.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_surface_characterization import _iter_api_routes
from umrs.api import site_capabilities as api

_USER = {"X-User-ID": "alice", "X-Verified-Project-ID": "proj-a"}
_ADMIN = {**_USER, "X-User-ID": "root", "X-Verified-Is-Admin": "true"}
_FLAGS = {
    "single_node": True,
    "arrays": False,
    "multi_node": False,
    "mpi": False,
    "cancel_verification": True,
    "queue_estimate": False,
    "accounting_receipt": False,
}
_SURVEY = {
    "format": 1,
    "collector": "slurm-login/1",
    "scheduler": {"kind": "slurm", "version": "23.02.6"},
    "partitions": [],
    "errors": [],
}
_DB_SECRET = "postgresql://umrs:hunter2@db.internal/umrs"
_SSH_LINE = "ssh -i /home/umrs/.ssh/secret_key svc-login@login1.cluster.example"
_KEYS = {"site", "status", "flags", "record"}
_GET = "/umrs/sites/me/capabilities"
_POST = "/umrs/sites/me/checkup"


class CheckupError(ValueError):
    """Stands in for ``umrs.server.site_checkup.CheckupError``."""


class _Store:
    """A one-record store; ``fail`` names the methods that raise."""

    def __init__(self, record: dict[str, Any] | None = None) -> None:
        self.record = record
        self.fail: set[str] = set()

    def _check(self, method: str) -> None:
        if method in self.fail:
            raise RuntimeError(f"{_DB_SECRET}: relation does not exist")

    def get(self) -> dict[str, Any] | None:
        self._check("get")
        return self.record

    def put(self, record: dict[str, Any]) -> None:
        self._check("put")
        self.record = record


def _old_record() -> dict[str, Any]:
    return {
        "format": 1,
        "site": "front-a",
        "measured_at": "2026-01-01T00:00:00Z",
        "collector": "slurm-login/1",
        "digest": "sha256:old",
        "login": {"scheduler": {"kind": "slurm", "version": "22.05"}},
        "flags": dict(_FLAGS),
    }


def _build_record(site_name: str, survey: dict, flags: dict) -> dict[str, Any]:
    login = {k: v for k, v in survey.items() if k not in ("format", "collector")}
    return {
        "format": 1,
        "site": site_name,
        "measured_at": "2026-12-29T00:00:00Z",
        "collector": survey["collector"],
        "digest": "sha256:new",
        "login": login,
        "flags": flags,
    }


def _secret_site() -> SimpleNamespace:
    """A site whose config holds values that must never reach a body."""
    scheduler = SimpleNamespace(kind="slurm-remote", ssh_key="/secret/id_ed25519")
    return SimpleNamespace(name="front-a", scheduler=scheduler, login="svc-secret")


@pytest.fixture
def world(monkeypatch) -> SimpleNamespace:
    """The seams of the router, each a fake the test can change."""
    state = SimpleNamespace(
        store=_Store(), lane=True, surveyed=[], survey_error=None, stale=False, errors=[]
    )

    def survey(executor: Any) -> dict[str, Any]:
        state.surveyed.append(executor)
        if state.survey_error is not None:
            raise state.survey_error
        return {**_SURVEY, "errors": list(state.errors)}

    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.delenv(api.MAX_AGE_ENV, raising=False)
    monkeypatch.delenv("UMRS_VENUE_ADMIN", raising=False)
    monkeypatch.setattr(api, "_load_site", _secret_site)
    monkeypatch.setattr(api, "_store", lambda: state.store)
    monkeypatch.setattr(api, "_flags", lambda _site: dict(_FLAGS))
    monkeypatch.setattr(api, "_lane_available", lambda: state.lane)
    monkeypatch.setattr(api, "_executor", lambda: "executor")
    monkeypatch.setattr(api, "_survey", survey)
    monkeypatch.setattr(api, "_checkup_error", lambda: CheckupError)
    monkeypatch.setattr(api, "_usable", lambda survey: "partitions" not in survey["errors"])
    monkeypatch.setattr(api, "_record", _build_record)
    monkeypatch.setattr(api, "_is_stale", lambda _record, _days: state.stale)
    app = FastAPI()
    app.include_router(api.router)
    state.client = TestClient(app)
    return state


def _code(response: Any) -> str:
    return response.headers.get("x-platform-error-code", "")


def _broken_store() -> Any:
    raise RuntimeError(f"{_DB_SECRET}: connection refused")


def _assert_no_store_refusal(response: Any) -> None:
    assert response.status_code == 503
    assert _code(response) == "projects.unavailable"
    assert "hunter2" not in response.text and "db.internal" not in response.text


# ── GET ──────────────────────────────────────────────────────────────────


def test_get_refuses_an_anonymous_caller(world) -> None:
    response = world.client.get(_GET)
    assert response.status_code == 401
    assert _code(response) == "scopeidentity.unauthorized"


def test_get_without_a_record_says_never(world) -> None:
    body = world.client.get(_GET, headers=_USER).json()
    assert body == {"site": "front-a", "status": "never", "flags": _FLAGS, "record": None}


def test_get_without_a_store_says_never(world) -> None:
    world.store = None
    body = world.client.get(_GET, headers=_USER).json()
    assert (body["status"], body["record"], body["flags"]) == ("never", None, _FLAGS)


def test_get_with_a_store_that_raises_says_never_with_the_flags(world) -> None:
    world.store.record = _old_record()
    world.store.fail = {"get"}
    response = world.client.get(_GET, headers=_USER)
    assert response.status_code == 200
    assert response.json() == {
        "site": "front-a",
        "status": "never",
        "flags": _FLAGS,
        "record": None,
    }


def test_get_with_a_store_that_does_not_build_says_never(world, monkeypatch) -> None:
    monkeypatch.setattr(api, "_store", _broken_store)
    response = world.client.get(_GET, headers=_USER)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == _KEYS
    assert (body["status"], body["record"], body["flags"]) == ("never", None, _FLAGS)


def test_get_with_a_record_says_measured(world) -> None:
    world.store.record = _old_record()
    body = world.client.get(_GET, headers=_USER).json()
    assert body["status"] == "measured"
    assert body["record"] == _old_record()


def test_an_old_record_is_measured_while_no_age_is_set(world) -> None:
    world.store.record, world.stale = _old_record(), True
    assert world.client.get(_GET, headers=_USER).json()["status"] == "measured"


def test_an_old_record_is_served_with_the_stale_mark(world, monkeypatch) -> None:
    monkeypatch.setenv(api.MAX_AGE_ENV, "30")
    world.store.record, world.stale = _old_record(), True
    body = world.client.get(_GET, headers=_USER).json()
    assert body["status"] == "stale"
    assert body["record"] == _old_record()


def test_a_fresh_record_stays_measured_under_an_age(world, monkeypatch) -> None:
    monkeypatch.setenv(api.MAX_AGE_ENV, "30")
    world.store.record = _old_record()
    assert world.client.get(_GET, headers=_USER).json()["status"] == "measured"


@pytest.mark.parametrize("value", ["", "0", "-3", "soon"])
def test_no_usable_age_means_never_stale(monkeypatch, value) -> None:
    monkeypatch.setenv(api.MAX_AGE_ENV, value)
    assert api._max_age_days() == 0.0


def test_the_body_holds_only_what_the_seams_returned(world) -> None:
    world.store.record = _old_record()
    response = world.client.get(_GET, headers=_USER)
    assert set(response.json()) == {"site", "status", "flags", "record"}
    assert "secret" not in response.text


# ── POST ─────────────────────────────────────────────────────────────────


def test_post_refuses_an_anonymous_caller(world) -> None:
    response = world.client.post(_POST)
    assert response.status_code == 401
    assert world.surveyed == []


def test_post_refuses_a_caller_who_is_not_admin(world) -> None:
    response = world.client.post(_POST, headers=_USER)
    assert response.status_code == 403
    assert _code(response) == "auth.admin_required"
    assert world.surveyed == [] and world.store.record is None


@pytest.mark.parametrize(
    "mark",
    [{"x-r4-actor": "agent"}, {"x-umrs-actor": "agent"}, {"x-r4-scope": "tok"}],
)
def test_post_refuses_an_agent_request_of_an_admin(world, mark) -> None:
    response = world.client.post(_POST, headers={**_ADMIN, **mark})
    assert response.status_code == 403
    assert _code(response) == "hpcaccess.person_required"
    assert world.surveyed == [] and world.store.record is None


def test_post_without_a_lane_is_refused_and_stores_nothing(world) -> None:
    world.lane = False
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 409
    assert _code(response) == "workflows.lane_unavailable"
    assert world.surveyed == [] and world.store.record is None


def test_post_with_a_lane_that_does_not_build_is_refused(world, monkeypatch) -> None:
    def broken() -> Any:
        raise RuntimeError("UMRS_STEP_IMAGE is not set")

    monkeypatch.setattr(api, "_executor", broken)
    response = world.client.post(_POST, headers=_ADMIN)
    assert _code(response) == "workflows.lane_unavailable"
    assert "UMRS_STEP_IMAGE" not in response.text
    assert world.store.record is None


def test_post_without_a_store_is_refused_before_the_survey(world) -> None:
    world.store = None
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 503
    assert _code(response) == "projects.unavailable"
    assert world.surveyed == []


def test_post_with_a_store_that_raises_on_read_runs_no_survey(world) -> None:
    world.store.fail = {"get"}
    response = world.client.post(_POST, headers=_ADMIN)
    _assert_no_store_refusal(response)
    assert world.surveyed == []


def test_post_with_a_store_that_does_not_build_runs_no_survey(world, monkeypatch) -> None:
    monkeypatch.setattr(api, "_store", _broken_store)
    response = world.client.post(_POST, headers=_ADMIN)
    _assert_no_store_refusal(response)
    assert world.surveyed == []


def test_post_with_a_store_that_raises_on_write_is_refused(world) -> None:
    world.store.record = _old_record()
    world.store.fail = {"put"}
    response = world.client.post(_POST, headers=_ADMIN)
    _assert_no_store_refusal(response)
    assert world.surveyed == ["executor"]
    assert world.store.record == _old_record()


def test_a_failed_survey_is_refused_and_keeps_the_earlier_record(world) -> None:
    world.store.record = _old_record()
    world.survey_error = CheckupError("the helper answered no JSON object")
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 502
    assert _code(response) == "workflows.bad_gateway"
    assert "the site check-up failed; nothing was stored" in response.text
    assert world.store.record == _old_record()


def test_a_failed_survey_never_echoes_the_exception_text(world) -> None:
    world.survey_error = CheckupError(f"command failed: {_SSH_LINE} python3 /opt/helper.py")
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 502
    assert _code(response) == "workflows.bad_gateway"
    for word in ("ssh", "secret_key", "svc-login", "login1"):
        assert word not in response.text
    assert world.store.record is None


def test_a_survey_without_partitions_keeps_the_earlier_record(world) -> None:
    world.store.record = _old_record()
    world.errors = ["partitions"]
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 502
    assert _code(response) == "workflows.bad_gateway"
    assert "the earlier record is kept" in response.text
    assert world.store.record == _old_record()
    served = world.client.get(_GET, headers=_USER).json()
    assert served["record"] == _old_record()


def test_a_survey_with_other_parts_in_errors_is_stored(world) -> None:
    world.store.record = _old_record()
    world.errors = ["modules"]
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == _KEYS
    assert body["record"]["login"]["errors"] == ["modules"]
    assert world.store.record == body["record"]


def test_post_stores_the_record_and_get_returns_it(world) -> None:
    world.store.record = _old_record()
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"site", "status", "flags", "record"}
    assert body["status"] == "measured"
    assert body["record"]["digest"] == "sha256:new"
    assert body["record"]["site"] == "front-a"
    assert body["record"]["flags"] == _FLAGS
    assert "format" not in body["record"]["login"]
    assert world.surveyed == ["executor"]
    assert world.store.record == body["record"]
    assert world.client.get(_GET, headers=_USER).json() == body
    assert "secret" not in response.text


def test_a_venue_rule_refuses_an_admin_without_the_role(world, monkeypatch) -> None:
    from umrs.admin import venue_admin

    monkeypatch.setenv(venue_admin.VENUE_ADMIN_ENV, "enforce")
    monkeypatch.setattr(venue_admin, "venue_role", lambda _identity: "user")
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 403
    assert world.surveyed == [] and world.store.record is None


# ── the real application ─────────────────────────────────────────────────


def test_the_sidecar_app_mounts_both_routes(monkeypatch) -> None:
    from umrs.server import http_sidecar

    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    paths = {route.path for route in _iter_api_routes(http_sidecar._create_app())}
    assert {_GET, _POST} <= paths
