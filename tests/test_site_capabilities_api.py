"""``GET /umrs/sites/me/capabilities``, ``POST /umrs/sites/me/checkup``
(ADR-141 D-3, D-4) and ``GET /umrs/sites/me/capabilities/drift`` (slice 6).

The routes are driven through their module seams: the store, the flags, the
lane, the survey, the record builder, the round rule, the targets and the
round thread are fakes, so no cluster, database, site file, thread or sleep is
used.
"""

from __future__ import annotations

import json
import sys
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
_ROUND = "0123456789ab"
_WORKDIR = "/lustre/private-root/checkup-0123456789ab-0-x"
_NOW = 1_800_000_000.0
_RUNNING = "a site check-up is already running; read its progress on the capabilities route"
_TOO_SOON = "a site check-up ran a short time ago; try again in a few minutes"
_GET = "/umrs/sites/me/capabilities"
_DRIFT = "/umrs/sites/me/capabilities/drift"
_POST = "/umrs/sites/me/checkup"


class CheckupError(ValueError):
    """Stands in for ``umrs.server.site_checkup.CheckupError``."""


class _Store:
    """A one-record store with its private round column.

    ``fail`` names the methods that raise; ``outcome`` is what ``start_round``
    answers; ``started`` holds the time of each ``start_round`` call.
    """

    def __init__(self, record: dict[str, Any] | None = None) -> None:
        self.record = record
        self.checkup: dict[str, Any] | None = None
        self.fail: set[str] = set()
        self.outcome = "started"
        self.started: list[float] = []

    def _check(self, method: str) -> None:
        if method in self.fail:
            raise RuntimeError(f"{_DB_SECRET}: relation does not exist")

    def get(self) -> dict[str, Any] | None:
        self._check("get")
        return self.record

    def put(self, record: dict[str, Any]) -> None:
        self._check("put")
        self.record = record

    def progress(self) -> dict[str, Any] | None:
        self._check("progress")
        return self.checkup

    def start_round(self, record: dict, progress: dict, *, now: float) -> str:
        self._check("start_round")
        self.started.append(now)
        if self.outcome == "started":
            self.record, self.checkup = record, json.loads(json.dumps(progress))
        return self.outcome

    def amend(self, round_id: str, change: Any) -> bool:
        self._check("amend")
        if (self.checkup or {}).get("round") != round_id:
            return False
        self.record, self.checkup = change(self.record, self.checkup)
        return True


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


def _build_record(site_name: str, survey: dict, flags: dict, compute: dict) -> dict[str, Any]:
    login = {k: v for k, v in survey.items() if k not in ("format", "collector")}
    return {
        "format": 2,
        "site": site_name,
        "measured_at": "2026-12-29T00:00:00Z",
        "collector": survey["collector"],
        "digest": "sha256:new",
        "login": login,
        "flags": flags,
        "compute": compute,
    }


def _target(partition: str, refusal: str = "") -> SimpleNamespace:
    """Stands in for ``umrs.server.site_checkup.ComputeTarget``."""
    return SimpleNamespace(partition=partition, refusal=refusal)


def _entry(state: str, reason: str = "") -> dict[str, Any]:
    return {
        "state": state,
        "reason": reason,
        "measured_at": None,
        "collector": None,
        "facts": None,
        "node_groups": 0,
        "last_attempt": None,
    }


def _target_entry(target: Any) -> dict[str, Any]:
    if target.refusal:
        return _entry("not_measured", target.refusal)
    return _entry("pending")


def _progress(targets: list[Any], *, started_by: str, now: float) -> dict[str, Any]:
    """A running round's private progress: a round id and a work directory."""
    parts = {t.partition: {"phase": "planned", "workdir": _WORKDIR} for t in targets}
    return {
        "round": _ROUND,
        "state": "running",
        "started_by": started_by,
        "started_at": now,
        "partitions": parts,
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
    state.block, state.blocked, state.targets = "", [], []
    state.earlier, state.threads, state.thread_error = [], [], None

    def survey(executor: Any) -> dict[str, Any]:
        state.surveyed.append(executor)
        if state.survey_error is not None:
            raise state.survey_error
        return {**_SURVEY, "errors": list(state.errors)}

    def round_block(progress: Any, now: float) -> str:
        state.blocked.append((progress, now))
        return state.block

    def initial_compute(targets: list[Any], earlier: Any) -> dict[str, Any]:
        state.earlier.append(earlier)
        return {t.partition: _target_entry(t) for t in targets}

    def run_round_thread(*args: Any) -> None:
        state.threads.append(args)
        if state.thread_error is not None:
            raise state.thread_error

    def interrupted(record: dict, partition: str, at: str) -> dict[str, Any]:
        entry = {**_entry("not_measured", "interrupted"), "last_attempt": at}
        return {**record, "compute": {**record["compute"], partition: entry}}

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
    monkeypatch.setattr(api, "_now", lambda: _NOW)
    monkeypatch.setattr(api, "_round_block", round_block)
    monkeypatch.setattr(api, "_targets", lambda _site, _survey: state.targets)
    monkeypatch.setattr(api, "_initial_compute", initial_compute)
    monkeypatch.setattr(api, "_initial_progress", _progress)
    monkeypatch.setattr(api, "_run_round_thread", run_round_thread)
    monkeypatch.setattr(api, "_interrupted", interrupted)
    app = FastAPI()
    app.include_router(api.router)
    state.client = TestClient(app)
    return state


def _code(response: Any) -> str:
    return response.headers.get("x-platform-error-code", "")


def _broken_store() -> Any:
    raise RuntimeError(f"{_DB_SECRET}: connection refused")


def _leaks(text: str) -> list[str]:
    """The private words of a round's progress that *text* holds."""
    words = (_ROUND, "private-root", "workdir", "started_by", "phase", "planned")
    return [word for word in words if word in text]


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


def test_get_never_returns_the_rounds_progress(world) -> None:
    world.store.record = _old_record()
    world.store.checkup = _progress([_target("gpu")], started_by="root", now=_NOW)
    response = world.client.get(_GET, headers=_USER)
    assert response.json() == {
        "site": "front-a",
        "status": "measured",
        "flags": _FLAGS,
        "record": _old_record(),
    }
    assert _leaks(response.text) == []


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
    assert (world.blocked, world.store.started, world.threads) == ([], [], [])


@pytest.mark.parametrize(
    "mark",
    [{"x-r4-actor": "agent"}, {"x-umrs-actor": "agent"}, {"x-r4-scope": "tok"}],
)
def test_post_refuses_an_agent_request_of_an_admin(world, mark) -> None:
    response = world.client.post(_POST, headers={**_ADMIN, **mark})
    assert response.status_code == 403
    assert _code(response) == "hpcaccess.person_required"
    assert world.surveyed == [] and world.store.record is None
    assert (world.blocked, world.store.started, world.threads) == ([], [], [])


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


def test_post_with_a_store_that_raises_on_the_progress_runs_no_survey(world) -> None:
    world.store.fail = {"progress"}
    response = world.client.post(_POST, headers=_ADMIN)
    _assert_no_store_refusal(response)
    assert (world.surveyed, world.blocked) == ([], [])


def test_post_with_a_store_that_raises_on_write_is_refused(world) -> None:
    world.store.record = _old_record()
    world.targets = [_target("gpu")]
    world.store.fail = {"start_round"}
    response = world.client.post(_POST, headers=_ADMIN)
    _assert_no_store_refusal(response)
    assert "the measured record was not stored" in response.text
    assert (world.surveyed, world.threads) == (["executor"], [])
    assert (world.store.record, world.store.checkup) == (_old_record(), None)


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
    body = response.json()
    record = body["record"]
    assert (response.status_code, set(body), body["status"]) == (200, _KEYS, "measured")
    assert (record["digest"], record["site"], record["flags"]) == ("sha256:new", "front-a", _FLAGS)
    assert "format" not in record["login"]
    assert (world.surveyed, world.store.record) == (["executor"], record)
    assert world.client.get(_GET, headers=_USER).json() == body
    assert "secret" not in response.text


# ── POST: the round ──────────────────────────────────────────────────────


@pytest.mark.parametrize(("block", "sentence"), [("running", _RUNNING), ("too_soon", _TOO_SOON)])
def test_a_round_that_blocks_refuses_before_the_survey(world, block, sentence) -> None:
    world.store.record = _old_record()
    world.store.checkup = {"round": "other", "state": "running"}
    world.block, world.targets = block, [_target("gpu")]
    response = world.client.post(_POST, headers=_ADMIN)
    assert (response.status_code, _code(response)) == (409, "workflows.conflict")
    assert sentence in response.text
    assert world.blocked == [({"round": "other", "state": "running"}, _NOW)]
    assert (world.surveyed, world.store.started, world.threads) == ([], [], [])
    assert world.store.record == _old_record()


@pytest.mark.parametrize(("outcome", "sentence"), [("running", _RUNNING), ("too_soon", _TOO_SOON)])
def test_a_round_started_during_the_survey_refuses_this_one(world, outcome, sentence) -> None:
    world.store.record = _old_record()
    world.store.outcome, world.targets = outcome, [_target("gpu")]
    response = world.client.post(_POST, headers=_ADMIN)
    assert (response.status_code, _code(response)) == (409, "workflows.conflict")
    assert sentence in response.text
    assert (world.surveyed, world.store.started) == (["executor"], [_NOW])
    assert (world.threads, world.store.record) == ([], _old_record())
    assert _leaks(response.text) == []


def test_post_starts_the_round_and_answers_pending_entries(world) -> None:
    world.targets = [_target("gpu"), _target("old", "unavailable")]
    response = world.client.post(_POST, headers=_ADMIN)
    body = response.json()
    compute = {"gpu": _entry("pending"), "old": _entry("not_measured", "unavailable")}
    assert (response.status_code, set(body), body["status"]) == (200, _KEYS, "measured")
    assert (body["record"]["compute"], world.store.record) == (compute, body["record"])
    assert world.threads == [("executor", world.store, world.targets, _ROUND)]
    assert (world.store.checkup["state"], world.store.checkup["started_by"]) == ("running", "root")
    assert world.client.get(_GET, headers=_USER).json() == body
    assert _leaks(response.text) == []


def test_the_round_is_written_once_at_the_time_after_the_survey(world, monkeypatch) -> None:
    clock = iter([_NOW, _NOW + 170.0])
    monkeypatch.setattr(api, "_now", lambda: next(clock))
    world.targets = [_target("gpu")]
    assert world.client.post(_POST, headers=_ADMIN).status_code == 200
    assert world.blocked == [(None, _NOW)]
    assert (world.store.started, world.store.checkup["started_at"]) == (
        [_NOW + 170.0],
        _NOW + 170.0,
    )


@pytest.mark.parametrize(
    "targets",
    [[], [_target("old", "unavailable")], [_target("a", "identity"), _target("b", "identity")]],
)
def test_a_round_without_a_job_starts_no_thread_and_is_stored_done(world, targets) -> None:
    world.targets = targets
    response = world.client.post(_POST, headers=_ADMIN)
    stored = {t.partition: _target_entry(t) for t in targets}
    assert (response.status_code, world.threads) == (200, [])
    assert (world.store.checkup["state"], world.store.started) == ("done", [_NOW])
    assert response.json()["record"]["compute"] == stored
    assert _leaks(response.text) == []


def test_the_earlier_record_is_given_to_the_initial_compute(world) -> None:
    world.store.record = _old_record()
    world.targets = [_target("gpu")]
    assert world.client.post(_POST, headers=_ADMIN).status_code == 200
    assert world.earlier == [_old_record()]


def test_the_first_check_up_has_no_earlier_record(world) -> None:
    assert world.client.post(_POST, headers=_ADMIN).status_code == 200
    assert world.earlier == [None]


def test_a_round_thread_that_does_not_start_closes_the_round(world) -> None:
    world.targets = [_target("gpu"), _target("old", "unavailable")]
    world.thread_error = RuntimeError(f"can't start new thread for {_SSH_LINE}")
    response = world.client.post(_POST, headers=_ADMIN)
    compute = world.store.record["compute"]
    assert (response.status_code, _code(response)) == (502, "workflows.bad_gateway")
    assert "could not start its compute jobs" in response.text
    assert "svc-login" not in response.text and _leaks(response.text) == []
    assert (len(world.threads), world.store.checkup["state"]) == (1, "done")
    assert (compute["gpu"]["reason"], compute["old"]["reason"]) == ("interrupted", "unavailable")


def test_a_round_that_cannot_be_closed_is_still_refused(world) -> None:
    world.targets = [_target("gpu")]
    world.thread_error = RuntimeError("can't start new thread")
    world.store.fail = {"amend"}
    response = world.client.post(_POST, headers=_ADMIN)
    assert (response.status_code, _code(response)) == (502, "workflows.bad_gateway")
    assert "hunter2" not in response.text
    assert world.store.checkup["state"] == "running"


# ── GET drift (ADR-141 slice 6) ──────────────────────────────────────────


def _declaring_site() -> SimpleNamespace:
    """A site that declares one profile, beside values no body may hold."""
    site = _secret_site()
    site.partition_profiles = {"gpu": SimpleNamespace(arch="x86_64")}
    return site


def _no_drift(world, monkeypatch) -> list:
    """Replace the drift seam and answer the list of its calls."""
    calls: list = []
    monkeypatch.setattr(api, "_drift", _recorder(calls, {"format": 1}))
    return calls


def test_drift_refuses_an_anonymous_caller(world, monkeypatch) -> None:
    calls = _no_drift(world, monkeypatch)
    response = world.client.get(_DRIFT)
    assert (response.status_code, _code(response)) == (401, "scopeidentity.unauthorized")
    assert calls == []


def test_drift_refuses_a_caller_who_is_not_an_admin(world, monkeypatch) -> None:
    calls = _no_drift(world, monkeypatch)
    response = world.client.get(_DRIFT, headers=_USER)
    assert (response.status_code, _code(response)) == (403, "auth.admin_required")
    assert "drift report requires an admin" in response.text
    assert calls == []


@pytest.mark.parametrize(
    "mark",
    [{"x-r4-actor": "agent"}, {"x-umrs-actor": "agent"}, {"x-r4-scope": "tok"}],
)
def test_drift_refuses_an_agent_request_of_an_admin(world, monkeypatch, mark) -> None:
    calls = _no_drift(world, monkeypatch)
    response = world.client.get(_DRIFT, headers={**_ADMIN, **mark})
    assert (response.status_code, _code(response)) == (403, "hpcaccess.person_required")
    assert "check-up" not in response.text
    assert calls == []


def test_drift_asks_the_venue_rule_under_its_own_surface(world, monkeypatch) -> None:
    from umrs.api import admin_auth

    surfaces: list = []
    monkeypatch.setattr(
        admin_auth, "require_venue_admin", lambda _user, surface: surfaces.append(surface)
    )
    assert world.client.get(_DRIFT, headers=_ADMIN).status_code == 200
    assert world.client.post(_POST, headers=_ADMIN).status_code == 200
    assert surfaces == ["http_site_drift", "http_site_checkup"]


def test_a_venue_rule_refuses_the_drift_of_an_admin_without_the_role(world, monkeypatch) -> None:
    from umrs.admin import venue_admin

    calls = _no_drift(world, monkeypatch)
    monkeypatch.setenv(venue_admin.VENUE_ADMIN_ENV, "enforce")
    monkeypatch.setattr(venue_admin, "venue_role", lambda _identity: "user")
    assert world.client.get(_DRIFT, headers=_ADMIN).status_code == 403
    assert calls == []


@pytest.mark.parametrize("broken", ["get", "build", "absent"])
def test_drift_refuses_when_the_store_does_not_answer(world, monkeypatch, broken) -> None:
    calls = _no_drift(world, monkeypatch)
    world.store.fail = {"get"}
    if broken == "build":
        monkeypatch.setattr(api, "_store", _broken_store)
    if broken == "absent":
        monkeypatch.setattr(api, "_store", lambda: None)
    response = world.client.get(_DRIFT, headers=_ADMIN)
    _assert_no_store_refusal(response)
    assert '"never"' not in response.text
    assert calls == []


def test_drift_does_not_read_the_rounds_progress(world) -> None:
    world.store.fail = {"progress"}
    assert world.client.get(_DRIFT, headers=_ADMIN).status_code == 200


def test_drift_without_a_record_says_never_and_compares_nothing(world, monkeypatch) -> None:
    monkeypatch.setattr(api, "_load_site", _declaring_site)
    response = world.client.get(_DRIFT, headers=_ADMIN)
    body = response.json()
    part = body["partitions"][0]
    assert (response.status_code, body["status"], body["declaration"]) == (200, "never", "read")
    assert (part["name"], part["lanes"], part["findings"], part["agreed"]) == (
        "gpu",
        ["profile"],
        [],
        [],
    )
    assert {item["why"] for item in part["unknown"]} == {"no_record"}
    assert "id_ed25519" not in response.text and "svc-secret" not in response.text


_DRIFT_DIGEST = "sha256:" + "0f" * 32


def _drift_record(site: str, survey: dict) -> dict:
    """A stored record whose digest has the shape a real one has: the drift
    report serves no digest of another shape."""
    return {**_build_record(site, survey, dict(_FLAGS), {}), "digest": _DRIFT_DIGEST}


@pytest.mark.parametrize(("stale", "status"), [(False, "measured"), (True, "stale")])
def test_drift_answers_an_admin_with_the_records_status(world, monkeypatch, stale, status) -> None:
    monkeypatch.setattr(api, "_load_site", _declaring_site)
    monkeypatch.setenv(api.MAX_AGE_ENV, "30")
    world.stale = stale
    survey = {**_SURVEY, "dropped_rows": 0}
    world.store.record = _drift_record("front-a", survey)
    body = world.client.get(_DRIFT, headers=_ADMIN).json()
    part = body["partitions"][0]
    assert (body["format"], body["site"], body["status"]) == (1, "front-a", status)
    assert (body["measured_at"], body["digest"]) == ("2026-12-29T00:00:00Z", _DRIFT_DIGEST)
    assert (body["complete_listing"], body["flags_changed"]) == (True, True)
    assert [finding["kind"] for finding in part["findings"]] == ["partition_not_listed"]
    assert world.store.record["digest"] == _DRIFT_DIGEST and world.store.started == []


def test_drift_with_an_unreadable_declaration_says_so(world, monkeypatch) -> None:
    monkeypatch.setattr(api, "_load_site", lambda: None)
    world.store.record = _drift_record("front-a", _SURVEY)
    body = world.client.get(_DRIFT, headers=_ADMIN).json()
    assert (body["declaration"], body["partitions"], body["site"]) == ("unreadable", [], None)
    assert (body["status"], body["digest"]) == ("measured", _DRIFT_DIGEST)


def test_the_drift_seam_calls_the_drift_module(monkeypatch) -> None:
    from umrs.server import site_drift

    calls: list = []
    monkeypatch.setattr(site_drift, "drift_report", _recorder(calls, "report"))
    assert api._drift("site", {"r": 1}, "stale") == "report"
    assert calls == [(("site", {"r": 1}), {"status": "stale"})]


def test_the_capabilities_body_holds_no_drift(world) -> None:
    world.store.record = _old_record()
    assert set(world.client.get(_GET, headers=_ADMIN).json()) == _KEYS


# ── the seams call the server modules as the contract states ─────────────


def _recorder(calls: list, answer: Any) -> Any:
    def call(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return answer

    return call


def test_the_round_seams_call_the_round_module(monkeypatch) -> None:
    calls: list = []
    module = SimpleNamespace(
        round_block=_recorder(calls, "too_soon"),
        new_round_id=lambda: _ROUND,
        initial_progress=_recorder(calls, {"round": _ROUND}),
        start_round_thread=_recorder(calls, "thread"),
    )
    monkeypatch.setitem(sys.modules, "umrs.server.site_checkup_round", module)
    answers = (
        api._round_block({"state": "done"}, 5.0),
        api._initial_progress(["t"], started_by="root", now=7.0),
        api._run_round_thread("executor", "store", ["t"], _ROUND),
    )
    assert answers == ("too_soon", {"round": _ROUND}, "thread")
    assert calls == [
        (({"state": "done"},), {"now": 5.0}),
        ((_ROUND, ["t"]), {"started_by": "root", "started_at": 7.0}),
        (("executor", "store", ["t"], _ROUND), {}),
    ]


def test_the_record_seams_call_the_check_up_module(monkeypatch) -> None:
    from umrs.server import site_checkup

    calls: list = []
    monkeypatch.setattr(api, "_now", lambda: 0.0)
    for name in ("compute_targets", "initial_compute", "build_record", "with_not_measured"):
        monkeypatch.setattr(site_checkup, name, _recorder(calls, name), raising=False)
    answers = (
        api._targets("site", {"partitions": []}),
        api._initial_compute(["t"], None),
        api._record("front-a", {"s": 1}, {"mpi": False}, {"gpu": {}}),
        api._interrupted({"r": 1}, "gpu", "2026-12-29T00:00:00Z"),
    )
    assert answers == ("compute_targets", "initial_compute", "build_record", "with_not_measured")
    assert calls == [
        (("site", {"partitions": []}), {}),
        ((["t"], None), {}),
        (
            ("front-a", {"s": 1}, {"mpi": False}),
            {"measured_at": "1970-01-01T00:00:00Z", "compute": {"gpu": {}}},
        ),
        (({"r": 1}, "gpu", "interrupted"), {"at": "2026-12-29T00:00:00Z"}),
    ]


def test_a_venue_rule_refuses_an_admin_without_the_role(world, monkeypatch) -> None:
    from umrs.admin import venue_admin

    monkeypatch.setenv(venue_admin.VENUE_ADMIN_ENV, "enforce")
    monkeypatch.setattr(venue_admin, "venue_role", lambda _identity: "user")
    response = world.client.post(_POST, headers=_ADMIN)
    assert response.status_code == 403
    assert world.surveyed == [] and world.store.record is None


# ── the real application ─────────────────────────────────────────────────


def test_the_sidecar_app_mounts_the_routes(monkeypatch) -> None:
    from umrs.server import http_sidecar

    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    paths = {route.path for route in _iter_api_routes(http_sidecar._create_app())}
    assert {_GET, _POST, _DRIFT} <= paths
