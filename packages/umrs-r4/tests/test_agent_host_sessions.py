"""A session placed on an agent host runs there and nowhere else (SH-H3c).

The routes, the service, the durable backend, the status checker, the broker,
the hosts registry and ``HostWork`` are the product's. The agent host is
played through ``HostWork``'s own host calls (claim, report, ack-stop); the
front's podman is the recording fake of the sibling suites, so "nothing ran
on the front" is "that fake was never called".
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from test_companion_venue_routes import (  # noqa: F401 — ``harness`` is used by name
    H,
    _attempt,
    _start,
    _status,
    harness,
)
from test_hosts_identity import _enrolled
from test_venue_lifecycle_two_clients import _Client, _JournalCursor, _queued, _Worker
from umrs.hosts import HostRegistry
from umrs.hosts.identity import HOST_TOKEN_HEADER, HostKeyStore, sign_host_token
from umrs.hosts.registry import HostRegistryError, _Change
from umrs.hosts.work import HostWork, looks_like_secret

from umrs_r4.api.companion_sessions import router as sessions_router
from umrs_r4.jobs.frontend_session_backend import (
    FrontendSessionBackend,
    FrontendSessionStatusChecker,
)
from umrs_r4.venues.agent_sessions import AgentSessions, build_host_work

SID = "sess-1"
HOST = "hostd-1"
SITE = "rccs"
CODE = "x-platform-error-code"
FLAG = "UMRS_HOST_AGENT_API_ENABLED"
BASE = f"/umrs/companion/sessions/{SID}/venue"
SERVICE = "umrs_r4.venues.frontend_service"
# Joined at run time: the secret scan reads a literal of this shape as real.
STORE_URL = "https://svc#placeholder@store.internal".replace("#", ":")


class _Host:
    """The agent on the host: it pulls, reports and confirms; nothing more."""

    def __init__(self, work: HostWork, host_id: str = HOST) -> None:
        self.work, self.host_id = work, host_id
        self.given: Any = None

    def claim(self) -> Any:
        self.given = self.work.claim(self.host_id)
        return self.given

    def report(self, event: str, reason: str = "") -> Any:
        item = self.given.assignment
        return self.work.report(self.host_id, item.assignment_id, event, reason)

    def start(self) -> Any:
        self.claim()
        return self.report("started")

    def ack(self) -> Any:
        return self.work.ack_stop(self.host_id, self.given.assignment.assignment_id)


def _registry(site: str = SITE) -> HostRegistry:
    registry = HostRegistry(None, venue=site)
    registry.register("local")
    registry.register(HOST, launch_mode="agent")
    return registry


@pytest.fixture
def site(harness):  # noqa: F811
    """One front and one agent host; agent hosts take work."""
    registry = _registry()
    work = HostWork(None, registry=registry, broker=harness.broker, offer_s=60)
    service = harness.service
    service.host_registry = registry
    service.agent = AgentSessions(work, service.store, harness.pool)
    harness.pool.seed("alice", SID)
    return SimpleNamespace(
        h=harness, registry=registry, work=work, host=_Host(work), service=service
    )


def _backend(env) -> FrontendSessionBackend:
    service = env.service
    return FrontendSessionBackend(
        config=service.config,
        provisioner=service.provisioner,
        store=service.store,
        broker=env.h.broker,
        pool=env.h.pool,
        work=env.work,
    )


def _lane(env) -> list[str]:
    """The durable runtime claims every queued session job."""
    out = []
    backend = _backend(env)
    jobs = env.h.jobs
    for job in [j for j in jobs.jobs.values() if j.status.value == "queued"]:
        job.status = _status("running")
        try:
            ref = asyncio.run(backend.submit_job(job, SimpleNamespace(attempt_id="a1")))
        except RuntimeError as exc:
            job.status = _status("failed")
            jobs.attempts[job.job_id] = [_attempt("failed", str(exc))]
            out.append(f"failed: {exc}")
            continue
        jobs.attempts[job.job_id] = [_attempt("running", None, ref)]
        out.append(ref)
    return out


def _check(env, job_id: str = "job-1"):
    """One monitor cycle of the session's durable job."""
    (attempt,) = env.h.jobs.attempts[job_id]
    checker = FrontendSessionStatusChecker(_backend(env))
    return asyncio.run(checker.check_status(attempt, env.h.jobs.jobs[job_id]))


def _view(env, sid: str = SID) -> dict:
    return env.h.client.get(f"/umrs/companion/sessions/{sid}/venue", headers=H).json()


def _stop(env):
    return env.h.client.post(f"{BASE}/stop", headers=H)


def _offered(env) -> Any:
    """A started session whose job offered it to the agent host."""
    assert _start(env.h).status_code == 200
    (ref,) = _lane(env)
    assert "assignment_id=asg-" in ref
    return env.work.for_session(SID)


def _running(env) -> Any:
    _offered(env)
    env.host.start()
    assert _check(env).status == "running"
    return env.work.for_session(SID)


def _lease_valid(env, lease_id: str) -> bool:
    return bool(env.h.broker.get_lease(lease_id).is_valid)


def _pin(env, monkeypatch, host: str = HOST) -> None:
    env.h.pool.table[("alice", SID)]["venue"] = f"cpu:{host}"
    monkeypatch.setattr(f"{SERVICE}.declared_cpu_hosts", lambda: {host})


def _down(env, host: str = HOST) -> None:
    change = _Change(("active", "draining"), "down", "no heartbeat", "")
    assert env.registry._backend.transition(SITE, host, change)


class TestPlacedOnTheHost:
    def test_the_front_starts_no_container(self, site):
        item = _running(site)
        view = _view(site)
        assert (item.host_id, item.state) == (HOST, "running")
        assert (view["state"], view["placement"]) == ("running", {"host_id": HOST})
        assert view["lease_id"] == item.lease_id
        assert site.h.jobs.created[0]["spec"]["host_id"] == HOST
        assert site.h.podman.calls == []

    def test_the_row_records_its_host(self, site):
        _offered(site)
        row = site.service.store.get(SID)
        assert (row.host_id, row.state, row.on_agent_host) == (HOST, "provisioning", True)

    def test_the_host_is_offered_the_inline_sandbox_config(self, site):
        item = _offered(site)
        row = site.service.store.get(SID)
        job = site.h.jobs.jobs["job-1"]
        backend = _backend(site)
        spec = {**job.spec, "plan_run_id": ""}
        cfg = backend.sandbox_config(spec, row.subnet)
        assert item.sandbox["subnet"] == row.subnet == cfg.subnet
        assert item.sandbox["infer_host"] == cfg.infer_host
        assert item.worker["image"] == cfg.worker_image
        assert item.worker["command"] == ["venue", "worker"]
        assert item.job_id == "job-1"

    def test_without_agent_hosts_the_same_start_runs_on_the_front(self, site):
        """Before this slice, and today with the flag off."""
        site.service.agent = None
        assert _start(site.h).status_code == 200
        assert site.h.jobs.created[0]["spec"]["host_id"] == "local"
        site.work = None
        (ref,) = _lane(site)
        assert "lease_id=" in ref
        assert any(f"worker-{SID}" in call for call in site.h.podman.calls)
        assert "placement" not in _view(site)

    def test_the_pin_is_honoured(self, site, monkeypatch):
        _pin(site, monkeypatch)
        site.registry.register("hostd-0", launch_mode="agent")
        assert _start(site.h).status_code == 200
        assert site.h.jobs.created[0]["spec"]["host_id"] == HOST


class TestNeverTheFront:
    def test_an_expired_offer_fails_the_session(self, site):
        _offered(site)
        site.work.offer_s = 0.0
        assert [item.end_reason for item in site.work.expire()] == ["offer_expired"]
        result = _check(site)
        view = _view(site)
        assert result.status == "failed"
        assert view["state"] == "failed" and "offer_expired" in view["reason"]
        assert site.h.podman.calls == []

    def test_a_host_lost_mid_start_ends_host_lost(self, site):
        _offered(site)
        given = site.host.claim()
        _down(site)
        site.work.lose_host(HOST, f"host_lost: host {HOST} is down")
        assert _check(site).status == "failed"
        view = _view(site)
        assert view["state"] == "host_lost" and HOST in view["reason"]
        assert not _lease_valid(site, given.lease.lease_id)
        assert site.h.podman.calls == []

    def test_a_host_with_a_pending_offer_cannot_be_removed(self, site):
        _offered(site)
        site.registry.drain(HOST, "maintenance")
        with pytest.raises(HostRegistryError) as refused:
            site.registry.remove(HOST, work=site.work)
        assert refused.value.code == "hosts.host_busy"
        assert site.host.claim().refusal == "host_draining"
        assert _view(site)["state"] == "provisioning"
        assert site.h.podman.calls == []

    def test_a_host_removed_before_the_offer_fails_the_session(self, site):
        assert _start(site.h).status_code == 200
        site.registry.drain(HOST, "maintenance")
        site.registry.remove(HOST, work=site.work)
        (outcome,) = _lane(site)
        view = _view(site)
        assert outcome.startswith("failed") and "host_unavailable" in outcome
        assert view["state"] == "failed" and "not registered" in view["reason"]
        assert site.work.latest_for_session(SID) is None
        assert site.h.podman.calls == []

    def test_a_start_timeout_fails_the_session(self, site):
        _offered(site)
        site.host.claim()
        site.work.start_s = 0.0
        assert [item.end_reason for item in site.work.expire()] == ["start_timeout"]
        assert _check(site).status == "failed"
        assert "start_timeout" in _view(site)["reason"]
        assert site.h.podman.calls == []

    def test_a_host_that_reports_the_end_fails_the_session(self, site):
        _running(site)
        site.host.report("ended", "worker exited 4")
        assert _check(site).status == "failed"
        view = _view(site)
        assert view["state"] == "failed" and "worker exited 4" in view["reason"]

    def test_a_job_for_a_host_fails_where_agent_hosts_are_off(self, site):
        assert _start(site.h).status_code == 200
        site.work = None
        (outcome,) = _lane(site)
        assert "agent hosts are not enabled" in outcome
        assert _view(site)["state"] == "failed"
        assert site.h.podman.calls == []

    def test_the_drain_never_tears_a_host_session_down_here(self, site):
        _running(site)
        assert site.service._session_teardown_required(SID) is False


class TestPinnedHost:
    @pytest.mark.parametrize("state", ["down", "draining", "removed"])
    def test_a_pinned_host_that_cannot_take_it_is_refused_by_name(self, site, monkeypatch, state):
        _pin(site, monkeypatch)
        if state == "down":
            _down(site)
        else:
            site.registry.drain(HOST, "maintenance")
        if state == "removed":
            site.registry.remove(HOST, work=site.work)
        r = _start(site.h)
        assert r.status_code == 409, r.text
        assert r.headers[CODE] == "companionvenue.host_unavailable"
        assert HOST in r.json()["detail"]
        assert not site.h.jobs.created
        assert site.service.store.get(SID) is None
        assert site.h.podman.calls == []


class TestNoSecretLeavesTheServer:
    def test_the_assignment_carries_references_only(self, site):
        _offered(site)
        given = site.host.claim()
        item = given.assignment
        sent = json.dumps([item.sandbox, item.worker])
        assert not looks_like_secret(item.sandbox)
        assert not looks_like_secret(item.worker)
        assert given.token not in sent
        assert "alice" not in json.dumps(item.worker)
        assert sorted(item.worker) == ["command", "env", "image", "rail_path"]

    def test_a_credential_in_the_config_refuses_the_offer(self, site):
        site.service.config = replace(site.service.config, gateway_host=STORE_URL)
        assert _start(site.h).status_code == 200
        (outcome,) = _lane(site)
        assert "assignment_carries_secret" in outcome
        assert _view(site)["state"] == "failed"
        assert site.work.latest_for_session(SID) is None
        assert site.h.podman.calls == []


class TestOneAssignment:
    def test_two_starts_at_once_make_one_assignment(self, site):
        answers: list[int] = []
        gate = threading.Barrier(2)

        def start() -> None:
            gate.wait()
            answers.append(_start(site.h).status_code)

        threads = [threading.Thread(target=start) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        _lane(site)
        assert sorted(answers) == [200, 409]
        assert len(site.h.jobs.created) == 1
        assert len(site.work.live_on_host(HOST)) == 1

    def test_a_second_job_for_the_session_offers_nothing(self, site):
        first = _offered(site)
        backend = _backend(site)
        job = site.h.jobs.jobs["job-1"]
        other = SimpleNamespace(job_id="job-9", spec=job.spec)
        with pytest.raises(RuntimeError, match="no longer waiting"):
            asyncio.run(backend.submit_job(other, SimpleNamespace(attempt_id="a2")))
        assert [i.assignment_id for i in site.work.live_on_host(HOST)] == [first.assignment_id]
        assert site.service.store.get(SID).state == "provisioning"


class TestStop:
    def test_while_offered_the_offer_is_withdrawn(self, site):
        item = _offered(site)
        r = _stop(site)
        ended = site.work.get(item.assignment_id)
        assert (r.status_code, r.json()["state"]) == (200, "stopped")
        assert ended.end_reason == "withdrawn: owner" and ended.lease_id == ""
        assert site.host.claim().assignment is None
        assert site.h.jobs.cancelled == [("job-1", "stopped by user")]
        assert site.h.podman.calls == []

    @pytest.fixture(params=["claimed", "running"])
    def asked(self, site, request):
        """A stop ordered while the host holds the session."""
        _offered(site)
        site.given = site.host.claim()
        if request.param == "running":
            site.host.report("started")
            _check(site)
        site.answer = _stop(site).json()
        return site

    def test_it_is_not_stopped_before_the_host_confirms(self, asked):
        answer = (asked.answer["state"] != "stopped", asked.answer["reason"])
        stops = [s.assignment_id for s in asked.work.claim(HOST).stops]
        assert answer == (True, "stopping: stopped by user")
        assert not _lease_valid(asked, asked.given.lease.lease_id)
        assert stops == [asked.given.assignment.assignment_id]
        assert (asked.h.jobs.cancelled, _start(asked.h).status_code) == ([], 409)

    def test_it_is_stopped_once_the_host_confirms(self, asked):
        asked.host.ack()
        result = _check(asked).status
        view = _view(asked)
        assert (result, view["state"]) == ("succeeded", "stopped")
        assert (view["reason"], asked.h.podman.calls) == ("stopped by user", [])

    def test_a_second_stop_after_the_confirmation_settles_the_job(self, site):
        _running(site)
        _stop(site)
        site.host.claim()
        site.work.ack_stop(HOST, site.work.for_session(SID).assignment_id)
        again = _stop(site)
        assert again.json()["state"] == "stopped"
        assert _stop(site).json()["state"] == "stopped"

    def test_an_unconfirmed_stop_ends_by_its_timeout(self, site):
        _running(site)
        _stop(site)
        site.work.start_s = 0.0
        site.work.expire()
        view = _view(site)
        assert view["state"] == "stopped" and "stop_timeout" in view["reason"]

    def test_a_stop_before_the_job_ran_offers_nothing(self, site):
        assert _start(site.h).status_code == 200
        assert _stop(site).json()["state"] == "stopped"
        assert site.work.latest_for_session(SID) is None
        assert site.h.podman.calls == []

    def test_a_durable_cancel_orders_the_host_to_stop(self, site):
        item = _running(site)
        _backend(site).on_cancel("job-1")
        assert site.work.get(item.assignment_id).stop_reason == "cancel"
        assert not _lease_valid(site, item.lease_id)
        assert _view(site)["state"] == "running"
        site.host.given = SimpleNamespace(assignment=item)
        site.host.ack()
        assert _view(site)["state"] == "stopped"
        assert site.h.podman.calls == []

    def test_a_cancelled_job_does_not_end_it_before_the_host_confirms(self, site):
        _offered(site)
        site.host.claim()
        _backend(site).on_cancel("job-1")
        site.h.jobs.jobs["job-1"].status = _status("cancelled")
        waiting = _view(site)
        assert (waiting["state"], waiting["reason"]) == ("provisioning", "stopping: cancelled")
        site.host.ack()
        assert _view(site)["state"] == "stopped"

    def test_a_revoked_lease_orders_the_host_to_stop(self, site):
        item = _running(site)
        site.h.broker.revoke_lease(item.lease_id, actor="test")
        assert _check(site).status == "running"
        assert site.work.get(item.assignment_id).stop_reason == "lease_end"
        site.host.given = SimpleNamespace(assignment=item)
        site.host.ack()
        assert _check(site).status == "succeeded"
        assert _view(site)["reason"] == "lease expired or revoked"

    def test_a_restart_after_the_end_gets_a_new_assignment(self, site):
        first = _running(site)
        _stop(site)
        site.host.given = SimpleNamespace(assignment=first)
        site.host.ack()
        assert _start(site.h).status_code == 200
        _lane(site)
        second = site.work.for_session(SID)
        assert second.assignment_id != first.assignment_id
        assert (second.job_id, second.state) == ("job-2", "offered")
        assert _view(site)["state"] == "provisioning"


@pytest.fixture
def journal(site):
    """The session's journal routes, two clients and the host's enrolled key."""
    app = site.h.client.app
    app.include_router(sessions_router)
    conn = site.h.pool.getconn()
    conn.cursor = lambda: _JournalCursor(conn._table, conn._recorded, conn.projects)
    keys = app.state.host_key_store = HostKeyStore(venue=SITE)
    site.key = _enrolled(keys, HOST)
    site.laptop, site.desktop = _Client(app, "laptop"), _Client(app, "desktop")
    return site


def _come_up(env, job_id: str) -> _Worker:
    """The host claims and starts the session; its worker on the rail."""
    _lane(env)
    env.host.start()
    assert _check(env, job_id).status == "running"
    worker = _Worker(env.h.client.app, env.host.given.token)
    token = sign_host_token(env.key, venue=SITE, host_id=HOST)
    worker.http.headers[HOST_TOKEN_HEADER] = token
    return worker


def _end(env, how: str) -> str:
    """The session ends on its host; the state its clients then read."""
    if how == "host_lost":
        _down(env)
        env.work.lose_host(HOST, f"host_lost: host {HOST} is down")
        return env.desktop.state()
    env.laptop.venue("stop")
    env.host.ack()
    return env.desktop.state()


def _run_front(worker: _Worker) -> str:
    """The worker runs the turn at the front of the queue; its text."""
    front = worker.claim().json()["front"]
    assert worker.ack(front).json()["outcome"] == "acked"
    return front["content"]


@pytest.fixture(params=["host_lost", "stopped"])
def ended(journal, request):
    """Two turns queued, the first run and saved; then the session ended on
    its host, one way or the other."""
    env = journal
    assert env.laptop.venue("start").status_code == 200
    env.worker = _come_up(env, "job-1")
    env.laptop.queue("first")
    env.desktop.queue("second")
    base = env.laptop.journal().get("revision", 0)
    assert env.worker.save(["first"], base).status_code == 200
    assert _run_front(env.worker) == "first"
    assert _end(env, request.param) == request.param
    return env


class TestJournal:
    def test_the_ended_session_keeps_its_turns_and_its_queue(self, ended):
        assert ended.worker.claim().status_code == 401
        assert _queued(ended.laptop) == _queued(ended.desktop) == ["second"]
        assert ended.desktop.turns() == [("first", 0)]

    def test_the_restarted_session_runs_what_was_left_once(self, ended):
        ended.registry.register(HOST, launch_mode="agent")
        assert ended.desktop.venue("start").status_code == 200
        again = _come_up(ended, "job-2")
        assert _run_front(again) == "second"
        assert again.claim().json()["front"] is None
        assert ended.laptop.turns() == [("first", 0)]
        assert ended.h.podman.calls == []


class TestOtherSite:
    def test_a_host_of_another_site_is_no_candidate(self, site, monkeypatch):
        """``hostd-9`` is enrolled at site-b only: a site-a session pinned
        to it is refused, and site-b's host is offered nothing."""
        there = _registry("site-b")
        there.register("hostd-9", launch_mode="agent")
        theirs = HostWork(None, registry=there, broker=site.h.broker)
        _pin(site, monkeypatch, "hostd-9")
        r = _start(site.h)
        assert r.headers[CODE] == "companionvenue.host_unavailable"
        assert theirs.claim("hostd-9").assignment is None

    def test_the_same_host_name_at_two_sites_stays_apart(self, site):
        there = _registry("site-b")
        theirs = HostWork(None, registry=there, broker=site.h.broker)
        item = _offered(site)
        assert item.venue == SITE
        assert theirs.claim(HOST).assignment is None
        assert theirs.report(HOST, item.assignment_id, "started").refusal
        assert site.host.claim().assignment.assignment_id == item.assignment_id


class TestWiring:
    def test_off_by_default(self, monkeypatch):
        monkeypatch.delenv(FLAG, raising=False)
        assert build_host_work(object(), None, SITE) is None

    def test_off_without_a_database_or_the_registry(self, monkeypatch):
        monkeypatch.setenv(FLAG, "true")
        assert build_host_work(None, None, SITE) is None
        monkeypatch.setenv("UMRS_HOSTS_ENABLED", "false")
        assert build_host_work(object(), None, SITE) is None

    def test_on_builds_this_sites_work(self, monkeypatch):
        monkeypatch.setenv(FLAG, "true")
        monkeypatch.setenv("UMRS_HOSTS_ENABLED", "true")
        work = build_host_work(object(), None, SITE)
        assert isinstance(work, HostWork) and work.venue == SITE

    def test_the_service_places_on_inline_hosts_only_without_it(self, site):
        site.service.agent = None
        site.registry.drain("local", "maintenance")
        r = _start(site.h)
        assert r.headers[CODE] == "companionvenue.no_host"
