"""Agent hosts end to end, in process (ADR-098 D-3; SH-H3b, SH-H3c).

Three pieces that were built apart run here against each other: the session
service offers a session, the ``/umrs/hosts`` routes hand it to the agent
loop (``umrs.hosts.agent``), the agent's guard reads the offer, the inline
launch code "starts" the sandbox on a fake podman, and the reports come back
until the session row says so. One FastAPI app serves the owner's routes, the
worker rail and the host routes, as one server does. No network, no
container; keys and tokens are generated per run.

A shape the guard does not take shows as an assignment ended
``host: refused: <rule>`` and a session that failed with those words.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_agent_host_sessions import FLAG, HOST, SID, SITE, _check, _lane, _stop, _view
from test_companion_venue_routes import (  # noqa: F401 — ``harness`` is used by name
    READY_ENV,
    H,
    _start,
    harness,
)
from test_hostd_agent import Clock, FakePodman, Wire
from test_hosts_identity import _enrolled
from test_venue_lifecycle_two_clients import _Worker
from umrs.api.hosts import router as hosts_router
from umrs.hosts import HostRegistry
from umrs.hosts.agent import cli
from umrs.hosts.agent.client import Answer, HostApi, Unreachable
from umrs.hosts.agent.config import AgentConfig, load_private_key
from umrs.hosts.agent.loop import Agent
from umrs.hosts.agent.relay import RelayToken
from umrs.hosts.agent.sandbox import Sandboxes
from umrs.hosts.enroll import issue_enrollment
from umrs.hosts.identity import (
    HOST_TOKEN_HEADER,
    HostKeyStore,
    presented_host,
    sign_host_token,
)
from umrs.hosts.work import HostWork
from umrs.infer_proxy.leases import check_lease

from umrs_r4.venues.agent_sessions import STOP_CAUSES, AgentSessions

pytest.importorskip("cryptography")

CODE = "x-platform-error-code"
BASE = f"/umrs/companion/sessions/{SID}/venue"
IMAGES = frozenset(
    READY_ENV[name]
    for name in (
        "UMRS_VENUE_WORKER_IMAGE",
        "UMRS_VENUE_NGINX_IMAGE",
        "UMRS_VENUE_SQUID_IMAGE",
    )
)


class EndToEnd:
    """One server (owner routes, rail, host routes) and one agent host."""

    def __init__(self, h: Any, tmp: Path, *, images: frozenset[str] = IMAGES) -> None:
        self.h, self.tmp = h, tmp
        self.service = h.service
        self.keys = HostKeyStore(None, venue=SITE)
        self.registry = HostRegistry(None, venue=SITE)
        self.registry.register("local")
        self.work = HostWork(None, registry=self.registry, broker=h.broker)
        self.service.host_registry = self.registry
        self.service.agent = AgentSessions(self.work, self.service.store, h.pool)
        app = h.client.app
        app.include_router(hosts_router)
        app.state.host_key_store = self.keys
        app.state.host_registry = self.registry
        app.state.host_work = self.work
        app.state.host_maintenance = SimpleNamespace(running=True)
        self.wire = Wire(SimpleNamespace(http=h.client))
        self.podman = FakePodman()
        self.clock = Clock()
        self.config = AgentConfig(
            server_url="https://umrs.example",
            site=SITE,
            host_id=HOST,
            key_file=tmp / "host.key",
            allowed_images=images,
            session_dir=tmp / "host-sessions",
            capacity={"cpus": 8, "memory_gb": 32, "max_sessions": 4},
        )
        token_file = tmp / "enroll.token"
        token_file.write_text(issue_enrollment(self.keys, HOST).token + "\n")
        cli.enroll(self.config, str(token_file), transport=self.wire)
        token_file.unlink()
        self.agent = self.new_agent(self.config, self.podman)
        self.step()  # the first heartbeat registers the host

    def new_agent(self, config: AgentConfig, podman: Any) -> Agent:
        """The agent as ``umrs-hostd run`` builds it, on the test's clock."""
        api = HostApi(
            site=config.site,
            host_id=config.host_id,
            private_key=load_private_key(self.config.key_file),
            transport=self.wire,
        )
        boxes = Sandboxes(
            config.host_id,
            podman=podman,
            session_root=config.session_dir,
            relay=RelayToken(api.relay_token),
        )
        return Agent(config, api, boxes, clock=self.clock, rng=lambda: 1.0)

    def step(self, seconds: float = 0.0) -> None:
        self.clock.now += seconds
        self.agent.tick()

    def offered(self, sid: str = SID, **start: Any) -> Any:
        """The owner starts the session and its job offers it to the host."""
        self.h.pool.seed("alice", sid)
        r = _start(self.h, sid, **start)
        assert r.status_code == 200, r.text
        (ref,) = _lane(self)
        assert "assignment_id=asg-" in ref, ref
        return self.work.for_session(sid)

    def running(self, sid: str = SID, **start: Any) -> Any:
        """… and the agent claims, starts and reports it."""
        item = self.offered(sid, **start)
        self.step(5)
        after = self.work.get(item.assignment_id)
        assert (after.state, after.end_reason) == ("running", ""), after.end_reason
        return after

    def lease_token(self, sid: str = SID) -> str:
        """What the worker reads from its secret mount."""
        return self.podman.secrets[f"sess-{sid}-token"]

    def sidecar_token(self, sid: str = SID) -> str:
        """What the sidecar adds to the worker's calls."""
        text = (self.config.session_dir / sid / "host" / "token.conf").read_text()
        return text.split('"')[1]


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "true")


@pytest.fixture
def e2e(harness, tmp_path) -> EndToEnd:  # noqa: F811
    return EndToEnd(harness, tmp_path)


def _worker_run(env: EndToEnd, sid: str = SID) -> tuple[str, ...]:
    (run,) = [c for c in env.podman.ran("run") if f"worker-{sid}" in c]
    return run


def _sent_tokens(env: EndToEnd) -> list[str]:
    """Every host token the agent sent to the server."""
    headers = [sent[1] for sent in env.wire.sent]
    return [h[HOST_TOKEN_HEADER] for h in headers if HOST_TOKEN_HEADER in h]


def _stops(body: bytes) -> list[dict[str, Any]]:
    answer = json.loads(body)
    stops = answer.get("stops") if isinstance(answer, dict) else None
    return list(stops or [])


class TestOfferToRunningToStopped:
    def test_a_session_runs_on_the_agent_host(self, e2e):
        item = e2e.running()
        assert _check(e2e).status == "running"
        view = _view(e2e)
        assert (view["state"], view["placement"]) == ("running", {"host_id": HOST})
        assert view["lease_id"] == item.lease_id
        # Started by the agent's podman, never by the front's.
        assert e2e.h.podman.calls == []
        assert READY_ENV["UMRS_VENUE_WORKER_IMAGE"] in _worker_run(e2e)

    def test_it_stops_on_the_owners_word_once_the_host_confirmed(self, e2e):
        item = e2e.running()
        _check(e2e)
        assert _stop(e2e).status_code == 200
        assert _view(e2e)["state"] == "running"  # an order, not yet a fact
        assert not e2e.h.broker.get_lease(item.lease_id).is_valid
        e2e.step(5)
        ended = e2e.work.get(item.assignment_id)
        assert (ended.state, ended.end_reason) == ("ended", "stopped: owner")
        assert (list(e2e.podman.secrets), _view(e2e)["state"]) == ([], "stopped")
        assert f"worker-{SID}" not in e2e.podman.containers
        assert e2e.h.podman.calls == []

    @pytest.mark.parametrize("cause", STOP_CAUSES)
    def test_every_stop_cause_reaches_the_host_as_one_word(self, e2e, cause):
        item = e2e.running()
        _check(e2e)
        row = e2e.service.store.get(SID)
        e2e.service.agent.request_stop(row, cause=cause, detail="a note that stays here")
        e2e.step(5)
        ended = e2e.work.get(item.assignment_id)
        assert ended.end_reason == f"stopped: {cause}"
        orders = [o for body in e2e.wire.answers for o in _stops(body)]
        assert [o["reason"] for o in orders] == [cause]
        assert b"a note that stays here" not in b"".join(e2e.wire.answers)
        expected = "failed" if cause == "exit" else "stopped"
        assert _view(e2e)["state"] == expected  # settled when it is read

    def test_a_lost_claim_answer_does_not_cost_the_session(self, e2e):
        """Before: the assignment ended ``start_timeout`` and the session failed."""
        item = e2e.offered()

        def lost(_answer: Answer) -> Answer:
            raise Unreachable("network:TimeoutError")

        e2e.wire.forged["claim"] = lost
        e2e.step(5)
        assert e2e.work.get(item.assignment_id).state == "claimed"
        e2e.step(5)
        assert e2e.work.get(item.assignment_id).state == "running"
        assert _check(e2e).status == "running" and _view(e2e)["state"] == "running"
        assert e2e.h.broker.lease_by_plaintext_token(e2e.lease_token()).is_valid

    def test_a_running_session_its_host_fell_silent_on_is_lost_by_name(self, e2e):
        """Before: the row stayed ``running`` while the host heartbeat."""
        item = e2e.running()
        _check(e2e)
        row = e2e.work._backend._rows[item.assignment_id]
        row.reported_at -= timedelta(seconds=e2e.work.report_s + 1)
        assert [a.end_reason for a in e2e.work.expire()] == ["report_timeout"]
        view = _view(e2e)
        assert view["state"] == "host_lost" and "report_timeout" in view["reason"]
        assert not e2e.h.broker.get_lease(item.lease_id).is_valid
        e2e.step(5)  # the host learns it from its next claim
        assert f"worker-{SID}" not in e2e.podman.containers and not e2e.agent.tracked


class TestTheGuardReadsWhatTheServiceSends:
    @pytest.mark.parametrize(
        "sid",
        [
            "sess-1",
            "0f8fad5b-d9cb-469f-a165-70867728950e",
            "20261225_101530_a1b2c3",
            "Chat.2026-12-25_10-15",
        ],
    )
    def test_session_ids_in_use(self, e2e, sid):
        assert e2e.running(sid).state == "running"
        assert f"worker-{sid}" in e2e.podman.containers

    def test_the_longest_allowlist_the_start_route_takes(self, e2e):
        """Before: refused ``env_invalid``. The guard took 64 domains of 253
        characters as a list and refused the one variable (``R4_WEB_ACCESS``)
        the r4 worker is told them in, at 4096 characters."""
        label = "a" * 60
        domains = [f"d{i}.{label}.{label}.{label}.example.org" for i in range(64)]
        item = e2e.running(web_policy="allowlist", web_allow_domains=domains)
        access = dict(item.worker["env"])["R4_WEB_ACCESS"]
        assert len(access) > 4096 and f"R4_WEB_ACCESS={access}" in _worker_run(e2e)
        allow = e2e.config.session_dir / SID / "squid-allow.txt"
        assert allow.read_text().count("\n") == 64

    def test_no_refusal_is_logged_for_a_clean_start(self, e2e, caplog):
        with caplog.at_level(logging.DEBUG):
            e2e.running()
        assert "refused" not in caplog.text

    def test_a_refusal_fails_the_session_by_name_and_never_on_the_front(
        self,
        harness,  # noqa: F811
        tmp_path,
    ):
        strict = IMAGES - {READY_ENV["UMRS_VENUE_WORKER_IMAGE"]}
        env = EndToEnd(harness, tmp_path, images=strict)
        item = env.offered()
        env.step(5)
        assert env.work.get(item.assignment_id).end_reason == "host: refused: image_not_allowed"
        assert _check(env).status == "failed"
        view = _view(env)
        assert view["state"] == "failed" and "refused: image_not_allowed" in view["reason"]
        assert env.podman.ran("run") == [] and env.h.podman.calls == []


class TestTheWorkersLease:
    """The lease is bound to the host; the sidecar proves the host."""

    def test_it_rides_the_rail_with_the_sidecars_token_and_not_without(self, e2e):
        """Before: no host token was presented: ``host_token_required``."""
        e2e.running()
        _check(e2e)
        worker = _Worker(e2e.h.client.app, e2e.lease_token())
        bare = worker.beat()
        assert (bare.status_code, bare.headers[CODE]) == (401, "companionvenue.unauthorized")
        assert "host_token_required" in bare.text
        worker.http.headers[HOST_TOKEN_HEADER] = e2e.sidecar_token()
        assert worker.beat().status_code == 200

    def test_it_passes_the_inference_relay_the_same_way(self, e2e):
        e2e.running()
        lease = e2e.h.broker.lease_by_plaintext_token(e2e.lease_token())
        kw = {"sid": SID, "client_ip": "10.9.9.9", "source_override": None}
        assert check_lease(lease, **kw).reason == "host_token_required"
        host = presented_host({HOST_TOKEN_HEADER: e2e.sidecar_token()}, e2e.keys)
        assert host == HOST and check_lease(lease, host=host, **kw).ok

    def test_a_worker_on_another_host_cannot_use_it(self, e2e):
        e2e.running()
        _check(e2e)
        other = _enrolled(e2e.keys, "hostd-2")  # a real, enrolled host of this site
        theirs = sign_host_token(other, venue=SITE, host_id="hostd-2")
        worker = _Worker(e2e.h.client.app, e2e.lease_token())
        worker.http.headers[HOST_TOKEN_HEADER] = theirs
        refused = worker.beat()
        assert (refused.status_code, refused.headers[CODE]) == (403, "rail.host_mismatch")
        lease = e2e.h.broker.lease_by_plaintext_token(e2e.lease_token())
        host = presented_host({HOST_TOKEN_HEADER: theirs}, e2e.keys)
        verdict = check_lease(lease, sid=SID, client_ip="", source_override=None, host=host)
        assert (host, verdict.reason) == ("hostd-2", "rail.host_mismatch")

    def test_no_secret_in_arguments_or_logs_from_offer_to_stop(self, e2e, caplog):
        with caplog.at_level(logging.DEBUG):
            e2e.running()
            _check(e2e)
            secrets = [e2e.lease_token(), e2e.sidecar_token(), *_sent_tokens(e2e)]
            _stop(e2e)
            e2e.step(5)
        parts = [record.getMessage() for record in caplog.records]
        parts += [" ".join(call) for call in e2e.podman.calls]
        sink = "\n".join(parts)
        # A token's last part (its signature; the whole lease token).
        marks = [secret.rsplit(".", 1)[-1][:24] for secret in secrets]
        assert len(marks) > 4
        assert list(filter(sink.__contains__, marks)) == []
        assert _view(e2e)["state"] == "stopped"


class TestTwoSites:
    def test_a_host_of_another_site_gets_nothing_of_this_one(self, e2e, caplog):
        """The same host name and even the same key, as a host of site-b: its
        tokens name site-b, and this server gives it no session of this site."""
        item = e2e.offered()
        podman = FakePodman()
        config = replace(e2e.config, site="site-b", session_dir=e2e.tmp / "site-b")
        stranger = e2e.new_agent(config, podman)
        with caplog.at_level(logging.ERROR):
            stranger.tick()
        assert "host_token_invalid" in caplog.text
        assert (stranger.tracked, podman.ran("run"), podman.stdin) == ({}, [], [])
        assert e2e.work.get(item.assignment_id).state == "offered"
        e2e.step(5)  # the host of this site takes it
        assert e2e.work.get(item.assignment_id).state == "running"


class TestWhileAStopIsPending:
    def _pending(self, e2e: EndToEnd) -> str:
        e2e.running()
        _check(e2e)
        assert _stop(e2e).status_code == 200
        reason = e2e.service.store.get(SID).reason
        assert reason.startswith("stopping: ")
        return reason

    @pytest.mark.parametrize("verb", ["pause", "resume"])
    def test_pause_and_resume_are_refused_by_name(self, e2e, verb):
        """Before: pause answered 200 and wrote ``paused by user`` over the
        row's ``stopping:`` note."""
        reason = self._pending(e2e)
        r = e2e.h.client.post(f"{BASE}/{verb}", headers=H)
        assert (r.status_code, r.headers[CODE]) == (409, "companionvenue.conflict")
        assert "stop_pending" in r.text and HOST in r.text
        row = e2e.service.store.get(SID)
        assert (row.state, row.reason) == ("running", reason)
        e2e.step(5)
        assert _view(e2e)["state"] == "stopped"

    def test_without_a_stop_they_work_as_on_the_front(self, e2e):
        e2e.running()
        _check(e2e)
        assert e2e.h.client.post(f"{BASE}/pause", headers=H).json()["state"] == "paused"
        assert e2e.h.client.post(f"{BASE}/resume", headers=H).json()["state"] == "running"


class TestSwitchedOff:
    def test_the_host_routes_answer_404_and_the_session_runs_on_the_front(self, e2e, monkeypatch):
        monkeypatch.delenv(FLAG)
        key = load_private_key(e2e.config.key_file)
        token = sign_host_token(key, venue=SITE, host_id=HOST, now=time.time())
        for route in ("claim", "report", "ack-stop", "heartbeat"):
            r = e2e.h.client.post(
                f"/umrs/hosts/{route}", content=b"{}", headers={HOST_TOKEN_HEADER: token}
            )
            assert (r.status_code, r.headers[CODE]) == (404, "hosts.agent_api_disabled")
        e2e.service.agent = None  # what ``build_host_work`` answers with the flag off
        e2e.h.pool.seed("alice", SID)
        assert _start(e2e.h).status_code == 200
        assert e2e.h.jobs.created[0]["spec"]["host_id"] == "local"
