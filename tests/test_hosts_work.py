"""Agent hosts take work: claim, report, stop (ADR-098 D-3..D-6, SH-H3b).

The server offers a sandbox to an agent host; the host pulls it with tokens
it signs for one route and one body, each good for one call. Every attack the
slice names is a test here. Keys are generated per run; the Postgres tests
skip without a scratch database, like the other ``*_pg`` suites.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import pytest
from tests.test_hosts_api import HOST, PROFILE, VENUE, Site, code, raw_json
from tests.test_hosts_identity import _MIGRATIONS, _db_url, _SchemaPool
from umrs.hosts.identity import (
    HOST_TOKEN_HEADER,
    WORK_USES,
    HostKeyStore,
    lease_host_refusal,
    sign_use_token,
)
from umrs.hosts.janitor import HostJanitor, _agent_work
from umrs.hosts.mcp_launch import McpInstanceConfig
from umrs.hosts.placement import (
    AGENT_LAUNCH_MODES,
    HOST_UNAVAILABLE,
    NO_HOST,
    PlacementRefused,
    PlacementRequest,
    place,
)
from umrs.hosts.registry import HostRegistry, HostRegistryError
from umrs.hosts.runtime import INLINE_HOST_ID, SandboxConfig, WorkerSpec
from umrs.hosts.work import (
    HostWork,
    WorkRefused,
    looks_like_secret,
    mcp_document,
    sandbox_document,
    worker_document,
)
from umrs.jobs.secret_broker import SecretBroker

pytest.importorskip("cryptography")

FLAG = "UMRS_HOST_AGENT_API_ENABLED"
OTHER = "hostd-2"
NFT = {**PROFILE, "isolation": {"runtime": "crun", "egress": "nft"}}
# Joined at run time: the secret scan reads a literal of this shape as real.
USER_JWT = ".".join(("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiJhbGljZSJ9", "c2lnbmF0dXJlLXRleHQ"))
WORKER = WorkerSpec(
    image="registry.example/worker@sha256:" + "a" * 64,
    command=("venue", "worker"),
    env=(("R4_VENUE_SESSION_TOKEN_FILE", "/run/secrets/session_token"),),
    rail_path="/umrs/companion/sessions/sess-1/rail/",
)


def sandbox(session_id: str = "sess-1", **over: Any) -> SandboxConfig:
    base: dict[str, Any] = {
        "session_id": session_id,
        "owner": "alice",
        "source_ids": ("src-1",),
        "default_source_id": "src-1",
        "subnet": "172.18.52.0/24",
        "infer_host": "infer.internal",
        "project": "p1",
    }
    return SandboxConfig(**{**base, **over})


class WorkSite(Site):
    """A site's host routes with its assignments and one lease broker."""

    def __init__(self, pool: Any = None, venue: str = VENUE) -> None:
        super().__init__(pool)
        self.venue = venue
        self.keys = self.http.app.state.host_key_store = HostKeyStore(pool, venue=venue)
        self.registry = self.http.app.state.host_registry = HostRegistry(pool, venue=venue)
        self.broker = SecretBroker(db_pool=pool, venue=venue)
        self.work = HostWork(pool, registry=self.registry, broker=self.broker)
        self.http.app.state.host_work = self.work

    def up(self, host_id: str = HOST, profile: Any = PROFILE) -> Any:
        """Enroll a host and send its first heartbeat; its key."""
        key = self.enroll(host_id)
        body = raw_json(profile)
        self.clock += 1
        token = _beat(key, body, host_id, self.venue, self.clock)
        r = self.http.post(
            "/umrs/hosts/heartbeat", content=body, headers={HOST_TOKEN_HEADER: token}
        )
        assert r.status_code == 200, r.text
        return key

    def use_token(self, key: Any, use: str, body: Any, host_id: str = HOST) -> str:
        self.clock += 1
        return sign_use_token(
            key, use, raw_json(body), venue=self.venue, host_id=host_id, now=self.clock
        )

    def post(self, use: str, token: str, body: Any) -> Any:
        return self.http.post(
            f"/umrs/hosts/{use}", content=raw_json(body), headers={HOST_TOKEN_HEADER: token}
        )

    def call(self, key: Any, use: str, body: Any, host_id: str = HOST) -> Any:
        return self.post(use, self.use_token(key, use, body, host_id), body)

    def claim(self, key: Any, host_id: str = HOST) -> Any:
        return self.call(key, "claim", {}, host_id)

    def report(self, key: Any, assignment_id: str, event: str, **more: Any) -> Any:
        body = {"assignment_id": assignment_id, "event": event, **more}
        return self.call(key, "report", body)

    def ack(self, key: Any, assignment_id: str) -> Any:
        return self.call(key, "ack-stop", {"assignment_id": assignment_id})

    def claimed(self, key: Any, session_id: str = "sess-1") -> dict[str, Any]:
        """Offer one sandbox to ``HOST`` and let it claim: the claim answer."""
        self.work.offer(HOST, sandbox(session_id), WORKER)
        answer = self.claim(key)
        assert answer.status_code == 200, answer.text
        return answer.json()["assignment"]


def _beat(key: Any, body: bytes, host_id: str, venue: str, now: int) -> str:
    from umrs.hosts.identity import sign_heartbeat_token

    return sign_heartbeat_token(key, body, venue=venue, host_id=host_id, now=now)


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")


@pytest.fixture()
def site() -> WorkSite:
    return WorkSite()


@pytest.fixture()
def audits(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for module in ("umrs.hosts.work", "umrs.hosts.janitor", "umrs.api.hosts"):
        monkeypatch.setattr(
            f"{module}.audit_venue", lambda event, **kw: rows.append({"event": event, **kw})
        )
    return rows


_WORK_MIGRATIONS = (
    "0085_secret_leases.sql",
    "0124_secret_leases_venue.sql",
    "*_hosts.sql",
    "*_host_identity.sql",
    "*_host_token_marker.sql",
    "*_host_assignments.sql",
)


@pytest.fixture()
def pg_pool():
    url = _db_url()
    if url is None:
        pytest.skip("no CI-shape Postgres")
    import psycopg2

    schema = f"shh3b_{uuid.uuid4().hex[:12]}"
    admin = psycopg2.connect(url)
    with admin.cursor() as cur:
        cur.execute(f"CREATE SCHEMA {schema}")
        cur.execute(f"SET search_path TO {schema}")
        cur.execute("CREATE TABLE companion_venue_sessions (state TEXT)")
        for pattern in _WORK_MIGRATIONS:
            cur.execute(next(_MIGRATIONS.glob(pattern)).read_text())
    admin.commit()
    yield _SchemaPool(url, schema)
    with admin.cursor() as cur:
        cur.execute(f"DROP SCHEMA {schema} CASCADE")
    admin.commit()
    admin.close()


def _valid(broker: SecretBroker, given: dict[str, Any]) -> bool:
    """Is the lease of a claimed assignment still good?"""
    return bool(broker.lease_by_plaintext_token(given["lease"]["token"]).is_valid)


def _together(call: Any, items: list[Any]) -> list[Any]:
    with ThreadPoolExecutor(len(items)) as workers:
        return list(workers.map(call, items))


# ── off by default ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("use", WORK_USES)
def test_work_routes_are_404_unless_enabled(site, monkeypatch, use):
    monkeypatch.delenv(FLAG)
    assert code(site.http.post(f"/umrs/hosts/{use}")) == (404, "hosts.agent_api_disabled")


def test_the_janitor_reads_no_assignment_unless_enabled(monkeypatch):
    registry = HostRegistry(venue=VENUE)
    monkeypatch.delenv(FLAG)
    assert _agent_work(None, registry, SecretBroker()) is None
    monkeypatch.setenv(FLAG, "true")
    assert isinstance(_agent_work(None, registry, SecretBroker()), HostWork)


# ── the happy path and the assignment's states ──────────────────────────────


ANSWER_KEYS = {
    "assignment",
    "stops",
    "live",
    "poll_seconds",
    "heartbeat_seconds",
    "down_after_seconds",
}
ASSIGNMENT_KEYS = {"assignment_id", "session_id", "role", "sandbox", "worker", "lease"}
LEASE_KEYS = {"lease_id", "token", "expires_at", "max_lifetime_at"}


def test_a_claim_hands_out_one_sandbox_and_no_other_once_it_started(site):
    key = site.up()
    assert site.claim(key).json()["assignment"] is None
    assert site.work.offer(HOST, sandbox(), WORKER, job_id="job-1").state == "offered"
    answer = site.claim(key).json()
    given = answer["assignment"]
    assert (set(answer), set(given), set(given["lease"])) == (
        ANSWER_KEYS,
        ASSIGNMENT_KEYS,
        LEASE_KEYS,
    )
    assert given["sandbox"] == sandbox_document(sandbox())
    assert given["worker"] == worker_document(WORKER)
    site.report(key, given["assignment_id"], "started")
    assert site.claim(key).json()["assignment"] is None  # nothing else is offered


def _assert_mcp_document(assignment: Any, cfg: McpInstanceConfig) -> None:
    assert (assignment.role, assignment.job_id, assignment.session_id) == (
        "mcp",
        "job-mcp-1",
        "job-mcp-1",
    )
    assert assignment.sandbox == {}
    assert assignment.worker == mcp_document(cfg)
    assert "credential-value" not in json.dumps(assignment.worker)
    assert set(assignment.worker) == {field.name for field in fields(McpInstanceConfig)}


def test_mcp_claim_uses_mcp_scoped_lease(site):
    site.up("host-a")
    site.registry.register("host-a", launch_mode="agent", roles=("mcp",))
    other_key = site.up("host-b")
    site.registry.register("host-b", launch_mode="agent", roles=("mcp",))
    cfg = McpInstanceConfig(
        instance_id="job-mcp-1",
        attempt_id="attempt-1",
        server_name="docs",
        image="registry.example/mcp@sha256:" + "b" * 64,
        egress=("api.example.org",),
        readonly_mounts=("/data/manuals",),
        proxy_image="registry.example/proxy@sha256:" + "c" * 64,
        credentials=("API_KEY", "API_SECRET"),
    )
    offered = site.work.offer_mcp("host-a", cfg, job_id=cfg.instance_id)
    _assert_mcp_document(offered, cfg)

    claim = site.work.claim("host-a")
    assert claim.refusal == ""
    assert claim.assignment is not None
    assert (claim.lease.scope, claim.lease.job_id, claim.lease.host_id) == (
        "mcp",
        "job-mcp-1",
        "host-a",
    )
    _assert_mcp_document(claim.assignment, cfg)
    assert site.work.claim("host-b").assignment is None
    assert site.claim(other_key, "host-b").json()["assignment"] is None


def _check_mcp_assignment_lookup(site: WorkSite) -> None:
    site.up(HOST)
    site.registry.register(HOST, launch_mode="agent", roles=("session", "mcp"))
    cfg = McpInstanceConfig(
        instance_id="job-mcp-lookup",
        attempt_id="attempt-1",
        server_name="docs",
        image="registry.example/mcp@sha256:" + "b" * 64,
        proxy_image="registry.example/proxy@sha256:" + "c" * 64,
    )
    offered = site.work.offer_mcp(
        HOST, cfg, job_id=cfg.instance_id, project="project-a"
    )
    assert offered.project == "project-a"
    found = site.work.mcp_assignment(cfg.instance_id, "project-a", HOST)
    assert found == offered
    assert found.state == "offered"

    for job_id, project, host_id in (
        ("job-unknown", "project-a", HOST),
        (cfg.instance_id, "project-b", HOST),
        (cfg.instance_id, "project-a", OTHER),
    ):
        assert site.work.mcp_assignment(job_id, project, host_id) is None
    with patch.object(site.work, "venue", "site-b"):
        assert site.work.mcp_assignment(cfg.instance_id, "project-a", HOST) is None

    session = site.work.offer(
        HOST,
        sandbox("sess-session", project="project-a"),
        WORKER,
        job_id="job-session",
    )
    assert site.work.mcp_assignment(session.job_id, session.project, HOST) is None
    assert site.work.get(offered.assignment_id) == offered


def test_mcp_assignment_lookup_is_scoped_to_job_and_project(site):
    _check_mcp_assignment_lookup(site)


def test_the_lease_is_the_workers_and_bound_to_the_claiming_host(site):
    given = site.claimed(site.up())
    lease = site.broker.lease_by_plaintext_token(given["lease"]["token"])
    assert (lease.host_id, lease.session_id, lease.owner_id) == (HOST, "sess-1", "alice")
    assert (lease.scope, lease.source_ids, lease.project) == ("inference", ("src-1",), "p1")
    assert lease_host_refusal(lease, "") == "host_token_required"
    assert lease_host_refusal(lease, OTHER) == "rail.host_mismatch"


def _state(answer: Any) -> tuple[str, bool]:
    body = answer.json()
    return body["state"], body["stop_requested"]


def test_started_then_a_stop_order_then_its_confirmation(site):
    key = site.up()
    given = site.claimed(key)
    aid = given["assignment_id"]
    assert _state(site.report(key, aid, "started")) == ("running", False)
    assert _state(site.report(key, aid, "heartbeat")) == ("running", False)

    assert site.work.request_stop("sess-1", "stopped by user").state == "stopping"
    assert not _valid(site.broker, given)  # cut off at once
    assert _state(site.report(key, aid, "heartbeat")) == ("stopping", True)
    order = {"assignment_id": aid, "session_id": "sess-1", "reason": "stopped by user"}
    assert site.claim(key).json()["stops"] == [order]


def test_a_confirmed_stop_ends_the_assignment(site):
    key = site.up()
    aid = site.claimed(key)["assignment_id"]
    site.work.request_stop("sess-1", "stopped by user")
    done = site.ack(key, aid).json()
    assert (done["state"], done["end_reason"]) == ("ended", "stopped: stopped by user")
    assert site.ack(key, aid).json() == done  # a lost answer may be asked again
    assert site.claim(key).json()["stops"] == []


def test_offer_lease_and_end_are_audited_without_a_token(site, audits):
    key = site.up()
    given = site.claimed(key)
    site.report(key, given["assignment_id"], "ended")
    events = [a["event"] for a in audits]
    assert events == ["host.enrolled", "host.offer", "lease.issue", "host.assignment_ended"]
    assert given["lease"]["token"] not in repr(audits)


def test_a_host_ends_its_own_sandbox(site):
    key = site.up()
    aid = site.claimed(key)["assignment_id"]
    ended = site.report(key, aid, "ended", reason="worker exited (4)").json()
    assert (ended["state"], ended["end_reason"]) == ("ended", "host: worker exited (4)")
    assert site.report(key, aid, "started").json() == ended  # ended is final
    assert site.work.for_session("sess-1") is None
    assert not site.broker.get_lease(site.work.get(aid).lease_id).is_valid


def test_refused_reports_and_confirmations(site):
    key = site.up()
    never = site.work.offer(HOST, sandbox(), WORKER).assignment_id
    assert code(site.report(key, never, "started")) == (409, "hosts.assignment_conflict")
    assert code(site.ack(key, never)) == (409, "hosts.stop_not_requested")
    unknown = "asg-" + "0" * 32
    assert code(site.report(key, unknown, "heartbeat")) == (404, "hosts.assignment_not_found")
    assert code(site.ack(key, unknown)) == (404, "hosts.assignment_not_found")


def test_an_unclaimed_offer_is_withdrawn_by_a_stop(site):
    key = site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    gone = site.work.request_stop("sess-1", "cancelled")
    assert (gone.state, gone.end_reason) == ("ended", "withdrawn: cancelled")
    answer = site.claim(key).json()
    assert (answer["assignment"], answer["stops"]) == (None, [])
    assert site.work.request_stop("sess-1") is None


def _latest_after_two_starts(site: WorkSite) -> None:
    """A caller that follows a session reads its newest assignment, ended or
    not, and never another session's."""
    site.up()
    site.work.offer(HOST, sandbox(), WORKER, job_id="job-1")
    site.work.request_stop("sess-1", "stopped by user")
    assert site.work.for_session("sess-1") is None
    ended = site.work.latest_for_session("sess-1")
    assert (ended.job_id, ended.end_reason) == ("job-1", "withdrawn: stopped by user")
    second = site.work.offer(HOST, sandbox(), WORKER, job_id="job-2")
    latest = site.work.latest_for_session("sess-1")
    assert (latest.assignment_id, latest.state) == (second.assignment_id, "offered")
    assert site.work.latest_for_session("sess-2") is None


def test_the_latest_assignment_of_a_session_outlives_its_end(site):
    _latest_after_two_starts(site)


def test_pg_the_latest_assignment_of_a_session_outlives_its_end(pg_pool):
    _latest_after_two_starts(WorkSite(pg_pool))
    other = WorkSite(pg_pool, venue="site-b")
    assert other.work.latest_for_session("sess-1") is None


def test_pg_mcp_assignment_lookup_is_scoped_to_job_and_project(pg_pool):
    _check_mcp_assignment_lookup(WorkSite(pg_pool))


def test_a_session_has_one_live_assignment(site):
    site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    with pytest.raises(WorkRefused) as exc:
        site.work.offer(HOST, sandbox(), WORKER)
    assert exc.value.code == "session_assigned"


@pytest.mark.parametrize(
    "body",
    [
        {"assignment_id": "asg-1", "event": "started"},
        {"assignment_id": "asg-" + "0" * 32, "event": "paused"},
        {"assignment_id": "asg-" + "0" * 32, "event": "ended", "reason": "a\nb"},
        {"assignment_id": "asg-" + "0" * 32, "event": "ended", "reason": "x" * 201},
        {"assignment_id": "asg-" + "0" * 32, "event": "ended", "host_id": OTHER},
    ],
)
def test_bad_report_body_is_400_and_spends_nothing(site, body):
    key = site.up()
    token = site.use_token(key, "report", body)
    assert code(site.post("report", token, body)) == (400, "hosts.bad_request")
    assert code(site.post("report", token, body)) == (400, "hosts.bad_request")


# ── attacks: tokens ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("use", WORK_USES)
def test_a_work_token_is_spent_once(site, use):
    key = site.up()
    aid = site.claimed(key)["assignment_id"]
    body = {} if use == "claim" else {"assignment_id": aid}
    body = {**body, "event": "heartbeat"} if use == "report" else body
    token = site.use_token(key, use, body)
    first = site.post(use, token, body)
    assert first.status_code in (200, 409), first.text
    assert code(site.post(use, token, body)) == (401, "hosts.host_token_replayed")


def test_a_refused_call_still_spends_its_token(site):
    """A claim refused while draining cannot be replayed after the undrain."""
    key = site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    site.registry.drain(HOST, "disk")
    token = site.use_token(key, "claim", {})
    assert code(site.post("claim", token, {})) == (409, "hosts.host_draining")
    site.registry.undrain(HOST)
    assert code(site.post("claim", token, {})) == (401, "hosts.host_token_replayed")
    assert site.work.for_session("sess-1").state == "offered"


def _crossing_tokens(site: WorkSite, key: Any, route: str, body: Any) -> list[str]:
    """A token of every other use, signed for the body ``route`` is sent."""
    others = [site.use_token(key, use, body) for use in WORK_USES if use != route]
    return [*others, site.token(key), site.beat_token(key, body)]


@pytest.mark.parametrize("route", WORK_USES)
def test_a_token_opens_only_its_own_route(site, route):
    """A claim token replayed as a report, and every other crossing."""
    key = site.up()
    aid = site.claimed(key)["assignment_id"]
    bodies = {
        "claim": {},
        "report": {"assignment_id": aid, "event": "ended"},
        "ack-stop": {"assignment_id": aid},
    }
    answers = [
        code(site.post(route, token, bodies[route]))
        for token in _crossing_tokens(site, key, route, bodies[route])
    ]
    assert answers == [(401, "hosts.host_token_invalid")] * 4
    assert site.work.get(aid).state == "claimed"


@pytest.mark.parametrize("use", WORK_USES)
def test_a_work_token_is_no_heartbeat_and_no_general_token(site, use):
    key = site.up()
    token = site.use_token(key, use, PROFILE)
    assert code(site.send(token)) == (401, "hosts.host_token_invalid")
    assert code(site.own_state(token)) == (401, "hosts.host_token_invalid")


def test_a_work_token_is_for_one_body(site):
    key = site.up()
    first = site.claimed(key, "sess-1")["assignment_id"]
    site.report(key, first, "started")
    second = site.claimed(key, "sess-2")["assignment_id"]
    assert second != first
    signed = {"assignment_id": first, "event": "heartbeat"}
    token = site.use_token(key, "report", signed)
    for sent in (
        {"assignment_id": second, "event": "heartbeat"},
        {"assignment_id": first, "event": "ended"},
        {**signed, "reason": ""},
    ):
        assert code(site.post("report", token, sent)) == (401, "hosts.host_token_invalid")
    spaced = json.dumps(signed, indent=1).encode()
    r = site.http.post("/umrs/hosts/report", content=spaced, headers={HOST_TOKEN_HEADER: token})
    assert code(r) == (401, "hosts.host_token_invalid")
    assert site.post("report", token, signed).status_code == 200
    assert site.work.get(second).reported_at is None


def test_replay_across_hosts(site):
    """Another host's key, another host's name, another site: all refused."""
    key, other = site.up(), site.up(OTHER)
    aid = site.claimed(key)["assignment_id"]
    body = {"assignment_id": aid, "event": "ended"}
    forged = site.use_token(other, "report", body, host_id=HOST)
    assert code(site.post("report", forged, body)) == (401, "hosts.host_token_invalid")
    site.clock += 1
    elsewhere = sign_use_token(
        key, "report", raw_json(body), venue="site-b", host_id=HOST, now=site.clock
    )
    assert code(site.post("report", elsewhere, body)) == (401, "hosts.host_token_invalid")
    assert code(site.call(other, "report", body, OTHER)) == (404, "hosts.assignment_not_found")
    assert code(site.ack(other, aid)) == (401, "hosts.host_token_invalid")  # HOST's name
    assert site.work.get(aid).state == "claimed"


def test_a_host_cannot_report_on_a_session_placed_elsewhere(site):
    key, other = site.up(), site.up(OTHER)
    aid = site.claimed(key)["assignment_id"]
    site.work.request_stop("sess-1")
    for use, body in (
        ("report", {"assignment_id": aid, "event": "ended", "reason": "mine now"}),
        ("ack-stop", {"assignment_id": aid}),
    ):
        answer = site.call(other, use, body, OTHER)
        assert code(answer) == (404, "hosts.assignment_not_found")
        unknown = {**body, "assignment_id": "asg-" + "f" * 32}
        assert site.call(other, use, unknown, OTHER).json() == answer.json()
    assert site.claim(other, OTHER).json()["stops"] == []
    assert site.work.get(aid).state == "stopping"


def test_a_token_verified_before_the_unenroll_opens_nothing(site):
    """The key is checked again in the transaction that spends the token."""
    key = site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    verify = site.keys.public_key

    def unenrolled_after(host_id: str) -> Any:
        found = verify(host_id)
        site.keys.unenroll(host_id)
        return found

    with patch.object(site.keys, "public_key", unenrolled_after):
        assert code(site.claim(key)) == (401, "hosts.host_unenrolled")
    assert site.work.for_session("sess-1").state == "offered"


def test_a_token_of_the_old_key_opens_nothing_after_a_rekey(site):
    old = site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    verify = site.keys.public_key

    def rekeyed_after(host_id: str) -> Any:
        found = verify(host_id)
        site.enroll(rekey=True)
        return found

    with patch.object(site.keys, "public_key", rekeyed_after):
        assert code(site.claim(old)) == (401, "hosts.host_unenrolled")
    assert site.work.for_session("sess-1").state == "offered"


# ── attacks: who may claim ──────────────────────────────────────────────────


def test_a_drained_down_or_removed_host_claims_nothing(site):
    key = site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    site.registry.drain(HOST, "disk")
    assert code(site.claim(key)) == (409, "hosts.host_draining")
    site.registry.undrain(HOST)
    site.registry._backend._rows[(VENUE, HOST)].state = "down"
    assert code(site.claim(key)) == (409, "hosts.host_down")
    assert site.work.for_session("sess-1").state == "offered"
    site.work.request_stop("sess-1")
    site.registry.remove(HOST, keys=site.keys, work=site.work)
    assert code(site.claim(key)) == (401, "hosts.host_unenrolled")


def test_an_enrolled_host_without_a_heartbeat_claims_nothing(site):
    key = site.enroll()
    assert code(site.claim(key)) == (404, "hosts.not_registered")


@pytest.mark.parametrize(
    "make,why",
    [
        (lambda _s: None, "not registered"),
        (lambda s: s.registry.drain(s.up() and HOST), "draining"),
        (lambda s: s.registry.register(HOST, launch_mode="inline"), "not an agent host"),
        (lambda s: s.registry.register(HOST, launch_mode="agent", roles=("mcp",)), "no session"),
    ],
)
def test_an_offer_goes_to_an_active_agent_host_or_nowhere(site, make, why):
    """What placement saw is read again under the host's lock: no fallback."""
    make(site)
    with pytest.raises(WorkRefused) as exc:
        site.work.offer(HOST, sandbox(), WORKER)
    assert exc.value.code == "host_unavailable" and why in str(exc.value)
    assert site.work.for_session("sess-1") is None


# ── attacks: what an assignment carries ─────────────────────────────────────


@pytest.mark.parametrize(
    "secret",
    [
        USER_JWT,
        "Bearer abcdef123456",
        "AKIA" + "ABCDEFGHIJKLMNOP",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "https://alice:hunter2@store.internal/bucket",
        "umrs-enroll-abc",
    ],
)
def test_an_offer_with_a_credential_in_it_is_refused(site, secret):
    site.up()
    spoiled = WorkerSpec(image=WORKER.image, env=(("R4_TOKEN", secret),))
    for cfg, worker in ((sandbox(), spoiled), (sandbox(gateway_host=secret), WORKER)):
        with pytest.raises(WorkRefused) as exc:
            site.work.offer(HOST, cfg, worker)
        assert exc.value.code == "assignment_carries_secret"
    assert site.work.for_session("sess-1") is None


def test_references_are_not_taken_for_credentials():
    assert not looks_like_secret(sandbox_document(sandbox()))
    assert not looks_like_secret(worker_document(WORKER))


def test_the_claim_answer_has_one_secret_and_it_is_logged_nowhere(site, audits, caplog):
    key = site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    headers = {"authorization": f"Bearer {USER_JWT}", "x-user-id": "alice"}
    token = site.use_token(key, "claim", {})
    with caplog.at_level(logging.DEBUG):
        r = site.http.post(
            "/umrs/hosts/claim",
            content=b"{}",
            headers={**headers, HOST_TOKEN_HEADER: token},
        )
    given = r.json()["assignment"]
    lease_token = given.pop("lease")["token"]
    assert site.broker.lease_by_plaintext_token(lease_token).is_valid
    assert not looks_like_secret(given) and lease_token not in json.dumps(given)
    logged = "\n".join(record.getMessage() for record in caplog.records)
    stored = site.work.get(given["assignment_id"])
    for sink in (logged, repr(audits), repr(stored), repr(site.work.claim(HOST))):
        assert lease_token not in sink and token not in sink and USER_JWT not in sink


# ── placement ───────────────────────────────────────────────────────────────


def _hosts(site: WorkSite, profile: Any = PROFILE) -> list[Any]:
    site.registry.register(INLINE_HOST_ID)
    site.up(profile=profile)
    return site.registry.hosts()


def test_placement_chooses_an_agent_host_only_for_a_caller_that_offers_work(site):
    hosts = _hosts(site)
    busy = {INLINE_HOST_ID: 50}
    assert place(hosts, PlacementRequest(), busy).host_id == INLINE_HOST_ID
    agent = PlacementRequest(launch_modes=AGENT_LAUNCH_MODES)
    assert place(hosts, agent, busy).host_id == HOST
    pinned = PlacementRequest(pin=HOST, declared=frozenset({HOST}), launch_modes=AGENT_LAUNCH_MODES)
    assert place(hosts, pinned, {HOST: 3}).host_id == HOST


@pytest.mark.parametrize("state", ["draining", "down", "unregistered"])
def test_a_pinned_agent_host_that_is_not_up_never_falls_back_to_the_front(site, state):
    _hosts(site)
    if state == "unregistered":
        site.registry.drain(HOST)
        site.registry.remove(HOST)
    else:
        site.registry._backend._rows[(VENUE, HOST)].state = state
    pinned = PlacementRequest(pin=HOST, declared=frozenset({HOST}), launch_modes=AGENT_LAUNCH_MODES)
    with pytest.raises(PlacementRefused) as exc:
        place(site.registry.hosts(), pinned)
    assert (exc.value.code, exc.value.detail["reason"]) == (HOST_UNAVAILABLE, state)


def test_an_agent_host_meets_the_sensitive_floor_by_nft_only(site):
    tier = {**PROFILE, "isolation": {"runtime": "runsc", "egress": "squid-only"}}
    _hosts(site, tier)
    site.registry._backend._rows[(VENUE, HOST)].isolation["tier"] = "sensitive"
    sensitive = PlacementRequest(sensitive=True, launch_modes=AGENT_LAUNCH_MODES)
    with pytest.raises(PlacementRefused) as exc:
        place(site.registry.hosts(), sensitive)
    assert (exc.value.code, exc.value.detail["refused"]) == (NO_HOST, {"isolation": 2})
    site.beat(site.enroll(rekey=True), NFT)
    assert place(site.registry.hosts(), sensitive).host_id == HOST


def test_an_agent_host_without_the_role_or_room_is_not_chosen(site):
    _hosts(site)
    agent = PlacementRequest(launch_modes=AGENT_LAUNCH_MODES, role="mcp")
    with pytest.raises(PlacementRefused) as exc:
        place(site.registry.hosts(), agent)
    assert exc.value.detail["refused"] == {"role": 2}
    full = PlacementRequest(pin=HOST, declared=frozenset({HOST}), launch_modes=AGENT_LAUNCH_MODES)
    with pytest.raises(PlacementRefused) as exc:
        place(site.registry.hosts(), full, {HOST: 4})
    assert exc.value.detail["reason"] == "resources"


# ── a silent host ───────────────────────────────────────────────────────────


def _janitor(site: WorkSite) -> HostJanitor:
    return HostJanitor(site.registry, broker=site.broker, down_after_s=90, work=site.work)


def _silent(site: WorkSite) -> None:
    site.registry._backend._rows[(VENUE, HOST)].last_heartbeat_at -= timedelta(seconds=91)


def test_a_killed_agent_ends_in_host_lost_within_one_sweep(site):
    key = site.up()
    running = site.claimed(key, "sess-1")
    site.report(key, running["assignment_id"], "started")
    claimed = site.claimed(key, "sess-2")
    offered = site.work.offer(HOST, sandbox("sess-3"), WORKER)
    janitor = _janitor(site)
    assert janitor.sweep().assignments_lost == []

    _silent(site)
    report = janitor.sweep()
    lost = sorted([running["assignment_id"], claimed["assignment_id"], offered.assignment_id])
    assert (report.down, sorted(report.assignments_lost)) == ([HOST], lost)
    ends = {(site.work.get(a).state, site.work.get(a).end_reason) for a in lost}
    assert ends == {("ended", f"host_lost: host {HOST} is down")}
    assert [_valid(site.broker, given) for given in (running, claimed)] == [False, False]
    assert janitor.sweep().assignments_lost == []


def test_a_host_that_comes_back_is_told_to_tear_down_and_gets_nothing_old(site):
    key = site.up()
    aid = site.claimed(key)["assignment_id"]
    site.report(key, aid, "started")
    _silent(site)
    _janitor(site).sweep()
    assert site.beat(key).json()["state"] == "active"
    assert _state(site.report(key, aid, "heartbeat")) == ("ended", True)
    assert site.claim(key).json()["assignment"] is None


def test_offers_claims_and_stops_that_outlive_their_time_end_by_name(site):
    key = site.up()
    stopping = site.claimed(key, "sess-1")
    site.work.request_stop("sess-1")
    claimed = site.claimed(key, "sess-2")
    offered = site.work.offer(HOST, sandbox("sess-3"), WORKER)
    janitor = _janitor(site)
    assert janitor.sweep().assignments_expired == []
    old = timedelta(seconds=site.work.start_s + 1)
    for row in site.work._backend._rows.values():
        row.offered_at -= old
        row.claimed_at = row.claimed_at and row.claimed_at - old
        row.stop_requested_at = row.stop_requested_at and row.stop_requested_at - old
    assert len(janitor.sweep().assignments_expired) == 3
    reasons = {
        offered.assignment_id: "offer_expired",
        claimed["assignment_id"]: "start_timeout",
        stopping["assignment_id"]: "stop_timeout",
    }
    assert {a: site.work.get(a).end_reason for a in reasons} == reasons
    assert not _valid(site.broker, claimed)


# ── removing a host ─────────────────────────────────────────────────────────


def test_remove_forgets_the_key_with_the_row(site):
    key = site.up()
    site.registry.drain(HOST)
    site.registry.remove(HOST, keys=site.keys)
    assert site.keys.public_key(HOST) is None
    assert code(site.beat(key)) == (401, "hosts.host_unenrolled")
    assert site.registry.get(HOST) is None


def test_remove_refuses_a_host_that_still_has_work(site):
    key = site.up()
    site.claimed(key)
    site.registry.drain(HOST)
    with pytest.raises(HostRegistryError) as exc:
        site.registry.remove(HOST, keys=site.keys, work=site.work)
    assert exc.value.code == "hosts.host_busy"
    assert site.keys.public_key(HOST) is not None and site.registry.get(HOST) is not None


# ── Postgres ────────────────────────────────────────────────────────────────


def test_pg_migration_is_idempotent(pg_pool):
    sql = next(_MIGRATIONS.glob("*_host_assignments.sql")).read_text()
    conn = pg_pool.getconn()
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    pg_pool.putconn(conn)


def test_pg_claim_report_stop_ack(pg_pool):
    site = WorkSite(pg_pool)
    key = site.up()
    given = site.claimed(key)
    aid = given["assignment_id"]
    lease = SecretBroker(db_pool=pg_pool, venue=VENUE).lease_by_plaintext_token(
        given["lease"]["token"]
    )
    assert (lease.host_id, lease.session_id) == (HOST, "sess-1")
    assert site.report(key, aid, "started").json()["state"] == "running"
    stored = site.work.get(aid)
    assert stored.started_at is not None and stored.sandbox == sandbox_document(sandbox())
    site.work.request_stop("sess-1", "stopped by user")
    assert site.claim(key).json()["stops"][0]["assignment_id"] == aid
    assert site.ack(key, aid).json()["end_reason"] == "stopped: stopped by user"
    assert site.work.for_session("sess-1") is None
    again = site.work.offer(HOST, sandbox(), WORKER)  # the session may start again
    assert again.offered_at is not None


def _statuses(answers: list[Any]) -> list[int]:
    return [r.status_code for r in answers]


def _states(site: WorkSite) -> list[str]:
    return [a.state for a in site.work.live_on_host(HOST)]


def _handed(answers: list[Any]) -> tuple[set[str], set[str], set[str]]:
    """(assignment ids, lease ids, lease tokens) of the answers that hold one."""
    held = list(filter(None, (r.json()["assignment"] for r in answers)))
    return (
        {given["assignment_id"] for given in held},
        {given["lease"]["lease_id"] for given in held},
        {given["lease"]["token"] for given in held},
    )


def test_pg_two_claims_at_once_get_one_assignment(pg_pool):
    site = WorkSite(pg_pool)
    key = site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    tokens = [site.use_token(key, "claim", {}) for _ in range(8)]
    answers = _together(lambda t: site.post("claim", t, {}), tokens)
    assert _statuses(answers) == [200] * 8
    # One assignment and one lease, whichever answers carry it: a claim
    # repeated before the start is reported gets the same one again, and
    # only the token of the last answer opens anything.
    ids, leases, tokens = _handed(answers)
    assert (len(ids), len(leases)) == (1, 1)
    broker = SecretBroker(db_pool=pg_pool, venue=VENUE)
    known = list(filter(None, map(broker.lease_by_plaintext_token, tokens)))
    assert len(known) == 1
    assert _states(site) == ["claimed"]
    conn = pg_pool.getconn()
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM secret_leases WHERE session_id = 'sess-1'")
        assert cur.fetchone()[0] == 1
    pg_pool.putconn(conn)


def test_pg_one_token_makes_one_of_many_claims(pg_pool):
    site = WorkSite(pg_pool)
    key = site.up()
    for n in range(3):
        site.work.offer(HOST, sandbox(f"sess-{n}"), WORKER)
    token = site.use_token(key, "claim", {})
    answers = _together(lambda t: site.post("claim", t, {}), [token] * 8)
    assert sorted(r.status_code for r in answers) == [200] + [401] * 7
    assert len(site.work.live_on_host(HOST)) == 3
    assert [a.state for a in site.work.live_on_host(HOST)].count("claimed") == 1


def test_pg_a_host_of_one_site_claims_no_work_of_another(pg_pool):
    """Same host name at two sites that share the database."""
    here, there = WorkSite(pg_pool), WorkSite(pg_pool, venue="site-b")
    key_a, key_b = here.up(), there.up()
    placed = there.work.offer(HOST, sandbox(), WORKER)
    assert here.claim(key_a).json()["assignment"] is None
    body = {"assignment_id": placed.assignment_id, "event": "ended"}
    assert code(here.call(key_a, "report", body)) == (404, "hosts.assignment_not_found")
    token_b = there.use_token(key_b, "claim", {})
    assert code(here.post("claim", token_b, {})) == (401, "hosts.host_token_invalid")
    assert here.work.live_on_host(HOST) == [] and here.work.get(placed.assignment_id) is None
    assert there.post("claim", token_b, {}).json()["assignment"]["session_id"] == "sess-1"
    assert here.work.lose_host(HOST, "host_lost") == []
    assert there.work.get(placed.assignment_id).state == "claimed"


def test_pg_a_drained_or_down_host_claims_nothing(pg_pool):
    site = WorkSite(pg_pool)
    key = site.up()
    site.work.offer(HOST, sandbox(), WORKER)
    site.registry.drain(HOST, "disk")
    assert code(site.claim(key)) == (409, "hosts.host_draining")
    with pytest.raises(WorkRefused):
        site.work.offer(HOST, sandbox("sess-2"), WORKER)
    site.registry.undrain(HOST)
    _age(pg_pool, "hosts", "last_heartbeat_at", 91)
    assert site.registry.mark_down(HOST, 90, "silent")
    assert code(site.claim(key)) == (409, "hosts.host_down")
    assert site.work.for_session("sess-1").state == "offered"


def _age(pool: Any, table: str, column: str, seconds: int) -> None:
    conn = pool.getconn()
    with conn.cursor() as cur:
        cur.execute(f"UPDATE {table} SET {column} = {column} - interval '{int(seconds)} s'")
    conn.commit()
    pool.putconn(conn)


def test_pg_a_killed_agent_ends_in_host_lost_within_one_sweep(pg_pool):
    site = WorkSite(pg_pool)
    key = site.up()
    given = site.claimed(key)
    site.report(key, given["assignment_id"], "started")
    offered = site.work.offer(HOST, sandbox("sess-2"), WORKER)
    _age(pg_pool, "hosts", "last_heartbeat_at", 91)
    report = _janitor(site).sweep()
    assert report.down == [HOST]
    assert sorted(report.assignments_lost) == sorted(
        [given["assignment_id"], offered.assignment_id]
    )
    assert not _valid(SecretBroker(db_pool=pg_pool, venue=VENUE), given)
    assert site.work.get(offered.assignment_id).end_reason.startswith("host_lost")


def test_pg_expiry_reads_the_database_clock(pg_pool):
    site = WorkSite(pg_pool)
    key = site.up()
    site.claimed(key, "sess-1")
    site.work.offer(HOST, sandbox("sess-2"), WORKER)
    assert site.work.expire() == []
    _age(pg_pool, "host_assignments", "offered_at", int(site.work.offer_s) + 1)
    assert [a.end_reason for a in site.work.expire()] == ["offer_expired"]
    _age(pg_pool, "host_assignments", "claimed_at", int(site.work.start_s) + 1)
    assert [a.end_reason for a in site.work.expire()] == ["start_timeout"]


def test_pg_spent_nonces_are_pruned_only_long_after_expiry(pg_pool):
    site = WorkSite(pg_pool)
    key = site.up()
    token = site.use_token(key, "claim", {})
    assert site.post("claim", token, {}).status_code == 200
    _age(pg_pool, "host_token_nonces", "expires_at", 600)
    site.claim(key)
    assert code(site.post("claim", token, {})) == (401, "hosts.host_token_replayed")
    _age(pg_pool, "host_token_nonces", "expires_at", 4000)
    site.claim(key)
    conn = pg_pool.getconn()
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM host_token_nonces")
        assert cur.fetchone()[0] == 1
    pg_pool.putconn(conn)


def test_pg_remove_is_one_transaction_against_a_heartbeat(pg_pool):
    """The old remove deleted the row, then the key: a heartbeat between the
    two brought the row back. Now the heartbeat waits and finds no key."""
    site = WorkSite(pg_pool)
    key = site.up()
    site.registry.drain(HOST, "retire")
    token = site.beat_token(key)
    locked, go = threading.Event(), threading.Event()
    delete_in = site.registry._backend._delete_in

    def held(cur: Any, host: Any, from_states: Any) -> str:
        verdict = delete_in(cur, host, from_states)
        locked.set()
        go.wait(10)
        return verdict

    with patch.object(site.registry._backend, "_delete_in", held), ThreadPoolExecutor(2) as pool:
        removing = pool.submit(site.registry.remove, HOST)
        assert locked.wait(10)
        beating = pool.submit(site.send, token)
        time.sleep(0.5)  # the heartbeat waits for the removal here
        assert not beating.done()
        go.set()
        assert removing.result(10).host_id == HOST
        assert code(beating.result(10)) == (401, "hosts.host_unenrolled")
    assert site.registry.get(HOST) is None and site.keys.public_key(HOST) is None
    assert site.registry.hosts() == []


def test_pg_a_heartbeat_first_is_read_by_the_removal(pg_pool):
    """A down host that beats before the removal is active: the removal is
    refused by name and forgets nothing."""
    site = WorkSite(pg_pool)
    key = site.up()
    _age(pg_pool, "hosts", "last_heartbeat_at", 91)
    assert site.registry.mark_down(HOST, 90, "silent")
    assert site.beat(key).json()["state"] == "active"
    with pytest.raises(HostRegistryError) as exc:
        site.registry.remove(HOST)
    assert exc.value.code == "hosts.host_active"
    assert site.keys.public_key(HOST) is not None
    assert site.beat(key).status_code == 200


def test_pg_remove_refuses_a_host_with_work_and_keeps_its_key(pg_pool):
    site = WorkSite(pg_pool)
    key = site.up()
    aid = site.claimed(key)["assignment_id"]
    site.registry.drain(HOST)
    with pytest.raises(HostRegistryError) as exc:
        site.registry.remove(HOST)
    assert exc.value.code == "hosts.host_busy"
    assert site.keys.public_key(HOST) is not None
    assert site.report(key, aid, "ended").json()["state"] == "ended"
    assert site.registry.remove(HOST).host_id == HOST
    assert code(site.claim(key)) == (401, "hosts.host_unenrolled")


def test_pg_a_claim_in_flight_loses_to_the_removal(pg_pool):
    """Verified before the removal, spent after it: no key, no work."""
    site = WorkSite(pg_pool)
    key = site.up()
    site.registry.drain(HOST)
    verify = site.keys.public_key

    def removed_after(host_id: str) -> Any:
        found = verify(host_id)
        site.registry.remove(host_id)
        return found

    with patch.object(site.keys, "public_key", removed_after):
        assert code(site.claim(key)) == (401, "hosts.host_unenrolled")
