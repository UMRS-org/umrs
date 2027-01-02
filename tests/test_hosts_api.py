"""Agent host routes ``/umrs/hosts`` (ADR-098 D-3..D-5, SH-H3a).

Off by default; a host enrolls once with its one-time token, then heartbeats
with tokens it signs; refusals are named; a host token opens nothing else and
a user identity opens none of these. Keys are generated per run. The Postgres
tests skip without a scratch database, like the other ``*_pg`` suites.
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.test_hosts_identity import pg_pool  # noqa: F401  (fixture)
from umrs.api.hosts import MAX_BODY_BYTES, router
from umrs.hosts.enroll import enrollment_request, generate_host_key, issue_enrollment
from umrs.hosts.identity import (
    HOST_TOKEN_HEADER,
    HostAuthError,
    HostKeyStore,
    b64url,
    presented_host,
    sign_heartbeat_token,
    sign_host_token,
    sign_use_token,
)
from umrs.hosts.janitor import HostJanitor, HostSession
from umrs.hosts.mcp_launch import McpInstanceConfig
from umrs.hosts.placement import HOST_UNAVAILABLE, PlacementRefused, PlacementRequest, place
from umrs.hosts.registry import HostRegistry
from umrs.hosts.runtime import INLINE_HOST_ID, SandboxConfig, WorkerSpec
from umrs.hosts.work import HostWork, mcp_document
from umrs.jobs.secret_broker import SecretBroker

pytest.importorskip("cryptography")

FLAG = "UMRS_HOST_AGENT_API_ENABLED"
VENUE = "site-a"
HOST = "hostd-1"
PROFILE: dict[str, Any] = {
    "labels": {"zone": "a", "gpu": False, "rank": 2},
    "capacity": {"cpus": 16, "memory_gb": 64, "max_sessions": 4},
    "isolation": {"runtime": "crun", "egress": "squid-only"},
}
ROUTES = (("POST", "enroll"), ("POST", "heartbeat"), ("GET", "self"))
USER = {
    "authorization": "Bearer user.jwt.token",
    "x-user-id": "alice",
    "x-project-id": "p1",
    "x-verified-project-id": "p1",
    "x-verified-is-admin": "true",
}


JANITOR = SimpleNamespace(running=True)
LIES = {**PROFILE, "isolation": {"runtime": "runsc", "egress": "nft"}}


def raw_json(body: Any) -> bytes:
    return json.dumps(body).encode()


class Site:
    """One site's routes over its own registry and key store."""

    def __init__(self, pool: Any = None) -> None:
        self.keys = HostKeyStore(pool, venue=VENUE)
        self.registry = HostRegistry(pool, venue=VENUE)
        app = FastAPI()
        app.state.host_key_store = self.keys
        app.state.host_registry = self.registry
        app.state.host_maintenance = JANITOR
        app.include_router(router)
        self.http = TestClient(app)
        self.clock = int(time.time()) - 60

    def enroll(self, host_id: str = HOST, *, rekey: bool = False, key: Any = None) -> Any:
        key = key or generate_host_key()
        issued = issue_enrollment(self.keys, host_id, rekey=rekey)
        r = self.http.post("/umrs/hosts/enroll", json=enrollment_request(issued.token, key))
        assert r.status_code == 200, r.text
        return key

    def token(self, key: Any, host_id: str = HOST, venue: str = VENUE) -> str:
        """A fresh token, one second after the last (no sleeping)."""
        self.clock += 1
        return sign_host_token(key, venue=venue, host_id=host_id, now=self.clock)

    def beat_token(self, key: Any, body: Any = PROFILE, host_id: str = HOST, venue=VENUE) -> str:
        self.clock += 1
        return sign_heartbeat_token(
            key, raw_json(body), venue=venue, host_id=host_id, now=self.clock
        )

    def send(self, token: str, body: Any = PROFILE) -> Any:
        headers = {HOST_TOKEN_HEADER: token}
        return self.http.post("/umrs/hosts/heartbeat", content=raw_json(body), headers=headers)

    def beat(self, key: Any, body: Any = PROFILE) -> Any:
        return self.send(self.beat_token(key, body), body)

    def own_state(self, token: str) -> Any:
        return self.http.get("/umrs/hosts/self", headers={HOST_TOKEN_HEADER: token})


def code(response: Any) -> tuple[int, str | None]:
    return response.status_code, response.headers.get("x-platform-error-code")


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")


@pytest.fixture()
def site() -> Site:
    return Site()


# ── off by default ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("method,path", ROUTES)
@pytest.mark.parametrize("name,value", [(FLAG, ""), ("UMRS_HOSTS_ENABLED", "false")])
def test_routes_are_404_unless_enabled(site, monkeypatch, method, path, name, value):
    token = site.token(site.enroll())
    monkeypatch.setenv(name, value)
    r = site.http.request(method, f"/umrs/hosts/{path}", headers={HOST_TOKEN_HEADER: token})
    assert code(r) == (404, "hosts.agent_api_disabled")


def test_without_a_database_is_a_named_503():
    app = FastAPI()
    app.state.host_maintenance = JANITOR
    app.include_router(router)
    r = TestClient(app).get("/umrs/hosts/self")
    assert code(r) == (503, "hosts.unavailable")


@pytest.mark.parametrize("method,path", ROUTES)
@pytest.mark.parametrize("maintenance", [None, SimpleNamespace(running=False)])
def test_without_a_running_janitor_is_a_named_503(site, method, path, maintenance):
    site.http.app.state.host_maintenance = maintenance
    r = site.http.request(method, f"/umrs/hosts/{path}")
    assert code(r) == (503, "hosts.unavailable")


def _failed_start(*_a: Any, **_kw: Any) -> None:
    raise RuntimeError("database not up yet")


@pytest.mark.parametrize("starts", [True, False])
def test_the_sidecar_opens_the_routes_only_with_its_janitor(monkeypatch, starts):
    from umrs.api import _asyncpg_pool
    from umrs.hosts import janitor
    from umrs.server import http_sidecar

    real = janitor.start_inline_host
    start = (lambda _pool: real(None, venue=VENUE)) if starts else _failed_start
    monkeypatch.setattr(janitor, "start_inline_host", start)
    monkeypatch.setattr(_asyncpg_pool, "_resolve_knowledge_dsn", lambda: ("unused", None))
    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    app = http_sidecar._create_app()
    app.state.host_key_store = HostKeyStore(venue=VENUE)
    with TestClient(app) as http:
        r = http.get("/umrs/hosts/self")
    opened = (401, "hosts.host_token_required")
    assert code(r) == (opened if starts else (503, "hosts.unavailable"))


# ── enrollment ──────────────────────────────────────────────────────────────


def test_enroll_answers_what_the_host_signs_with(site):
    issued = issue_enrollment(site.keys, HOST)
    with patch("umrs.api.hosts.audit_venue") as audit:
        r = site.http.post(
            "/umrs/hosts/enroll", json=enrollment_request(issued.token, generate_host_key())
        )
    body = r.json()
    assert (body["venue"], body["host_id"]) == (VENUE, HOST)
    assert body["down_after_seconds"] > body["heartbeat_seconds"]
    assert issued.token not in r.text + repr(audit.call_args)
    assert audit.call_args.args == ("host.enrolled",)


def _used(site: Site, monkeypatch: Any) -> str:
    issued = issue_enrollment(site.keys, HOST)
    body = enrollment_request(issued.token, generate_host_key())
    assert site.http.post("/umrs/hosts/enroll", json=body).status_code == 200
    return issued.token


def _expired(site: Site, monkeypatch: Any) -> str:
    from umrs.hosts import identity

    issued = issue_enrollment(site.keys, HOST, ttl_s=60)
    later = identity._now() + timedelta(seconds=61)
    monkeypatch.setattr(identity, "_now", lambda: later)
    return issued.token


def _other_site(site: Site, monkeypatch: Any) -> str:
    return issue_enrollment(HostKeyStore(venue="site-b"), HOST).token


@pytest.mark.parametrize(
    "make,reason",
    [
        (_used, "token_used"),
        (_expired, "token_expired"),
        (_other_site, "token_invalid"),
        (lambda *_: "umrs-enroll-unknown", "token_invalid"),
    ],
)
def test_enrollment_token_refused_by_name(site, monkeypatch, make, reason):
    token = make(site, monkeypatch)
    before = site.keys.public_key(HOST)
    body = enrollment_request(token, generate_host_key())
    r = site.http.post("/umrs/hosts/enroll", json=body)
    assert code(r) == (401, f"enroll.{reason}")
    assert token not in r.text
    assert site.keys.public_key(HOST) == before


def test_second_plain_token_cannot_replace_a_key(site):
    spare = issue_enrollment(site.keys, HOST)
    site.enroll()
    body = enrollment_request(spare.token, generate_host_key())
    r = site.http.post("/umrs/hosts/enroll", json=body)
    assert code(r) == (409, "enroll.already_enrolled")


def test_bad_key_does_not_spend_the_token(site):
    issued = issue_enrollment(site.keys, HOST)
    r = site.http.post("/umrs/hosts/enroll", json={"token": issued.token, "public_key": "c2hvcnQ"})
    assert code(r) == (400, "enroll.key_invalid")
    good = enrollment_request(issued.token, generate_host_key())
    assert site.http.post("/umrs/hosts/enroll", json=good).status_code == 200


# ── heartbeat ───────────────────────────────────────────────────────────────


def test_heartbeat_registers_then_updates_the_profile(site):
    key = site.enroll()
    assert site.registry.get(HOST) is None
    assert site.beat(key).json()["state"] == "active"
    changed = {**PROFILE, "capacity": {**PROFILE["capacity"], "max_sessions": 9}, "labels": {}}
    assert site.beat(key, changed).status_code == 200
    host = site.registry.get(HOST)
    assert (host.launch_mode, host.roles, host.venue) == ("agent", ("session",), VENUE)
    assert (host.capacity["max_sessions"], host.labels) == (9, {})
    assert host.isolation == PROFILE["isolation"]


def test_mcp_role_survives_heartbeat(site):
    key = site.enroll()
    site.registry.register(HOST, launch_mode="agent", roles=("session", "mcp"))
    cfg = McpInstanceConfig(
        instance_id="mcp-heartbeat",
        attempt_id="attempt-heartbeat",
        server_name="docs",
        image="registry.example/mcp@sha256:" + "d" * 64,
    )
    work = HostWork(registry=site.registry, broker=SecretBroker(venue=VENUE))
    work.offer_mcp(HOST, cfg)

    response = site.beat(key)

    assert response.status_code == 200
    assert response.json()["state"] == "active"
    assert site.registry.get(HOST).roles == ("session", "mcp")
    assert work.claim(HOST).assignment.role == "mcp"


def test_heartbeat_keeps_a_drain_and_reports_it(site):
    key = site.enroll()
    site.beat(key)
    site.registry.drain(HOST, "kernel update")
    body = site.beat(key).json()
    assert (body["state"], body["draining"]) == ("draining", True)
    headers = {HOST_TOKEN_HEADER: site.token(key)}
    assert site.http.get("/umrs/hosts/self", headers=headers).json() == body
    site.registry.undrain(HOST)
    assert site.http.get("/umrs/hosts/self", headers=headers).json()["draining"] is False


def test_own_state_before_the_first_heartbeat(site):
    headers = {HOST_TOKEN_HEADER: site.token(site.enroll())}
    assert code(site.http.get("/umrs/hosts/self", headers=headers)) == (404, "hosts.not_registered")


def test_a_heartbeat_token_is_spent_once(site):
    key = site.enroll()
    older, newer = site.beat_token(key), site.beat_token(key)
    assert site.send(newer).status_code == 200
    stamped = site.registry.get(HOST)
    for token in (newer, older):
        assert code(site.send(token)) == (401, "hosts.host_token_replayed")
    assert site.registry.get(HOST) == stamped
    assert site.beat(key).status_code == 200


def test_a_token_opens_only_its_own_use(site):
    """A token seen on /self, the rail or the proxy is no heartbeat; and back."""
    key = site.enroll()
    assert site.beat(key).status_code == 200
    stamped = site.registry.get(HOST)
    general = site.token(key)
    assert site.own_state(general).status_code == 200
    assert presented_host({HOST_TOKEN_HEADER: general}, site.keys) == HOST
    assert code(site.send(general, LIES)) == (401, "hosts.host_token_invalid")
    beat = site.beat_token(key)
    assert code(site.own_state(beat)) == (401, "hosts.host_token_invalid")
    with pytest.raises(HostAuthError) as exc:
        presented_host({HOST_TOKEN_HEADER: beat}, site.keys)
    assert exc.value.reason == "host_token_invalid"
    assert site.registry.get(HOST) == stamped


def test_a_heartbeat_token_is_for_one_body(site):
    token = site.beat_token(site.enroll())
    assert code(site.send(token, LIES)) == (401, "hosts.host_token_invalid")
    assert site.registry.get(HOST) is None
    assert site.send(token).status_code == 200


def _cases(site: Site) -> dict[str, tuple[Any, str]]:
    key, other = site.enroll(), site.enroll("hostd-2")
    return {
        "missing": (lambda _sign: "", "host_token_required"),
        "garbage": (lambda _sign: "umrs-host.v1.x.y", "host_token_invalid"),
        "expired": (lambda sign: sign(key, now=time.time() - 400), "host_token_expired"),
        "other site": (lambda sign: sign(key, venue="site-b"), "host_token_invalid"),
        "other host's key": (lambda sign: sign(other), "host_token_invalid"),
        "unenrolled": (lambda sign: sign(key, host_id="hostd-9"), "host_unenrolled"),
    }


def _signers() -> tuple[Any, Any]:
    """Sign for a heartbeat, and for anything else."""
    names = {"venue": VENUE, "host_id": HOST}
    return (
        lambda key, **kw: sign_heartbeat_token(key, raw_json(PROFILE), **{**names, **kw}),
        lambda key, **kw: sign_host_token(key, **{**names, **kw}),
    )


@pytest.mark.parametrize(
    "case", ["missing", "garbage", "expired", "other site", "other host's key", "unenrolled"]
)
def test_host_token_refused_by_name(site, case):
    make, reason = _cases(site)[case]
    for_beat, general = _signers()
    assert code(site.send(make(for_beat))) == (401, f"hosts.{reason}")
    assert code(site.own_state(make(general))) == (401, f"hosts.{reason}")
    assert site.registry.hosts() == []


def test_unenrolled_host_is_refused_from_the_next_request(site):
    key = site.enroll()
    assert site.beat(key).status_code == 200
    site.keys.unenroll(HOST)
    assert code(site.beat(key)) == (401, "hosts.host_unenrolled")


def test_mcp_claim_answer_is_role_specific_and_session_shape_is_unchanged(site):
    key = site.enroll()
    assert site.beat(key).status_code == 200
    site.registry.register(HOST, launch_mode="agent", roles=("session", "mcp"))
    broker = SecretBroker(venue=VENUE)
    work = HostWork(registry=site.registry, broker=broker)
    site.http.app.state.host_work = work
    cfg = McpInstanceConfig(
        instance_id="job-mcp-api",
        attempt_id="attempt-api",
        server_name="docs",
        image="registry.example/mcp@sha256:" + "d" * 64,
        proxy_image="registry.example/proxy@sha256:" + "e" * 64,
        credentials=("API_KEY",),
    )
    work.offer_mcp(HOST, cfg)

    def claim() -> Any:
        site.clock += 1
        token = sign_use_token(
            key, "claim", b"{}", venue=VENUE, host_id=HOST, now=site.clock
        )
        answer = site.http.post(
            "/umrs/hosts/claim", content=b"{}", headers={HOST_TOKEN_HEADER: token}
        )
        assert answer.status_code == 200, answer.text
        return answer.json()["assignment"]

    mcp = claim()
    assert set(mcp) == {"assignment_id", "role", "job_id", "mcp", "lease"}
    assert (mcp["role"], mcp["job_id"], mcp["mcp"]) == (
        "mcp",
        "job-mcp-api",
        mcp_document(cfg),
    )
    lease = broker.lease_by_plaintext_token(mcp["lease"]["token"])
    assert (lease.scope, lease.job_id, lease.host_id) == ("mcp", "job-mcp-api", HOST)
    assert work.report(HOST, mcp["assignment_id"], "ended").assignment.state == "ended"

    sandbox = SandboxConfig(
        session_id="sess-api",
        owner="alice",
        source_ids=(),
        default_source_id="",
        subnet="172.18.52.0/24",
        infer_host="infer.internal",
    )
    work.offer(HOST, sandbox, WorkerSpec(image="worker"), job_id="job-session-api")
    session = claim()
    assert set(session) == {"assignment_id", "session_id", "role", "sandbox", "worker", "lease"}
    assert (session["role"], session["session_id"]) == ("session", "sess-api")
    lease = broker.lease_by_plaintext_token(session["lease"]["token"])
    assert (lease.scope, lease.job_id, lease.host_id) == (
        "inference",
        "session-sess-api",
        HOST,
    )


# ── bodies ──────────────────────────────────────────────────────────────────

_BAD_BODIES = {
    "names a host": {**PROFILE, "host_id": "hostd-2"},
    "names a site": {**PROFILE, "venue": "site-b"},
    "claims a role": {**PROFILE, "roles": ["mcp"]},
    "claims a site tier": {
        **PROFILE,
        "isolation": {**PROFILE["isolation"], "tier": "sensitive"},
    },
    "no capacity": {k: v for k, v in PROFILE.items() if k != "capacity"},
    "negative capacity": {**PROFILE, "capacity": {**PROFILE["capacity"], "cpus": -1}},
    "text capacity": {**PROFILE, "capacity": {**PROFILE["capacity"], "cpus": "16"}},
    "unknown egress": {**PROFILE, "isolation": {"runtime": "crun", "egress": "open"}},
    "label with =": {**PROFILE, "labels": {"zone=a": "b"}},
    "label value": {**PROFILE, "labels": {"zone": "a\nb"}},
    "nested label": {**PROFILE, "labels": {"zone": {"a": 1}}},
    "many labels": {**PROFILE, "labels": {f"l{i}": True for i in range(33)}},
    "a list": [],
}


@pytest.mark.parametrize("name", sorted(_BAD_BODIES))
def test_bad_heartbeat_body_is_400_and_spends_nothing(site, name):
    key = site.enroll()
    good = site.beat_token(key)
    assert code(site.beat(key, _BAD_BODIES[name])) == (400, "hosts.bad_request")
    assert site.registry.get(HOST) is None
    assert site.send(good).status_code == 200


@pytest.mark.parametrize(
    "raw",
    [b"", b"{", b"[" * 9000, b'{"token": NaN}', b"\xff", b'{"token":"\\ud800","public_key":"x"}'],
)
def test_malformed_json_is_400(site, raw):
    r = site.http.post("/umrs/hosts/enroll", content=raw)
    assert code(r) == (400, "hosts.bad_request")


def test_body_is_bounded(site):
    """Declared or streamed; and nobody unauthenticated gets a heartbeat read."""
    chunks = [b" " * 1024] * (MAX_BODY_BYTES // 1024 + 1)
    for content in (b"".join(chunks), iter(chunks)):
        r = site.http.post("/umrs/hosts/enroll", content=content)
        assert code(r) == (413, "hosts.body_too_large")
    r = site.http.post("/umrs/hosts/heartbeat", content=b"".join(chunks))
    assert code(r) == (401, "hosts.host_token_required")


# ── the rest of the platform ────────────────────────────────────────────────


def test_enrolled_agent_host_gets_no_work(site):
    site.registry.register(INLINE_HOST_ID)
    site.beat(site.enroll())
    hosts = site.registry.hosts()
    assert {h.host_id for h in hosts} == {HOST, INLINE_HOST_ID}
    assert place(hosts, PlacementRequest(), {INLINE_HOST_ID: 50}).host_id == INLINE_HOST_ID
    with pytest.raises(PlacementRefused) as exc:
        place(hosts, PlacementRequest(pin=HOST, declared=frozenset({HOST})))
    assert (exc.value.code, exc.value.detail["reason"]) == (HOST_UNAVAILABLE, "launch_mode")


class _OneSession:
    def __init__(self) -> None:
        self.lost: list[str] = []

    def sessions_on_host(self, _venue: str, host_id: str) -> list[HostSession]:
        return [HostSession("sess-1")] if host_id == HOST and not self.lost else []

    def mark_host_lost(self, _session_id: str, reason: str) -> bool:
        self.lost.append(reason)
        return True


def test_missed_heartbeats_end_in_host_lost(site):
    key, sessions = site.enroll(), _OneSession()
    site.beat(key)
    janitor = HostJanitor(
        site.registry, broker=SecretBroker(), sessions=[sessions], down_after_s=90
    )
    assert janitor.sweep().down == []
    row = site.registry._backend._rows[(VENUE, HOST)]
    row.last_heartbeat_at -= timedelta(seconds=91)
    report = janitor.sweep()
    assert (report.down, report.lost) == ([HOST], ["sess-1"])
    assert sessions.lost[0].startswith("host_lost")
    assert site.beat(key).json()["state"] == "active"


@pytest.fixture()
def sidecar() -> TestClient:
    from umrs.server import http_sidecar

    with patch.object(http_sidecar, "_build_db_pool", lambda _app: None):
        app = http_sidecar._create_app()
    app.state.host_key_store = HostKeyStore(venue=VENUE)
    app.state.host_registry = HostRegistry(venue=VENUE)
    app.state.host_maintenance = JANITOR
    return TestClient(app)


@pytest.mark.parametrize("method,path", [("POST", "heartbeat"), ("GET", "self")])
def test_a_user_identity_opens_no_host_route(sidecar, method, path):
    r = sidecar.request(method, f"/umrs/hosts/{path}", headers=USER)
    assert code(r) == (401, "hosts.host_token_required")


@pytest.mark.parametrize(
    "path",
    ["jobs", "files/list", "workflows", "endpoints/active", "loops"],
)
def test_a_host_token_opens_no_user_route(sidecar, path):
    keys = sidecar.app.state.host_key_store
    key = generate_host_key()
    issued = issue_enrollment(keys, HOST)
    body = enrollment_request(issued.token, key)
    assert sidecar.post("/umrs/hosts/enroll", json=body).status_code == 200
    token = sign_host_token(key, venue=VENUE, host_id=HOST)
    headers = {HOST_TOKEN_HEADER: token, "authorization": f"Bearer {token}"}
    assert sidecar.get("/umrs/hosts/self", headers=headers).status_code == 404  # verified
    assert sidecar.get(f"/umrs/{path}", headers=headers).status_code == 401


def test_only_known_modules_read_a_host_token():
    root = Path(__file__).resolve().parents[1]
    readers = {
        str(path.relative_to(root))
        for tree in ("src/umrs", "packages/umrs-r4/src")
        for path in (root / tree).rglob("*.py")
        if re.search(r"HOST_TOKEN_HEADER|presented_host|verify_host_token", path.read_text())
    }
    assert readers == {
        "src/umrs/api/hosts.py",
        "src/umrs/hosts/identity.py",
        "src/umrs/infer_proxy/app.py",
        "packages/umrs-r4/src/umrs_r4/api/_rail_identity.py",
        "packages/umrs-r4/src/umrs_r4/api/companion_venue.py",
    }


# ── Postgres ────────────────────────────────────────────────────────────────


def _together(call: Any, items: list[Any]) -> list[Any]:
    with ThreadPoolExecutor(len(items)) as workers:
        return list(workers.map(call, items))


def test_pg_one_token_enrolls_one_of_many_racers(pg_pool):  # noqa: F811
    site = Site(pg_pool)
    issued = issue_enrollment(site.keys, HOST)
    bodies = [enrollment_request(issued.token, generate_host_key()) for _ in range(8)]
    answers = _together(lambda b: site.http.post("/umrs/hosts/enroll", json=b), bodies)
    won = [r.json()["key_id"] for r in answers if r.status_code == 200]
    assert won == [site.keys.public_key(HOST).key_id]
    assert [code(r) for r in answers].count((401, "enroll.token_used")) == 7


def test_pg_one_token_makes_one_of_many_heartbeats(pg_pool):  # noqa: F811
    site = Site(pg_pool)
    token = site.beat_token(site.enroll())
    answers = _together(site.send, [token] * 8)
    assert sorted(r.status_code for r in answers) == [200] + [401] * 7


def test_pg_heartbeat_keeps_the_drain_and_updates_the_profile(pg_pool):  # noqa: F811
    site = Site(pg_pool)
    key = site.enroll()
    site.beat(key)
    site.registry.drain(HOST, "disk")
    assert site.beat(key, {**PROFILE, "labels": {}}).json()["draining"] is True
    host = site.registry.get(HOST)
    assert (host.state, host.labels, host.capacity["cpus"]) == ("draining", {}, 16)
    assert site.keys.unenroll(HOST)
    assert code(site.beat(key)) == (401, "hosts.host_unenrolled")


def test_pg_a_rekeyed_host_beats_at_once(pg_pool):  # noqa: F811
    """The old key's marker is not the new key's; the same key keeps its own."""
    site = Site(pg_pool)
    old = site.enroll()
    slow_clock = site.clock
    site.clock += 28  # the old key's clock ran ahead
    spent = site.beat_token(old)
    assert site.send(spent).status_code == 200
    site.enroll(rekey=True, key=old)
    assert code(site.send(spent)) == (401, "hosts.host_token_replayed")
    new = site.enroll(rekey=True)
    site.clock = slow_clock
    assert site.beat(new).status_code == 200
    assert code(site.send(spent)) == (401, "hosts.host_token_invalid")


@pytest.mark.parametrize("host", ["\ud800", "a\x00b", "hostd-1\n", "Hostd", ""])
def test_pg_a_host_id_no_host_can_have_is_a_named_401(pg_pool, host):  # noqa: F811
    now = int(time.time())
    claims = {"aud": "umrs-host", "venue": VENUE, "host": host, "iat": now, "exp": now + 60}
    token = f"umrs-host.v1.{b64url(json.dumps(claims).encode())}.{b64url(b'x' * 64)}"
    assert code(Site(pg_pool).own_state(token)) == (401, "hosts.host_token_invalid")


def test_pg_overlapping_beats_keep_the_newer_profile(pg_pool):  # noqa: F811
    """The older beat stops between spending its token and storing its profile."""
    site = Site(pg_pool)
    key = site.enroll()
    older, newer = site.beat_token(key), site.beat_token(key, LIES)
    stopped, resume = threading.Event(), threading.Event()
    register = site.registry.register

    def slow(host_id: str, **kw: Any) -> Any:
        if kw["isolation"] == PROFILE["isolation"]:
            stopped.set()
            resume.wait(10)
        return register(host_id, **kw)

    with patch.object(site.registry, "register", slow), ThreadPoolExecutor(2) as workers:
        first = workers.submit(site.send, older)
        assert stopped.wait(10)
        second = workers.submit(site.send, newer, LIES)
        time.sleep(0.5)  # the newer beat ends here, or waits for the older one
        resume.set()
        assert (first.result(10).status_code, second.result(10).status_code) == (200, 200)
    assert site.registry.get(HOST).isolation == LIES["isolation"]
