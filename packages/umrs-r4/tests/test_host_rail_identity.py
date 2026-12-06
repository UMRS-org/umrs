"""R4 rail identity checks for host-bound leases and hostile host tokens."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from test_hosts_identity import (
    HOST_MISMATCH,
    HOST_TOKEN_HEADER,
    MAX_TOKEN_SECONDS,
    VENUE,
    HostKeyStore,
    SecretBroker,
    _enrolled,
    _lease,
    _token,
    b64url,
    generate_host_key,
)

from umrs_r4.api._rail_identity import RailAuthError, resolve_rail_principal

pytest.importorskip("cryptography")


@pytest.fixture()
def store() -> HostKeyStore:
    return HostKeyStore(venue=VENUE)


def _resolve(broker, store, secret, headers, *, client_ip="10.9.9.9", ip_check=True):
    return resolve_rail_principal(
        token=secret,
        session_id="sess-1",
        client_ip=client_ip,
        broker=broker,
        ip_check=ip_check,
        headers=headers,
        host_keys=store,
    )


class TestRail:
    def test_agent_lease_with_its_host_token(self, store):
        broker = SecretBroker()
        key = _enrolled(store, "hostd-1")
        lease, secret = _lease(broker, host_id="hostd-1")
        headers = {HOST_TOKEN_HEADER: _token(key, "hostd-1")}
        principal = _resolve(broker, store, secret, headers)
        assert principal.lease_id == lease.lease_id

    def test_lease_from_another_host_is_403(self, store):
        broker = SecretBroker()
        _enrolled(store, "hostd-1")
        other = _enrolled(store, "hostd-2")
        _lease_obj, secret = _lease(broker, host_id="hostd-1")
        headers = {HOST_TOKEN_HEADER: _token(other, "hostd-2")}
        with pytest.raises(RailAuthError) as exc:
            _resolve(broker, store, secret, headers)
        assert exc.value.reason == HOST_MISMATCH and exc.value.host_mismatch

    def test_agent_lease_without_host_token(self, store):
        broker = SecretBroker()
        _lease_obj, secret = _lease(broker, host_id="hostd-1")
        with pytest.raises(RailAuthError) as exc:
            _resolve(broker, store, secret, {}, ip_check=False)
        assert exc.value.reason == "host_token_required"

    def test_unenrolled_key_refused_before_lease(self, store):
        broker = SecretBroker()
        headers = {HOST_TOKEN_HEADER: _token(generate_host_key(), "hostd-7")}
        with pytest.raises(RailAuthError) as exc:
            _resolve(broker, store, None, headers)
        assert exc.value.reason == "host_unenrolled"

    def test_expired_host_token_replay(self, store):
        broker = SecretBroker()
        key = _enrolled(store, "hostd-1")
        _lease_obj, secret = _lease(broker, host_id="hostd-1")
        stale = _token(key, "hostd-1", now=time.time() - 2 * MAX_TOKEN_SECONDS)
        with pytest.raises(RailAuthError) as exc:
            _resolve(broker, store, secret, {HOST_TOKEN_HEADER: stale})
        assert exc.value.reason == "host_token_expired"

    def test_inline_lease_unchanged(self, store):
        broker = SecretBroker()
        _lease_obj, secret = _lease(broker)
        assert _resolve(broker, store, secret, {}, client_ip="10.0.0.5").owner
        with pytest.raises(RailAuthError) as exc:
            _resolve(broker, store, secret, {}, client_ip="10.9.9.9")
        assert exc.value.reason == "ip_mismatch"

    def test_inline_lease_with_agent_token_is_403(self, store):
        broker = SecretBroker()
        key = _enrolled(store, "hostd-1")
        _lease_obj, secret = _lease(broker)
        headers = {HOST_TOKEN_HEADER: _token(key, "hostd-1")}
        with pytest.raises(RailAuthError) as exc:
            _resolve(broker, store, secret, headers, client_ip="10.0.0.5")
        assert exc.value.reason == HOST_MISMATCH


def _rail_app(broker: SecretBroker, store: HostKeyStore) -> TestClient:
    from umrs_r4.api.companion_venue import rail_principal

    app = FastAPI()
    app.state.companion_venue_service = SimpleNamespace(
        broker=broker, config=SimpleNamespace(rail_ip_check=True)
    )
    app.state.host_key_store = store

    @app.get("/rail/{session_id}")
    async def _probe(session_id: str, request: Request, p=Depends(rail_principal)):
        return {"owner": p.owner}

    return TestClient(app)


class TestRailRoute:
    def test_typed_403_and_401(self, store):
        broker = SecretBroker()
        _enrolled(store, "hostd-1")
        other = _enrolled(store, "hostd-2")
        _lease_obj, secret = _lease(broker, sid="s1", host_id="hostd-1")
        client = _rail_app(broker, store)
        auth = {"authorization": f"Bearer {secret}"}
        r = client.get("/rail/s1", headers={**auth, HOST_TOKEN_HEADER: _token(other, "hostd-2")})
        assert r.status_code == 403
        assert r.headers["x-platform-error-code"] == "rail.host_mismatch"
        stranger = _token(generate_host_key(), "hostd-5")
        r = client.get("/rail/s1", headers={**auth, HOST_TOKEN_HEADER: stranger})
        assert r.status_code == 401 and r.json()["detail"] == "host_unenrolled"

    def test_rail_gw_drops_host_token(self):
        from umrs_r4.api import companion_venue

        assert HOST_TOKEN_HEADER in companion_venue._RAIL_GW_DROP_HEADERS


def test_rail_answers_401_not_500_for_hostile_claims(store):
    head = b'{"aud":"umrs-host","venue":"site-a","host":"hostd-1","iat":1e999,"exp":1}'
    forged = f"umrs-host.v1.{b64url(head)}.{b64url(b'x' * 64)}"
    headers = {"x-umrs-host-token": forged}
    with pytest.raises(RailAuthError) as exc:
        resolve_rail_principal(
            token="t",
            session_id="s",
            client_ip="",
            broker=None,
            headers=headers,
            host_keys=store,
        )
    assert exc.value.reason == "host_token_invalid"
