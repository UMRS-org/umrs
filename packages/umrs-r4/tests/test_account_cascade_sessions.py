"""Account-standing cascade integration with the R4 frontend-session lane."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from test_account_cascade import SITE, _broker, _lease, _rec, _sweep
from tests.fake_pg_pool import FakePool
from umrs.admin import account_cascade as ac

from umrs_r4.jobs.frontend_session_backend import (
    FrontendSessionBackend,
    FrontendSessionStatusChecker,
)
from umrs_r4.venues.venue_sessions import VenueSessionStore


def _lane(broker, lease_id):
    class _Prov:
        def __init__(self):
            self.torn: list[str] = []

        def provision(self, cfg):
            del cfg
            return SimpleNamespace(
                state="running", reason="", lease_id=lease_id, egress_ip="172.20.8.2"
            )

        def teardown(self, sid):
            self.torn.append(sid)

    config = SimpleNamespace(
        subnet_pool="172.30.0.0/16",
        idle_seconds=600,
        provision_config=lambda **kw: SimpleNamespace(**kw),
    )
    prov = _Prov()
    backend = FrontendSessionBackend(
        config=config,
        provisioner=prov,
        store=VenueSessionStore(),
        broker=broker,
        pool=FakePool(script=[None] * 20),
    )
    return backend, prov, FrontendSessionStatusChecker(backend)


def _spec():
    return {
        "session_id": "sess-1",
        "owner": "alice",
        "project": "p1",
        "source_ids": ["11111111-1111-4111-8111-111111111111"],
        "source_names": ["src"],
        "default_source_id": "11111111-1111-4111-8111-111111111111",
        "default_source_name": "src",
        "web_policy": "public",
        "venue": SITE,
    }


def test_disabled_users_session_is_torn_down_on_the_next_check(monkeypatch):
    monkeypatch.setattr(ac, "load_record", lambda _name: None)
    broker = _broker()
    lease = _lease(broker, project="p1", session="sess-1")
    backend, prov, checker = _lane(broker, lease.lease_id)
    job = SimpleNamespace(job_id="job-1", spec=_spec())
    ref = asyncio.run(backend.submit_job(job, SimpleNamespace(attempt_id="a1")))
    attempt = SimpleNamespace(backend_ref=ref)
    assert asyncio.run(checker.check_status(attempt, job)).status == "running"

    sweep, _conn = _sweep(broker, {"alice": _rec(disabled=True)})
    sweep.run_once()
    res = asyncio.run(checker.check_status(attempt, job))
    assert res.status == "succeeded" and res.metrics["end"] == "lease_ended"
    assert prov.torn == ["sess-1"]
    assert backend.store.get("sess-1").state == "stopped"


def test_a_queued_session_of_a_disabled_user_never_comes_up(monkeypatch):
    monkeypatch.setattr(ac, "load_record", lambda _name: _rec(disabled=True))
    backend, prov, _checker = _lane(_broker(), "lease-x")
    job = SimpleNamespace(job_id="job-1", spec=_spec())
    with pytest.raises(RuntimeError, match="account_disabled"):
        asyncio.run(backend.submit_job(job, SimpleNamespace(attempt_id="a1")))
    assert prov.torn == []
