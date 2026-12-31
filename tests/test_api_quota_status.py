"""Quota status route pins (ADR-051 D-2/D-3 read model leg, 2026-09-16).

The /umrs/quota/units gauge must show exactly the numbers the enforcement
edges enforce (same env knobs, same stores) — verified-identity only, and a
typed 503 when the pool is absent. Nothing in the summary may be fabricated.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.quota_status import router


class _Cursor:
    def __init__(self, result=None):
        self._result = result if result is not None else []

    def execute(self, _sql, _params=None):
        pass

    def fetchone(self):
        if not self._result:
            return None
        return self._result.pop(0)

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class _Conn:
    """Serves the SQL statements the route's stores issue."""

    def __init__(self, *, disk_bytes: int, reserved: int):
        self._disk = disk_bytes
        self._reserved = reserved

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, sql, _params=None):
        if "FROM user_disk_usage" in sql:
            self._cur = _Cursor([(self._disk, self._reserved)])
        elif "COUNT(*) FROM jobs" in sql:
            self._cur = _Cursor([(2,)])
        else:
            self._cur = _Cursor([])
        return self._cur

    def fetchone(self):
        return self._cur.fetchone()

    def commit(self):
        pass


class _Pool:
    def __init__(self, *, disk_bytes: int, reserved: int = 0):
        self._conn = _Conn(disk_bytes=disk_bytes, reserved=reserved)
        self.taken = 0
        self.returned = 0

    def getconn(self):
        self.taken += 1
        return self._conn

    def putconn(self, _conn):
        self.returned += 1


def _client(pool) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    if pool is not None:
        app.state.umrs_db_pool = pool
    return TestClient(app)


_VERIFIED = {"X-User-ID": "alice", "X-Verified-Project-ID": "proj-a"}


class TestQuotaUnitsRoute:
    def test_units_reflects_same_env_caps_and_store_numbers(self, monkeypatch):
        monkeypatch.setenv("UMRS_AGENT_PROCESSES_PER_USER_MAX", "4")
        monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(50 * (1 << 30)))
        pool = _Pool(disk_bytes=1234)
        resp = _client(pool).get("/umrs/quota/units", headers=_VERIFIED)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["user_id"] == "alice"
        assert body["cpu_process"] == {"current": 2, "limit": 4}
        assert body["disk_bytes"] == {"current": 1234, "limit": 50 * (1 << 30)}

    def test_open_reservations_have_their_own_field(self):
        pool = _Pool(disk_bytes=1234, reserved=500)
        body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()
        assert body["disk_bytes"]["current"] == 1234
        assert body["disk_reserved_bytes"] == 500

    def test_uncapped_poles_show_limit_zero_honestly(self, monkeypatch):
        monkeypatch.setenv("UMRS_AGENT_PROCESSES_PER_USER_MAX", "0")
        monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", "0")
        pool = _Pool(disk_bytes=99)
        resp = _client(pool).get("/umrs/quota/units", headers=_VERIFIED)
        assert resp.status_code == 200
        body = resp.json()
        assert body["cpu_process"]["limit"] == 0
        assert body["disk_bytes"] == {"current": 99, "limit": 0}

    def test_anonymous_gets_typed_401(self):
        # Test harness runs mvp auth mode — an anonymous scope reaches the
        # body and must be refused with the canonical identity code, riding
        # the x-platform-error-code response header (additive typed shape).
        resp = _client(_Pool(disk_bytes=0)).get("/umrs/quota/units")
        assert resp.status_code == 401
        assert resp.headers.get("x-platform-error-code") == "scopeidentity.unauthorized"

    def test_pool_absent_is_typed_503(self):
        resp = _client(None).get("/umrs/quota/units", headers=_VERIFIED)
        assert resp.status_code == 503
        assert resp.headers.get("x-platform-error-code") == "quota.unavailable"

    def test_conn_is_returned_to_the_pool(self, monkeypatch):
        # 2026-09-09 pool-exhaustion class: every gauge read must balance
        # getconn with putconn, including the failure paths.
        monkeypatch.setenv("UMRS_AGENT_PROCESSES_PER_USER_MAX", "4")
        monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", "1")
        pool = _Pool(disk_bytes=0)
        resp = _client(pool).get("/umrs/quota/units", headers=_VERIFIED)
        assert resp.status_code == 200
        # agent jobs + disk ledger, plus the ADR-099 session-policy and
        # remote-session reads (RS-1): every getconn is balanced by a putconn.
        assert pool.taken >= 2
        assert pool.returned == pool.taken


class TestQuotaUnits:
    def test_estimated_usd_today_pole(self, monkeypatch):
        from umrs.billing import cost_model
        from umrs.quotas import enforcer

        monkeypatch.setattr("umrs.jobs.store.configured_site_name", lambda: "rccs")
        monkeypatch.setattr("umrs.api.quota_status.time.time", lambda: 0.0)
        limits = {
            "budget": {"tokens_per_day_user": 2000, "usd_per_day_user": 4.25},
            "sessions": {"concurrent_user": 2},
        }
        monkeypatch.setattr(enforcer, "policy_limits", lambda *_a, **_k: limits)
        pricing = object()
        monkeypatch.setattr(cost_model, "load_pricing", lambda: pricing)
        calls = []

        def measured_cost(_pool, actual_pricing, **kwargs):
            assert actual_pricing is pricing
            calls.append(kwargs)
            return 1.234567

        monkeypatch.setattr(enforcer, "sum_cost", measured_cost)
        pool = _Pool(disk_bytes=1234)
        response = _client(pool).get("/umrs/quota/units", headers=_VERIFIED)
        body = response.json()

        assert calls == [
            {
                "venue": "rccs",
                "scope": "user",
                "subject": "alice",
                "since": datetime(1970, 1, 1, tzinfo=timezone.utc),
                "until": datetime(1970, 1, 2, tzinfo=timezone.utc),
            },
            {
                "venue": "rccs",
                "scope": "project",
                "subject": "proj-a",
                "since": datetime(1970, 1, 1, tzinfo=timezone.utc),
                "until": datetime(1970, 1, 2, tzinfo=timezone.utc),
            },
        ]
        assert (
            body["estimated_usd_today"],
            body["project_estimated_usd_today"],
            body["cpu_process"]["current"],
            body["disk_bytes"]["current"],
        ) == (
            {"current": 1.234567, "limit": 4.25},
            {"current": 1.234567, "limit": None},
            2,
            1234,
        )

        limits["budget"]["usd_per_day_user"] = None
        body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()
        assert body["estimated_usd_today"] == {"current": 1.234567, "limit": None}

        def usage_unavailable(*_a, **_k):
            raise RuntimeError("usage unavailable")

        monkeypatch.setattr(enforcer, "sum_cost", usage_unavailable)
        body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()
        assert (
            body["estimated_usd_today"],
            body["cpu_process"]["current"],
            body["disk_bytes"]["current"],
        ) == (None, 2, 1234)

        monkeypatch.setattr(enforcer, "sum_cost", measured_cost)

        def pricing_unavailable():
            raise RuntimeError("pricing unavailable")

        monkeypatch.setattr(cost_model, "load_pricing", pricing_unavailable)
        body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()
        assert (body["estimated_usd_today"], body["tokens_today"]) == (
            None,
            {"current": 0, "limit": 2000},
        )

    def test_project_daily_budget_poles(self, monkeypatch):
        from umrs.api import quota_status
        from umrs.billing import cost_model
        from umrs.knowledge.access_scope import CallerScope
        from umrs.quotas import enforcer

        monkeypatch.setattr("umrs.jobs.store.configured_site_name", lambda: "rccs")
        monkeypatch.setattr("umrs.api.quota_status.time.time", lambda: 0.0)
        limits = {
            "budget": {
                "tokens_per_day_user": 2000,
                "usd_per_day_user": 4.25,
                "tokens_per_day_project": 9000,
                "usd_per_day_project": 12.5,
            },
            "sessions": {"concurrent_user": 2},
        }
        policy_calls = []

        def measured_policy(_pool, **kwargs):
            policy_calls.append(kwargs)
            return limits

        monkeypatch.setattr(enforcer, "policy_limits", measured_policy)
        pricing = object()
        monkeypatch.setattr(cost_model, "load_pricing", lambda: pricing)
        token_calls = []
        cost_calls = []

        def measured_tokens(_pool, **kwargs):
            token_calls.append(kwargs)
            return 321 if kwargs["scope"] == "project" else 123

        def measured_cost(_pool, actual_pricing, **kwargs):
            assert actual_pricing is pricing
            cost_calls.append(kwargs)
            return 2.75 if kwargs["scope"] == "project" else 1.25

        monkeypatch.setattr(enforcer, "sum_tokens", measured_tokens)
        monkeypatch.setattr(enforcer, "sum_cost", measured_cost)
        pool = _Pool(disk_bytes=1234)
        body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()

        assert (
            body["project_tokens_today"],
            body["project_estimated_usd_today"],
            body["tokens_today"],
            body["estimated_usd_today"],
            body["cpu_process"]["current"],
            body["disk_bytes"]["current"],
            body["sessions"],
        ) == (
            {"current": 321, "limit": 9000},
            {"current": 2.75, "limit": 12.5},
            {"current": 123, "limit": 2000},
            {"current": 1.25, "limit": 4.25},
            2,
            1234,
            {"current": 2, "limit": 2},
        )
        assert (policy_calls[-1], token_calls[-1], cost_calls[-1]) == (
            {"venue": "rccs", "user_id": "alice", "project_id": "proj-a"},
            {
                "venue": "rccs",
                "scope": "project",
                "subject": "proj-a",
                "since": datetime(1970, 1, 1, tzinfo=timezone.utc),
                "until": datetime(1970, 1, 2, tzinfo=timezone.utc),
            },
            {
                "venue": "rccs",
                "scope": "project",
                "subject": "proj-a",
                "since": datetime(1970, 1, 1, tzinfo=timezone.utc),
                "until": datetime(1970, 1, 2, tzinfo=timezone.utc),
            },
        )

        limits["budget"]["tokens_per_day_project"] = None
        limits["budget"]["usd_per_day_project"] = None
        body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()
        assert (
            body["project_tokens_today"],
            body["project_estimated_usd_today"],
        ) == (
            {"current": 321, "limit": None},
            {"current": 2.75, "limit": None},
        )

        with monkeypatch.context() as missing_project:
            missing_project.setattr(
                quota_status,
                "get_caller_scope",
                lambda _request: CallerScope(user_id="alice", project_id=""),
            )
            body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()
            assert (
                body["project_tokens_today"],
                body["project_estimated_usd_today"],
                body["tokens_today"],
                body["estimated_usd_today"],
            ) == (
                None,
                None,
                {"current": 123, "limit": 2000},
                {"current": 1.25, "limit": 4.25},
            )

        def project_usage_unavailable(_pool, **kwargs):
            if kwargs["scope"] == "project":
                raise RuntimeError("project usage unavailable")
            return 123

        monkeypatch.setattr(enforcer, "sum_tokens", project_usage_unavailable)
        body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()
        assert (
            body["project_tokens_today"],
            body["project_estimated_usd_today"],
            body["tokens_today"],
            body["estimated_usd_today"],
            body["cpu_process"]["current"],
            body["disk_bytes"]["current"],
            body["sessions"],
        ) == (
            None,
            {"current": 2.75, "limit": None},
            {"current": 123, "limit": 2000},
            {"current": 1.25, "limit": 4.25},
            2,
            1234,
            {"current": 2, "limit": 2},
        )

        monkeypatch.setattr(enforcer, "sum_tokens", measured_tokens)

        def project_cost_unavailable(_pool, _pricing, **kwargs):
            if kwargs["scope"] == "project":
                raise RuntimeError("project pricing unavailable")
            return 1.25

        monkeypatch.setattr(enforcer, "sum_cost", project_cost_unavailable)
        body = _client(pool).get("/umrs/quota/units", headers=_VERIFIED).json()
        assert (
            body["project_estimated_usd_today"],
            body["project_tokens_today"],
            body["estimated_usd_today"],
            body["tokens_today"],
            body["cpu_process"]["current"],
            body["disk_bytes"]["current"],
            body["sessions"],
        ) == (
            None,
            {"current": 321, "limit": None},
            {"current": 1.25, "limit": 4.25},
            {"current": 123, "limit": 2000},
            2,
            1234,
            {"current": 2, "limit": 2},
        )
