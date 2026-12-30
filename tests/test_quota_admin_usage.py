"""ADR-099 (RS-1 lane Q): who sees remote-session usage, and how much.

- ``GET /umrs/admin/usage``: admin only (RS-0 credential), one row per
  subject and day of the proxy's ``infer_proxy`` rows at a site, with the
  subject's daily token limit from the session policy;
- ``umrs-server admin usage show`` calls it with the admin JWT and prints it;
- ``/umrs/quota/units`` gains the caller's ``sessions`` and ``tokens_today``
  poles (``limit`` null = no limit, as in the policy), ``null`` poles when
  the policy is unreadable.
"""

from __future__ import annotations

import io
import json
import time
import urllib.request
from pathlib import Path

import jwt as jose_jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import audit_events
from umrs.api.admin_usage import router as usage_router
from umrs.api.quota_status import router as quota_router
from umrs.cli.admin.main import main as admin_main

SECRET = "test-jwt-secret-not-real"


def _bearer(roles):
    claims = {"sub": "root", "roles": roles, "project_id": "ops", "exp": int(time.time()) + 600}
    return {"Authorization": "Bearer " + jose_jwt.encode(claims, SECRET, algorithm="HS256")}


class _Cursor:
    def __init__(self, pool):
        self.pool = pool
        self._result = None

    def execute(self, sql, params=None):
        self.pool.sql.append((sql, params))
        self._result = self.pool.answer(sql, params)

    def fetchall(self):
        return self._result or []

    def fetchone(self):
        return (self._result or [None])[0]

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class _Conn:
    def __init__(self, pool):
        self.pool = pool

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def cursor(self):
        return _Cursor(self.pool)

    def commit(self):
        pass


class _Pool:
    def __init__(self, rows=(), tokens=0, sessions=0, disk=0):
        self.rows = list(rows)
        self.tokens = tokens
        self.sessions = sessions
        self.disk = disk
        self.sql: list = []
        self.returned = 0

    def answer(self, sql, params=None):
        if "GROUP BY" in sql:
            if "LIMIT %s OFFSET %s" in sql:
                limit, offset = params[-2:]
                return self.rows[offset : offset + limit]
            limit = int(sql.rsplit("LIMIT ", 1)[1].strip())
            return self.rows[:limit]
        if "SUM(total_tokens)" in sql:
            return [(self.tokens,)]
        if "job_type = %s" in sql:
            return [(self.sessions,)]
        if "COUNT(*) FROM jobs" in sql:
            return [(1,)]
        if "user_disk_usage" in sql:
            return [(self.disk, 0)]
        return []

    def getconn(self):
        return _Conn(self)

    def putconn(self, _conn):
        self.returned += 1


@pytest.fixture
def audit(monkeypatch):
    sink = type("Sink", (), {"rows": [], "write": lambda self, r: self.rows.append(r)})()
    monkeypatch.setattr(audit_events, "_audit_store", sink)
    return sink


def _client(pool, monkeypatch):
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setattr("umrs.jobs.store.configured_site_name", lambda: "rccs")
    app = FastAPI()
    app.include_router(usage_router)
    app.include_router(quota_router)
    app.state.umrs_db_pool = pool
    return TestClient(app)


def _limits(user_cap=None, project_cap=None, sessions=12, usd_user=None, usd_project=None):
    def fn(_pool, *, venue, user_id, project_id=""):
        assert venue == "rccs"
        return {
            "budget": {
                "tokens_per_day_user": user_cap,
                "tokens_per_day_project": project_cap,
                "usd_per_day_user": usd_user,
                "usd_per_day_project": usd_project,
            },
            "sessions": {"concurrent_user": sessions},
        }

    return fn


ROWS = [("alice", "2026-10-23", 100, 50, 150, 3), ("bob", "2026-10-23", 10, 5, 15, 1)]


@pytest.mark.usefixtures("audit")
def test_policy_failure_clears_token_limits_on_every_row(monkeypatch):
    calls = []
    successful = _limits(user_cap=2_000_000, usd_user=4.25, usd_project=12.5)

    def fail_for_bob(*args, **kwargs):
        subject = kwargs["user_id"]
        calls.append(subject)
        if subject == "bob":
            raise RuntimeError("no rules")
        return successful(*args, **kwargs)

    monkeypatch.setattr("umrs.quotas.enforcer.policy_limits", fail_for_bob)
    rows = [ROWS[0], ("alice", "2026-10-22", 20, 10, 30, 1), ROWS[1]]
    response = _client(_Pool(rows=rows), monkeypatch).get(
        "/umrs/admin/usage", headers=_bearer(["admin"])
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["limits"] == "unavailable"
    assert calls == ["alice", "bob"]
    assert [
        (row["limit"], row["usd_per_day_user"], row["usd_per_day_project"])
        for row in body["rows"]
    ] == [(None, None, None)] * 3


def test_admin_usage_rollups_paginate_without_hard_cap():
    from umrs.api.admin_usage import usage_rows

    expected = [
        (f"user-{index % 1000:04d}", f"2026-10-{23 - index // 1000:02d}", 1, 1, 2, 1)
        for index in range(2001)
    ]
    pool = _Pool(rows=expected)

    scope, rows = usage_rows(pool, venue="rccs", days=3)

    assert scope == "user"
    assert [(row["subject"], row["day"]) for row in rows] == [
        (row[0], row[1]) for row in expected
    ]
    assert (
        len(pool.sql),
        pool.sql[0][0] == pool.sql[1][0],
        "ORDER BY 2 DESC, 1" in pool.sql[0][0],
        [pool.sql[0][1][-2:], pool.sql[1][1][-2:]],
    ) == (2, True, True, [(2000, 0), (2000, 2000)])
    assert pool.returned == 1


@pytest.mark.usefixtures("audit")
class TestAdminUsageRoute:
    def test_rows_include_usd_limits(self, monkeypatch):
        monkeypatch.setattr(
            "umrs.quotas.enforcer.policy_limits",
            _limits(user_cap=2000000, project_cap=3000000, usd_user=4.25, usd_project=12.5),
        )
        pool = _Pool(rows=ROWS)
        client = _client(pool, monkeypatch)
        user_rows = client.get("/umrs/admin/usage", headers=_bearer(["admin"])).json()["rows"]
        assert (
            user_rows[0]["limit"],
            user_rows[0]["usd_per_day_user"],
            user_rows[0]["usd_per_day_project"],
        ) == (2000000, 4.25, 12.5)

        project_rows = client.get(
            "/umrs/admin/usage?project=proj-a", headers=_bearer(["admin"])
        ).json()["rows"]
        assert (
            project_rows[0]["limit"],
            project_rows[0]["usd_per_day_user"],
            project_rows[0]["usd_per_day_project"],
        ) == (3000000, 4.25, 12.5)

        monkeypatch.setattr("umrs.quotas.enforcer.policy_limits", _limits())
        absent = client.get("/umrs/admin/usage", headers=_bearer(["admin"])).json()["rows"]
        assert [
            (row["usd_per_day_user"], row["usd_per_day_project"]) for row in absent
        ] == [(None, None), (None, None)]

        def broken(*_a, **_k):
            raise RuntimeError("no rules")

        monkeypatch.setattr("umrs.quotas.enforcer.policy_limits", broken)
        unavailable = client.get("/umrs/admin/usage", headers=_bearer(["admin"])).json()
        assert (unavailable["limits"], len(unavailable["rows"])) == ("unavailable", 2)
        assert [
            (row["usd_per_day_user"], row["usd_per_day_project"])
            for row in unavailable["rows"]
        ] == [(None, None), (None, None)]

    def test_rows_per_user_and_day_with_limits(self, monkeypatch):
        monkeypatch.setattr("umrs.quotas.enforcer.policy_limits", _limits(user_cap=2000000))
        pool = _Pool(rows=ROWS)
        res = _client(pool, monkeypatch).get("/umrs/admin/usage?days=7", headers=_bearer(["admin"]))
        assert res.status_code == 200, res.text
        body = res.json()
        assert (body["venue"], body["scope"], body["limits"]) == ("rccs", "user", "ok")
        assert body["rows"][0] == {
            "scope": "user",
            "subject": "alice",
            "day": "2026-10-23",
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "requests": 3,
            "limit": 2000000,
            "usd_per_day_user": None,
            "usd_per_day_project": None,
        }
        sql, params = next((s, p) for s, p in pool.sql if "GROUP BY" in s)
        assert "origin = 'infer_proxy'" in sql and params[:2] == ("UTC", "rccs")

    def test_project_alone_groups_by_project(self, monkeypatch):
        monkeypatch.setattr("umrs.quotas.enforcer.policy_limits", _limits(project_cap=None))
        pool = _Pool(rows=[("opossum", "2026-10-23", 1, 1, 2, 1)])
        res = _client(pool, monkeypatch).get(
            "/umrs/admin/usage?project=opossum", headers=_bearer(["admin"])
        )
        body = res.json()
        assert body["scope"] == "project" and body["rows"][0]["limit"] is None
        sql, params = next((s, p) for s, p in pool.sql if "GROUP BY" in s)
        assert sql.lstrip().startswith("SELECT project_id") and params[-3] == "opossum"

    def test_unreadable_policy_still_shows_usage(self, monkeypatch):
        def broken(*_a, **_k):
            raise RuntimeError("no rules")

        monkeypatch.setattr("umrs.quotas.enforcer.policy_limits", broken)
        res = _client(_Pool(rows=ROWS), monkeypatch).get(
            "/umrs/admin/usage", headers=_bearer(["admin"])
        )
        assert res.json()["limits"] == "unavailable" and len(res.json()["rows"]) == 2

    def test_non_admin_is_refused(self, monkeypatch):
        res = _client(_Pool(), monkeypatch).get("/umrs/admin/usage", headers=_bearer(["user"]))
        assert res.status_code == 403

    def test_no_credential_is_refused(self, monkeypatch):
        res = _client(_Pool(), monkeypatch).get("/umrs/admin/usage")
        assert res.status_code == 401


class TestQuotaUnits:
    HEADERS = {"X-User-ID": "alice", "X-Verified-Project-ID": "proj-a"}

    def test_sessions_and_tokens_poles(self, monkeypatch):
        monkeypatch.setattr(
            "umrs.quotas.enforcer.policy_limits", _limits(user_cap=2000000, sessions=12)
        )
        pool = _Pool(tokens=1234, sessions=3)
        body = _client(pool, monkeypatch).get("/umrs/quota/units", headers=self.HEADERS).json()
        assert body["sessions"] == {"current": 3, "limit": 12}
        assert body["tokens_today"] == {"current": 1234, "limit": 2000000}

    def test_unlimited_is_limit_null(self, monkeypatch):
        """ADR-099 D-1 one rule: null = no limit, on the poles too (was 0)."""
        monkeypatch.setattr(
            "umrs.quotas.enforcer.policy_limits", _limits(user_cap=None, sessions=None)
        )
        body = _client(_Pool(), monkeypatch).get("/umrs/quota/units", headers=self.HEADERS).json()
        assert body["sessions"] == {"current": 0, "limit": None}
        assert body["tokens_today"] == {"current": 0, "limit": None}

    def test_the_site_default_session_cap_reaches_the_pole(self, monkeypatch):
        """P's real site_defaults through Q's session_limits: the env default
        is the pole's limit, and 'unlimited' is null (no second parser)."""
        from umrs.session_policy import effective_limits, site_defaults

        def real(env):
            return lambda *_a, **_kw: effective_limits(
                [], venue="rccs", user_id="u", project_id="", defaults=site_defaults(env)
            )

        for env, want in (({}, 12), ({"UMRS_SESSION_CONCURRENT_PER_USER": "unlimited"}, None)):
            monkeypatch.setattr("umrs.quotas.enforcer.policy_limits", real(env))
            body = _client(_Pool(), monkeypatch).get("/umrs/quota/units", headers=self.HEADERS)
            assert body.json()["sessions"]["limit"] == want

    def test_unreadable_policy_leaves_the_poles_null(self, monkeypatch):
        def broken(*_a, **_k):
            raise RuntimeError("no rules")

        monkeypatch.setattr("umrs.quotas.enforcer.policy_limits", broken)
        body = _client(_Pool(), monkeypatch).get("/umrs/quota/units", headers=self.HEADERS).json()
        assert body["sessions"] is None and body["tokens_today"] is None
        assert body["cpu_process"]["current"] == 1  # the ADR-051 poles are untouched


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestUsageCli:
    def test_show_sends_the_admin_jwt_and_prints_the_rows(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        seen: list = []
        reply = {
            "venue": "rccs",
            "scope": "user",
            "limits": "ok",
            "rows": [
                {
                    "scope": "user",
                    "subject": "alice",
                    "day": "2026-10-23",
                    "prompt_tokens": 1000,
                    "completion_tokens": 500,
                    "total_tokens": 1500,
                    "requests": 3,
                    "limit": 2000000,
                }
            ],
        }

        def fake_urlopen(req, timeout=None):
            seen.append(req)
            return _Resp(json.dumps(reply).encode())

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        monkeypatch.setenv("UMRS_ADMIN_JWT", "aaaa.bbbb.cccc")
        monkeypatch.setenv("UMRS_BASE_URL", "http://umrs.test:8000")
        rc = admin_main(
            ["--user-files-dir", str(tmp_path), "usage", "show", "--user", "alice", "--days", "7"]
        )
        assert rc == 0
        assert seen[0].full_url == "http://umrs.test:8000/umrs/admin/usage?user=alice&days=7"
        assert seen[0].get_header("Authorization") == "Bearer aaaa.bbbb.cccc"
        out = capsys.readouterr().out
        assert "alice" in out and "1,500" in out and "2,000,000" in out

    def test_show_prints_daily_usd_limits(self, tmp_path: Path, monkeypatch, capsys):
        payload = {
            "rows": [
                {
                    "scope": "user",
                    "subject": "alice",
                    "day": "2026-10-23",
                    "prompt_tokens": 1500,
                    "completion_tokens": 500,
                    "total_tokens": 2000,
                    "requests": 7,
                    "limit": 2000000,
                    "usd_per_day_user": 12.5,
                    "usd_per_day_project": 40.0,
                },
                {
                    "scope": "project",
                    "subject": "opossum",
                    "day": "2026-10-23",
                    "prompt_tokens": 3000,
                    "completion_tokens": 1000,
                    "total_tokens": 4000,
                    "requests": 9,
                    "limit": 3000000,
                    "usd_per_day_user": 12.5,
                    "usd_per_day_project": 3.25,
                },
                {
                    "scope": "user",
                    "subject": "bob",
                    "day": "2026-10-23",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "requests": 2,
                    "limit": 1000,
                    "usd_per_day_user": None,
                    "usd_per_day_project": None,
                },
            ]
        }
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda *_a, **_k: _Resp(json.dumps(payload).encode()),
        )
        monkeypatch.setenv("UMRS_ADMIN_JWT", "aaaa.bbbb.cccc")
        monkeypatch.setenv("UMRS_BASE_URL", "http://umrs.test:8000")

        rc = admin_main(["--user-files-dir", str(tmp_path), "usage", "show"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "USER USD/DAY" in out
        assert "PROJECT USD/DAY" in out
        alice, opossum, bob = map(str.split, out.splitlines()[2:])
        assert " ".join(alice) == (
            "user alice 2026-10-23 1,500 500 2,000 7 2,000,000 12.50 40.00"
        )
        assert " ".join(opossum) == (
            "project opossum 2026-10-23 3,000 1,000 4,000 9 3,000,000 12.50 3.25"
        )
        assert " ".join(bob) == "user bob 2026-10-23 10 5 15 2 1,000 - -"

    def test_show_refuses_without_a_credential(self, tmp_path: Path, monkeypatch):
        monkeypatch.delenv("UMRS_ADMIN_JWT", raising=False)
        monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("sent"))
        with pytest.raises(SystemExit) as exc:
            admin_main(["--user-files-dir", str(tmp_path), "usage", "show"])
        assert exc.value.code == 2
