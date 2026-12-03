"""Admin-only Security Watch incident read surface (ADR-088 S-D61b)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.test_rs0_admin_sessions import SECRET, _bearer
from umrs.api import audit_events
from umrs.api.security_incidents import router
from umrs.security_watch.incidents import Incident, ShadowAction


@dataclass
class _Pool:
    conn: Any

    def getconn(self) -> Any:
        return self.conn

    def putconn(self, conn: Any, close: bool = False) -> None:
        del conn, close


def _incident() -> Incident:
    return Incident(
        incident_id="incident:one",
        venue="rccs",
        rule_id="rule-one",
        rules_version="v1",
        severity="high",
        group_by="actor",
        group="alice",
        event_count=2,
        observation_count=1,
        first_seen=1.0,
        last_seen=2.0,
        evidence_ids=("event-1",),
        incident_day="1970-01-01",
        created_ts=2.0,
    )


class _Conn:
    closed = 0

    def cursor(self) -> _Cursor:
        return _Cursor()

    def rollback(self) -> None:
        return None

    def commit(self) -> None:
        return None

    def get_transaction_status(self) -> int:
        return 0


class _Cursor:
    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def close(self) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.sql, self.params = sql, params

    def fetchone(self) -> tuple[Any, ...]:
        if "triage_state" in self.sql:
            return (
                "incident:one",
                "completed",
                "unknown",
                "high",
                True,
                {},
                "svc-chat",
                "chat-test",
                None,
                5.0,
                "completed",
                "audit_events",
                "redacted summary",
                ["alice"],
                ["event-1"],
                ["loki_unavailable"],
                "T2",
                "svc-fast",
                "fast-test",
                None,
                6.0,
            )
        row = _incident()
        return (
            row.incident_id,
            row.venue,
            row.rule_id,
            row.rules_version,
            row.severity,
            row.group_by,
            row.group,
            row.event_count,
            row.observation_count,
            row.first_seen,
            row.last_seen,
            list(row.evidence_ids),
            row.incident_day,
            row.created_ts,
            row.tier,
        )

    def fetchall(self) -> list[tuple[Any, ...]]:
        one = self.fetchone()
        action = ShadowAction(
            action_id="action:one",
            incident_id="incident:one",
            rule_id="rule-one",
            action="revoke_zmq_session",
            target_id="session-1",
            created_ts=3.0,
        )
        if "FROM security_watch_actions" in self.sql:
            return [
                (
                    action.action_id,
                    action.incident_id,
                    action.rule_id,
                    action.action,
                    action.target_id,
                    action.mode,
                    action.created_ts,
                )
            ]
        return [one]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setattr(audit_events, "_audit_store", None)
    app = FastAPI()
    app.include_router(router)
    app.state.umrs_db_pool = _Pool(_Conn())
    return TestClient(app)


def test_non_admin_cannot_read_incidents(client: TestClient) -> None:
    user = _bearer("mallory", ["user"])
    assert client.get("/umrs/admin/security/incidents", headers=user).status_code == 403
    assert (
        client.get("/umrs/admin/security/incidents/incident:one", headers=user).status_code == 403
    )


def test_admin_reads_ids_only_incident_and_shadow_actions(client: TestClient) -> None:
    response = client.get("/umrs/admin/security/incidents/incident:one", headers=_bearer())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["incident_id"] == "incident:one"
    assert body["evidence_ids"] == ["event-1"]
    assert body["shadow_actions"][0]["mode"] == "shadow"
    assert body["shadow_actions"][0]["target_id"] == "session-1"
    assert "description" not in body and "prompt" not in body


def test_admin_reads_enrichment_only_on_detail(client: TestClient) -> None:
    response = client.get("/umrs/admin/security/incidents/incident:one", headers=_bearer())
    assert response.status_code == 200, response.text
    enrichment = response.json()["enrichment"]
    assert enrichment["triage"]["state"] == "completed"
    assert enrichment["investigation"]["recommended_tier"] == "T2"

    listing = client.get("/umrs/admin/security/incidents", headers=_bearer()).json()
    assert "enrichment" not in listing["incidents"][0]


def test_admin_lists_with_bounded_limit(client: TestClient) -> None:
    response = client.get(
        "/umrs/admin/security/incidents?venue=rccs&severity=high&limit=1000",
        headers=_bearer(),
    )
    assert response.status_code == 200, response.text
    assert response.json()["count"] == 1
    bad = client.get("/umrs/admin/security/incidents?severity=urgent", headers=_bearer())
    assert bad.status_code == 400
