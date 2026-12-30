"""Admin-only Security Watch incident read surface (ADR-088 S-D61b)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.rs0_auth_helpers import SECRET, _bearer
from umrs.api import audit_events, security_incidents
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


class _IncidentListing:
    def __init__(self, incidents: list[Incident]) -> None:
        self._incidents = incidents

    def list(
        self,
        *,
        venue: str = "",
        rule_id: str = "",
        severity: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> list[Incident]:
        rows = [
            incident
            for incident in self._incidents
            if (not venue or incident.venue == venue)
            and (not rule_id or incident.rule_id == rule_id)
            and (not severity or incident.severity == severity)
        ]
        rows.sort(key=lambda incident: (-incident.last_seen, incident.incident_id))
        return rows[offset : offset + limit]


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


def _offset_incidents() -> list[Incident]:
    base = _incident()
    incidents = [
        replace(base, incident_id=f"incident:{index}", last_seen=float(index))
        for index in (40, 30, 20, 10)
    ]
    incidents.extend(
        [
            replace(
                base,
                incident_id="incident:wrong-venue",
                venue="other",
                last_seen=100.0,
            ),
            replace(
                base,
                incident_id="incident:wrong-severity",
                severity="critical",
                last_seen=90.0,
            ),
            replace(
                base,
                incident_id="incident:wrong-rule",
                rule_id="rule-two",
                last_seen=80.0,
            ),
        ]
    )
    return incidents


def _assert_incident_page(response: Any, expected_ids: list[str]) -> list[dict[str, Any]]:
    assert response.status_code == 200, response.text
    body = response.json()
    rows = body["incidents"]
    assert body["count"] == len(expected_ids)
    assert [row["incident_id"] for row in rows] == expected_ids
    assert all("enrichment" not in row for row in rows)
    return rows


def test_admin_lists_security_incidents_by_offset(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    incidents = _offset_incidents()
    listing = _IncidentListing(incidents)
    monkeypatch.setattr(security_incidents, "_store", lambda _request: listing)

    query = "/umrs/admin/security/incidents?venue=rccs&severity=high&rule_id=rule-one&limit=2"
    first = client.get(query, headers=_bearer())
    second = client.get(f"{query}&offset=2", headers=_bearer())

    first_rows = _assert_incident_page(first, ["incident:40", "incident:30"])
    second_rows = _assert_incident_page(second, ["incident:20", "incident:10"])
    assert {row["incident_id"] for row in first_rows}.isdisjoint(
        row["incident_id"] for row in second_rows
    )

    negative = client.get(f"{query}&offset=-1", headers=_bearer())
    assert negative.status_code == 422
