"""Durable Security Watch incidents and shadow actions (ADR-088 S-D61b).

The Postgres tests use an isolated throwaway schema and skip cleanly when no
CI/development Postgres is configured. No production table or role is touched.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.security_watch.detectors import Hit
from umrs.security_watch.incidents import IncidentStore, _json_list

MIGRATION_DIR = Path(__file__).resolve().parents[1] / "src" / "umrs" / "migrations"
MIGRATION = MIGRATION_DIR / "0153_security_incidents.sql"
ENRICHMENT_MIGRATION = MIGRATION_DIR / "0154_security_watch_enrichment.sql"


def _hit(
    *,
    group: str = "alice",
    count: int = 20,
    last_ts: float = 4_100_000_000.0,
    evidence: tuple[str, ...] = ("event-2", "event-1"),
) -> Hit:
    return Hit(
        rule_id="auth-failure-burst-surface",
        severity="medium",
        group_by="actor",
        group=group,
        count=count,
        first_ts=last_ts - 120,
        last_ts=last_ts,
        evidence_ids=evidence,
    )


def test_native_jsonb_ids_and_json_text_have_the_same_tuple_shape() -> None:
    assert _json_list(["event-1", "event-2"]) == ("event-1", "event-2")
    assert _json_list('["event-1", "event-2"]') == ("event-1", "event-2")


def test_migration_is_registered_and_incidents_hold_no_content_columns() -> None:
    from umrs import migrations

    registered = dict(migrations.get_migration_files())
    assert registered["0153"] == MIGRATION
    assert registered["0154"] == ENRICHMENT_MIGRATION
    sql = "\n".join(
        line.split("--", 1)[0] for line in MIGRATION.read_text(encoding="utf-8").splitlines()
    ).lower()
    assert "create table if not exists security_incidents" in sql
    assert "create table if not exists security_watch_actions" in sql
    assert "mode = 'shadow'" in sql
    for forbidden in ("prompt", "request_body", "response_body", "token", "raw_text"):
        assert forbidden not in sql


@pytest.fixture
def incident_pg() -> Any:
    psycopg2 = pytest.importorskip("psycopg2")
    dsn = os.environ.get("DATABASE_URL")
    if not dsn and os.environ.get("POSTGRES_HOST"):
        dsn = (
            "postgresql://"
            f"{os.environ.get('POSTGRES_USER', 'postgres')}:{os.environ.get('POSTGRES_PASSWORD', '')}"
            f"@{os.environ['POSTGRES_HOST']}:{os.environ.get('POSTGRES_PORT', '5432')}"
            f"/{os.environ.get('POSTGRES_DB', 'umrs')}"
        )
    if not dsn:
        pytest.skip("needs Postgres (CI shape: POSTGRES_* or DATABASE_URL)")
    try:
        conn = psycopg2.connect(dsn)
    except psycopg2.Error as exc:
        pytest.skip(f"Postgres unavailable: {exc}")
    schema = f"sw_{uuid.uuid4().hex}"
    with conn.cursor() as cur:
        cur.execute(f'CREATE SCHEMA "{schema}"')
        cur.execute(f'SET search_path TO "{schema}"')
        for path in (MIGRATION, ENRICHMENT_MIGRATION):
            migration = path.read_text(encoding="utf-8")
            cur.execute(migration)
            cur.execute(migration)  # migrations are idempotent; SQL errors fail, not skip
    conn.commit()
    yield conn, schema
    with conn.cursor() as cur:
        cur.execute("SET search_path TO public")
        cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    conn.commit()
    conn.close()


def test_incident_upsert_dedups_by_day_and_never_lowers_severity(incident_pg: Any) -> None:
    conn, _schema = incident_pg
    store = IncidentStore(conn)
    first, created = store.record_hit(
        venue="rccs", rules_version="v1", hit=_hit(), now=4_100_000_010.0
    )
    assert (created, first.group, first.observation_count) == (True, "alice", 1)

    changed = _hit(count=30, evidence=("event-3", "event-1"))
    second, created = store.record_hit(
        venue="rccs", rules_version="v2", hit=changed, now=4_100_000_020.0
    )
    assert (
        created,
        second.incident_id,
        second.observation_count,
        second.event_count,
        second.rules_version,
        set(second.evidence_ids),
    ) == (
        False,
        first.incident_id,
        2,
        30,
        "v2",
        {"event-1", "event-2", "event-3"},
    )
    assert store.get(first.incident_id) == second

    later = store.record_hit(
        venue="rccs",
        rules_version="v2",
        hit=_hit(last_ts=4_100_086_401.0),
        now=4_100_086_410.0,
    )
    assert (later[1], later[0].incident_id != first.incident_id) == (True, True)


def test_shadow_action_is_idempotent_and_listable(incident_pg: Any) -> None:
    conn, _schema = incident_pg
    store = IncidentStore(conn)
    incident, _created = store.record_hit(venue="rccs", rules_version="v1", hit=_hit())
    first, created = store.record_shadow_action(
        incident=incident,
        action="revoke_zmq_session",
        target_id="session-1",
        now=4_100_000_010.0,
    )
    assert created is True
    assert first.mode == "shadow"
    duplicate, created = store.record_shadow_action(
        incident=incident,
        action="revoke_zmq_session",
        target_id="session-1",
        now=4_100_000_020.0,
    )
    assert created is False
    assert duplicate.action_id == first.action_id
    assert store.actions_for(incident.incident_id) == [first]


def test_incident_list_filters_and_redacted_group(incident_pg: Any) -> None:
    conn, _schema = incident_pg
    store = IncidentStore(conn)
    incident, _created = store.record_hit(
        venue="rccs", rules_version="v1", hit=_hit(group="10.0.0.1")
    )
    assert incident.group == "<redacted>"
    assert store.list(venue="rccs", rule_id=incident.rule_id) == [incident]
    assert store.list(venue="other") == []
    assert store.list(severity="critical") == []


def _record_page_incidents(store: IncidentStore) -> list[Any]:
    incidents = []
    for index in range(4):
        incident, created = store.record_hit(
            venue="rccs",
            rules_version="v1",
            hit=_hit(group=f"page-{index}", last_ts=4_100_000_000.0 + index),
        )
        assert created is True
        incidents.append(incident)
    return incidents


def test_incident_list_pages_older_rows_with_offset(incident_pg: Any) -> None:
    conn, _schema = incident_pg
    store = IncidentStore(conn)
    incidents = _record_page_incidents(store)

    expected = [
        incident.incident_id
        for incident in sorted(incidents, key=lambda item: (-item.last_seen, item.incident_id))
    ]
    first = store.list(limit=2)
    second = store.list(limit=2, offset=2)

    assert [incident.incident_id for incident in first] == expected[:2]
    assert [incident.incident_id for incident in second] == expected[2:]
    assert {incident.incident_id for incident in first}.isdisjoint(
        incident.incident_id for incident in second
    )


def _verdict(*, severity: str = "low", needs_human: bool = True) -> Any:
    return SimpleNamespace(
        misuse="unknown",
        severity=severity,
        needs_human=needs_human,
        scores={"needs_human": {"false": 0.1, "true": 0.9}},
        model_role="svc-decision",
        model_id="decision-test",
    )


def _report(*, summary: str = "Bounded report") -> Any:
    return SimpleNamespace(
        summary=summary,
        who_ids=("alice",),
        evidence_ids=("event-1",),
        limitations=("loki_unavailable",),
        recommended_tier="T0",
        model_role="svc-fast",
        model_id="investigator-test",
    )


def test_triage_claims_once_and_never_lowers_severity(incident_pg: Any) -> None:
    conn, _schema = incident_pg
    store = IncidentStore(conn)
    incident, _created = store.record_hit(venue="rccs", rules_version="v1", hit=_hit())

    assert store.begin_triage(incident.incident_id, now=10.0) is True
    assert store.begin_triage(incident.incident_id, now=11.0) is False
    assessed = store.complete_triage(incident.incident_id, verdict=_verdict(), now=12.0)
    assert assessed is not None
    assert assessed.severity == "medium"
    assert assessed.tier == "T0"
    state = store.enrichment_for(incident.incident_id)
    assert state is not None
    assert (state.triage_state, state.triage_needs_human) == ("completed", True)


def test_investigation_claims_once_and_preserves_response_tier(incident_pg: Any) -> None:
    conn, _schema = incident_pg
    store = IncidentStore(conn)
    incident, _created = store.record_hit(venue="rccs", rules_version="v1", hit=_hit())
    assert store.begin_triage(incident.incident_id, now=10.0)
    store.complete_triage(incident.incident_id, verdict=_verdict(), now=12.0)

    assert store.begin_investigation(incident.incident_id, evidence_source="audit_events", now=13.0)
    assert not store.begin_investigation(
        incident.incident_id, evidence_source="audit_events", now=14.0
    )
    store.complete_investigation(incident.incident_id, report=_report(), now=15.0)
    state = store.enrichment_for(incident.incident_id)
    assert state is not None
    assert (
        state.investigation_state,
        state.investigation_recommended_tier,
        state.investigation_summary,
        store.get(incident.incident_id).tier,
    ) == ("completed", "T2", "Bounded report", "T0")


def test_investigation_before_triage_still_upgrades_recommendation(incident_pg: Any) -> None:
    conn, _schema = incident_pg
    store = IncidentStore(conn)
    incident, _created = store.record_hit(venue="rccs", rules_version="v1", hit=_hit())
    assert store.begin_triage(incident.incident_id, now=10.0)
    assert store.begin_investigation(incident.incident_id, evidence_source="audit_events", now=11.0)
    store.complete_investigation(incident.incident_id, report=_report(), now=12.0)
    before = store.enrichment_for(incident.incident_id)
    assert before is not None and before.investigation_recommended_tier == "T0"
    store.complete_triage(incident.incident_id, verdict=_verdict(), now=13.0)
    after = store.enrichment_for(incident.incident_id)
    assert after is not None and after.investigation_recommended_tier == "T2"
    assert after.triage_needs_human is True


def test_enrichment_failure_states_are_terminal_and_bounded(incident_pg: Any) -> None:
    conn, _schema = incident_pg
    store = IncidentStore(conn)
    incident, _created = store.record_hit(venue="rccs", rules_version="v1", hit=_hit())

    assert store.begin_triage(incident.incident_id, now=10.0)
    store.fail_triage(incident.incident_id, reason="models_unavailable", now=11.0)
    assert store.begin_investigation(incident.incident_id, evidence_source="audit_events", now=12.0)
    with pytest.raises(ValueError, match="2000"):
        store.complete_investigation(
            incident.incident_id, report=_report(summary="x" * 2001), now=13.0
        )
    store.fail_investigation(incident.incident_id, reason="investigation_unavailable", now=14.0)

    state = store.enrichment_for(incident.incident_id)
    assert state is not None
    assert state.triage_state == "rules_only"
    assert state.triage_error == "models_unavailable"
    assert state.investigation_state == "unavailable"
    assert state.investigation_summary is None
    assert not store.begin_investigation(
        incident.incident_id, evidence_source="audit_events", now=15.0
    )
