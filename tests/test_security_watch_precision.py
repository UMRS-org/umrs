"""Human labels on shadow actions and measured precision (ADR-088 W3 precondition).

Route and arithmetic tests are hermetic. The store tests use an isolated
throwaway Postgres schema and skip cleanly when no CI/development Postgres is
configured. No production table or role is touched.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.rs0_auth_helpers import SECRET, _bearer
from tests.test_security_watch_read_tools import _Connection, _tools
from umrs.admin import venue_admin
from umrs.api import security_incidents as api
from umrs.security_watch import precision, read_tools
from umrs.security_watch.detectors import Hit
from umrs.security_watch.incidents import (
    ACTIONS,
    ActionLabel,
    IncidentStore,
    LabelCounts,
    clean_label_note,
)

from umrs_protocol.handshake_hmac import sign_claims

BASE = "/umrs/admin/security"
LABEL_URL = f"{BASE}/incidents/incident:one/actions/action:one/label"
LABELS_URL = f"{BASE}/incidents/incident:one/labels"
PRECISION_URL = f"{BASE}/precision"
HMAC_SECRET = "lane-test-handshake-secret"
DAY = 86400.0
NOW = 4_100_000_000.0
WATCH_DIR = Path(precision.__file__).resolve().parent
MIGRATIONS = WATCH_DIR.parent / "migrations"
LABEL_MIGRATION = MIGRATIONS / "0175_security_watch_action_labels.sql"
#: Everything the watch's own model path is made of: none may know a label.
MODEL_PATH_MODULES = (
    "read_tools.py",
    "model_contract.py",
    "enrichment.py",
    "runner.py",
    "sinks.py",
    "detectors.py",
    "redaction.py",
    "rules.py",
    "__init__.py",
)
LABEL_NAMES = (
    "security_watch_action_labels",
    "ActionLabel",
    "LabelCounts",
    "label_action",
    "labels_for",
    "label_counts",
    "security_watch.precision",
    "precision_report",
)


# ── a store double for the route tests ─────────────────────────────────────


class _Store:
    def __init__(self) -> None:
        self.labels: list[ActionLabel] = []
        self.counts: list[LabelCounts] = []
        self.known = {("incident:one", "action:one")}

    def label_action(self, **kw: Any) -> ActionLabel | None:
        if (kw["incident_id"], kw["action_id"]) not in self.known:
            return None
        label = ActionLabel(
            label_id=f"label:{len(self.labels) + 1}",
            action_id=kw["action_id"],
            incident_id=kw["incident_id"],
            verdict=kw["verdict"],
            labelled_by=kw["labelled_by"],
            labelled_ts=NOW,
            note=clean_label_note(kw["note"]),
        )
        self.labels.append(label)
        return label

    def labels_for(self, incident_id: str) -> list[ActionLabel]:
        return [label for label in self.labels if label.incident_id == incident_id]

    def label_counts(self, *, venue: str = "") -> list[LabelCounts]:
        del venue
        return list(self.counts)


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> _Store:
    fake = _Store()
    monkeypatch.setattr(api, "_store", lambda _request: fake)
    return fake


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, store: _Store) -> TestClient:
    del store
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", HMAC_SECRET)
    monkeypatch.delenv("UMRS_VENUE_ADMIN", raising=False)
    monkeypatch.delenv("UMRS_AUTH_MODE", raising=False)
    monkeypatch.setattr(api, "precision_report", _report_with_watch_on)
    app = FastAPI()
    app.include_router(api.router)
    return TestClient(app)


def _report_with_watch_on(store: Any, *, venue: str = "") -> dict[str, Any]:
    return precision.precision_report(store, venue=venue, now=NOW, watch_on=True)


def _headers(user: str, *, admin: bool, signed: bool = True) -> dict[str, str]:
    headers = {
        "x-user-id": user,
        "x-verified-project-id": "ops",
        "x-verified-is-admin": "true" if admin else "false",
    }
    if signed:
        headers["x-verified-hmac"] = sign_claims(HMAC_SECRET, user, "ops", admin)
    return headers


def _eligible(report: dict[str, Any]) -> list[str]:
    return [row["action"] for row in report["actions"] if row["eligible"]]


def _all_routes(client: TestClient, headers: dict[str, str]) -> list[int]:
    return [
        client.post(LABEL_URL, json={"verdict": "correct"}, headers=headers).status_code,
        client.get(LABELS_URL, headers=headers).status_code,
        client.get(PRECISION_URL, headers=headers).status_code,
    ]


# ── who may label ──────────────────────────────────────────────────────────


def test_admin_labels_an_action_and_the_server_names_who_and_when(
    client: TestClient, store: _Store
) -> None:
    response = client.post(
        LABEL_URL, json={"verdict": "wrong", "note": "a test login"}, headers=_bearer("root")
    )
    assert response.status_code == 201, response.text
    assert response.json() == {
        "label_id": "label:1",
        "action_id": "action:one",
        "incident_id": "incident:one",
        "verdict": "wrong",
        "labelled_by": "root",
        "labelled_ts": NOW,
        "note": "a test login",
    }
    assert [label.verdict for label in store.labels] == ["wrong"]


@pytest.mark.parametrize(
    "roles",
    [["user"], ["owner"], ["project_owner"], ["security-watch-reader"], ["umrs_audit_reader"]],
)
def test_user_project_owner_and_the_watch_reader_role_are_refused(
    client: TestClient, store: _Store, roles: list[str]
) -> None:
    assert _all_routes(client, _bearer("mallory", roles)) == [403, 403, 403]
    assert store.labels == []


def test_no_credential_is_refused(client: TestClient, store: _Store) -> None:
    assert _all_routes(client, {}) == [401, 401, 401]
    assert store.labels == []


@pytest.mark.parametrize("mode", ["strict", "mvp"])
def test_a_forwarded_admin_flag_alone_is_refused_in_every_trust_mode(
    client: TestClient, store: _Store, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """In ``mvp`` the two read routes of S-D61b honour an unsigned admin flag."""
    monkeypatch.setenv("UMRS_AUTH_MODE", mode)
    unsigned = _headers("mallory", admin=True, signed=False)
    assert _all_routes(client, unsigned) == [401, 401, 401]
    forged = {**unsigned, "x-verified-hmac": "deadbeef"}
    assert _all_routes(client, forged) == [401, 401, 401]
    assert store.labels == []


def test_a_signature_for_a_plain_user_does_not_carry_the_admin_flag(
    client: TestClient, store: _Store
) -> None:
    flipped = _headers("mallory", admin=False)
    flipped["x-verified-is-admin"] = "true"
    assert _all_routes(client, flipped) == [401, 401, 401]
    assert _all_routes(client, _headers("mallory", admin=False)) == [403, 403, 403]
    assert store.labels == []


def test_a_signed_gateway_admin_may_label(client: TestClient, store: _Store) -> None:
    headers = _headers("root", admin=True)
    assert _all_routes(client, headers) == [201, 200, 200]
    assert store.labels[0].labelled_by == "root"


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        (venue_admin.USER, [403, 403, 403]),
        (venue_admin.ABSENT, [403, 403, 403]),
        (venue_admin.DISABLED, [403, 403, 403]),
        (venue_admin.UNKNOWN, [503, 503, 503]),
        (venue_admin.ADMIN, [201, 200, 200]),
    ],
)
def test_the_venue_rule_is_enforced_on_the_route_for_a_signed_identity(
    client: TestClient,
    store: _Store,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    expected: list[int],
) -> None:
    """The app here has no venue middleware: the route must refuse by itself."""
    monkeypatch.setenv("UMRS_VENUE_ADMIN", "enforce")
    monkeypatch.setattr(venue_admin, "venue_role", lambda _identity: role)
    assert _all_routes(client, _headers("root", admin=True)) == expected
    assert len(store.labels) == (1 if role == venue_admin.ADMIN else 0)


def test_the_venue_rule_refuses_an_admin_token_without_the_venue_role(
    client: TestClient, store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UMRS_VENUE_ADMIN", "enforce")
    monkeypatch.setattr(venue_admin, "venue_role", lambda _identity: venue_admin.USER)
    assert _all_routes(client, _bearer("root")) == [403, 403, 403]
    assert store.labels == []


# ── what a label may say ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "body",
    [
        {"verdict": "correct", "labelled_by": "someone-else"},
        {"verdict": "correct", "labelled_ts": 1.0},
        {"verdict": "correct", "label_id": "label:chosen"},
        {"verdict": "correct", "eligible": True},
        {"verdict": "true_positive"},
        {"verdict": ""},
        {"note": "no verdict"},
        {"verdict": "correct", "note": "x" * 501},
    ],
)
def test_a_body_cannot_name_who_when_or_an_unknown_verdict(
    client: TestClient, store: _Store, body: dict[str, Any]
) -> None:
    response = client.post(LABEL_URL, json=body, headers=_bearer())
    assert response.status_code == 422, response.text
    assert store.labels == []


def test_an_action_of_another_incident_is_not_found(client: TestClient, store: _Store) -> None:
    url = f"{BASE}/incidents/incident:two/actions/action:one/label"
    response = client.post(url, json={"verdict": "correct"}, headers=_bearer())
    assert response.status_code == 404
    assert store.labels == []


def test_label_text_passes_the_redactor(client: TestClient) -> None:
    secret = "sk-" + "a" * 40
    note = f"seen from 192.0.2.7 by eve@example.org with token={secret} Bearer abc.def-123"
    response = client.post(LABEL_URL, json={"verdict": "unclear", "note": note}, headers=_bearer())
    stored = response.json()["note"]
    for leaked in ("192.0.2.7", "eve@example.org", secret, "abc.def-123"):
        assert leaked not in stored
    assert "<ip>" in stored and "<redacted>" in stored


def test_a_note_is_bounded_before_and_after_redaction() -> None:
    assert clean_label_note(None) == ""
    assert clean_label_note("  plain\x00text  ") == "plain text"
    with pytest.raises(ValueError, match="500"):
        clean_label_note("x" * 501)
    grown = clean_label_note("k=v " * 125)
    assert len(grown) <= 500


def test_a_second_label_is_added_and_both_are_listed(client: TestClient) -> None:
    for verdict in ("wrong", "correct"):
        client.post(LABEL_URL, json={"verdict": verdict}, headers=_bearer())
    listed = client.get(LABELS_URL, headers=_bearer()).json()
    assert [row["verdict"] for row in listed["labels"]] == ["wrong", "correct"]
    assert listed["count"] == 2


@pytest.mark.parametrize("method", ["put", "patch", "delete"])
def test_there_is_no_route_that_edits_or_deletes_a_label(client: TestClient, method: str) -> None:
    for url in (LABEL_URL, LABELS_URL, f"{LABELS_URL}/label:1", f"{LABEL_URL}/label:1"):
        response = getattr(client, method)(url, headers=_bearer())
        assert response.status_code in (404, 405), (method, url)


def test_a_label_writes_no_audit_event_and_no_notification(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watch's model reads audit events: a verdict must never be in one."""
    from umrs import platform_notifications
    from umrs.api import audit_events
    from umrs.audit import security_events

    said: list[Any] = []
    monkeypatch.setattr(security_events, "emit_security", lambda *a, **_k: said.append(a))
    monkeypatch.setattr(audit_events, "emit_audit", lambda *a, **_k: said.append(a))
    monkeypatch.setattr(platform_notifications, "notify", lambda *_a, **k: said.append(k))
    response = client.post(LABEL_URL, json={"verdict": "correct"}, headers=_bearer())
    assert response.status_code == 201
    assert said == []


# ── the watch's own model never sees a label ───────────────────────────────


@pytest.mark.parametrize("module", MODEL_PATH_MODULES)
def test_no_module_on_the_model_path_names_a_label(module: str) -> None:
    source = (WATCH_DIR / module).read_text(encoding="utf-8")
    assert [name for name in LABEL_NAMES if name in source] == []


def test_the_read_tools_offer_no_label_tool_and_query_no_label_table() -> None:
    assert not [name for name in read_tools.TOOL_NAMES if "label" in name or "precision" in name]
    conn = _Connection()
    tools = _tools("audit_events", conn, None)
    answers = [tools.initial_evidence()]
    for name in ("label_action", "labels_for", "precision"):
        answers.append(tools.dispatch(name, {"verdict": "correct", "action_id": "action:one"}))
    assert answers[1:] == [{"status": "error", "reason": "unknown_tool"}] * 3
    assert "label" not in json.dumps([answers, [call[0] for call in conn.calls]]).lower()


def test_the_migration_grants_nothing_and_shuts_out_the_watch_reader() -> None:
    from umrs import migrations

    assert dict(migrations.get_migration_files())[LABEL_MIGRATION.name[:4]] == LABEL_MIGRATION
    sql = "\n".join(
        line.split("--", 1)[0] for line in LABEL_MIGRATION.read_text(encoding="utf-8").splitlines()
    ).lower()
    assert "grant " not in sql
    assert "revoke all on table security_watch_action_labels from umrs_audit_reader" in sql
    assert "before update or delete on security_watch_action_labels" in sql
    assert "before truncate on security_watch_action_labels" in sql
    for forbidden in ("alter table security_incidents", "alter table security_watch_actions"):
        assert forbidden not in sql


# ── the three numbers ──────────────────────────────────────────────────────


def _counts(
    *,
    would_be: int = 10,
    days: float = 14.0,
    correct: int = 9,
    wrong: int = 1,
    unclear: int = 0,
    now: float = NOW,
) -> LabelCounts:
    return LabelCounts(
        action="disable_trigger",
        would_be_actions=would_be,
        first_shadow_ts=now - days * DAY,
        last_shadow_ts=now - DAY,
        correct=correct,
        wrong=wrong,
        unclear=unclear,
    )


def _measure(watch_on: bool = True, **kw: Any) -> precision.ActionPrecision:
    return precision.measure(_counts(**kw), now=NOW, watch_on=watch_on)


def test_the_three_numbers_met_exactly_are_eligible() -> None:
    row = _measure()
    assert (row.eligible, row.blockers, row.precision, row.shadow_days) == (True, (), 0.9, 14.0)
    assert row.as_dict()["labelled"] == 10


@pytest.mark.parametrize(
    ("change", "blocker"),
    [
        ({"days": 13.9}, precision.TOO_FEW_SHADOW_DAYS),
        ({"would_be": 9, "correct": 9, "wrong": 0}, precision.TOO_FEW_ACTIONS),
        ({"correct": 8, "wrong": 2}, precision.PRECISION_TOO_LOW),
        ({"would_be": 100, "correct": 89, "wrong": 11}, precision.PRECISION_TOO_LOW),
        ({"would_be": 10, "correct": 1, "wrong": 0}, precision.TOO_FEW_JUDGED),
        ({"would_be": 50, "correct": 9, "wrong": 0, "unclear": 41}, precision.TOO_FEW_JUDGED),
    ],
)
def test_one_number_short_is_not_eligible(change: dict[str, Any], blocker: str) -> None:
    row = _measure(**change)
    assert not row.eligible
    assert blocker in row.blockers


def test_unclear_is_left_out_of_precision() -> None:
    row = _measure(would_be=40, correct=18, wrong=2, unclear=20)
    assert (row.precision, row.eligible, row.labelled) == (0.9, True, 40)
    none = _measure(would_be=40, correct=0, wrong=0, unclear=40)
    assert (none.precision, none.eligible) == (None, False)


def test_nothing_is_eligible_while_the_watch_is_off() -> None:
    row = _measure(watch_on=False, would_be=200, days=90.0, correct=200, wrong=0)
    assert not row.eligible
    assert row.blockers == (precision.WATCH_OFF,)


def test_every_action_type_is_reported_and_an_unknown_one_is_dropped() -> None:
    rows = precision.measure_all(
        [_counts(), LabelCounts(action="revoke_user", would_be_actions=99, correct=99)],
        now=NOW,
        watch_on=True,
    )
    assert [row.action for row in rows] == sorted(ACTIONS)
    assert [row.action for row in rows if row.eligible] == ["disable_trigger"]
    empty = next(row for row in rows if row.action == "revoke_job_leases")
    assert (empty.would_be_actions, empty.shadow_days, empty.precision) == (0, 0.0, None)


def test_a_first_action_in_the_future_gives_no_shadow_days() -> None:
    assert _measure(days=-30.0).shadow_days == 0.0


@pytest.mark.parametrize(
    ("switch", "extra", "expected"),
    [
        ("on", {}, True),
        ("off", {}, False),
        ("0", {}, False),
        ("maybe", {}, False),
        ("on", {"security_watch": {"enabled": False}}, False),
        ("on", {"security_watch": {"surprise": 1}}, False),
    ],
)
def test_the_kill_switch_and_the_site_file_decide_whether_the_watch_is_on(
    monkeypatch: pytest.MonkeyPatch, switch: str, extra: dict[str, Any], expected: bool
) -> None:
    from umrs.orchestrator import site_config

    monkeypatch.setattr(site_config, "load_site_config", lambda: SimpleNamespace(extra=extra))
    assert precision.watch_is_on({"UMRS_SECURITY_WATCH": switch}) is expected


def test_an_unreadable_site_file_counts_as_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from umrs.orchestrator import site_config

    def missing() -> Any:
        raise FileNotFoundError("no site file")

    monkeypatch.setattr(site_config, "load_site_config", missing)
    assert precision.watch_is_on({"UMRS_SECURITY_WATCH": "on"}) is False


def test_the_precision_route_reports_the_numbers(client: TestClient, store: _Store) -> None:
    store.counts = [_counts()]
    body = client.get(f"{PRECISION_URL}?venue=site-a", headers=_bearer()).json()
    assert body["venue"] == "site-a"
    assert body["thresholds"] == {"shadow_days": 14, "would_be_actions": 10, "precision": 0.9}
    assert _eligible(body) == ["disable_trigger"]


def test_the_precision_route_is_never_eligible_with_the_kill_switch_off(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    from umrs.orchestrator import site_config

    store.counts = [_counts(would_be=200, days=90.0, correct=200, wrong=0, now=time.time())]
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setenv("UMRS_SECURITY_WATCH", "off")
    monkeypatch.setattr(site_config, "load_site_config", lambda: SimpleNamespace(extra={}))
    app = FastAPI()
    app.include_router(api.router)
    body = TestClient(app).get(PRECISION_URL, headers=_bearer()).json()
    assert body["watch_on"] is False
    assert _eligible(body) == []
    monkeypatch.setenv("UMRS_SECURITY_WATCH", "on")
    again = TestClient(app).get(PRECISION_URL, headers=_bearer()).json()
    assert _eligible(again) == ["disable_trigger"]


# ── the printer ────────────────────────────────────────────────────────────


@pytest.fixture
def printer(store: _Store, monkeypatch: pytest.MonkeyPatch) -> _Store:
    from umrs.shared import pg

    store.counts = [_counts(days=20.0, now=time.time())]
    monkeypatch.setattr(pg, "get_default_sync_pool", lambda: object())
    monkeypatch.setattr(precision, "IncidentStore", lambda **_kw: store)
    monkeypatch.setattr(precision, "watch_is_on", lambda: True)
    return store


def test_the_printer_prints_the_same_read_as_json(
    printer: _Store, capsys: pytest.CaptureFixture[str]
) -> None:
    assert precision.main(["--json", "--venue", "site-a"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == precision.precision_report(
        printer, venue="site-a", now=printed["generated_ts"], watch_on=True
    )
    assert _eligible(printed) == ["disable_trigger"]


def test_the_printer_prints_a_table(printer: _Store, capsys: pytest.CaptureFixture[str]) -> None:
    del printer
    assert precision.main([]) == 0
    table = capsys.readouterr().out.splitlines()
    line = next(row for row in table if row.startswith("disable_trigger"))
    assert line.split() == ["disable_trigger", "20.0", "10", "10", "9/1/0", "0.90", "yes", "-"]
    assert "watch: on; venue: (all)" in table


def test_the_printer_without_a_database_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from umrs.shared import pg

    monkeypatch.setattr(pg, "get_default_sync_pool", lambda: None)
    assert precision.main([]) == 2
    assert "no database configured" in capsys.readouterr().err


# ── the store, on Postgres ─────────────────────────────────────────────────


def _dsn() -> str:
    dsn = os.environ.get("DATABASE_URL", "")
    if not dsn and os.environ.get("POSTGRES_HOST"):
        dsn = (
            "postgresql://"
            f"{os.environ.get('POSTGRES_USER', 'postgres')}:{os.environ.get('POSTGRES_PASSWORD', '')}"
            f"@{os.environ['POSTGRES_HOST']}:{os.environ.get('POSTGRES_PORT', '5432')}"
            f"/{os.environ.get('POSTGRES_DB', 'umrs')}"
        )
    return dsn


@pytest.fixture
def label_pg() -> Any:
    psycopg2 = pytest.importorskip("psycopg2")
    dsn = _dsn()
    if not dsn:
        pytest.skip("needs Postgres (CI shape: POSTGRES_* or DATABASE_URL)")
    try:
        conn = psycopg2.connect(dsn)
    except psycopg2.Error as exc:
        pytest.skip(f"Postgres unavailable: {exc}")
    schema = f"swl_{uuid.uuid4().hex}"
    with conn.cursor() as cur:
        cur.execute(f'CREATE SCHEMA "{schema}"')
        cur.execute(f'SET search_path TO "{schema}"')
        for name in ("0153_security_incidents.sql", "0154_security_watch_enrichment.sql"):
            cur.execute((MIGRATIONS / name).read_text(encoding="utf-8"))
        migration = LABEL_MIGRATION.read_text(encoding="utf-8")
        cur.execute(migration)
        cur.execute(migration)  # idempotent; SQL errors fail, not skip
    conn.commit()
    yield conn, schema
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("SET search_path TO public")
        cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    conn.commit()
    conn.close()


def _seed(store: IncidentStore, *, venue: str, group: str, action: str, ts: float) -> Any:
    hit = Hit(
        rule_id="auth-failure-burst-surface",
        severity="medium",
        group_by="actor",
        group=group,
        count=20,
        first_ts=ts - 120,
        last_ts=ts,
        evidence_ids=("event-1",),
    )
    incident, _ = store.record_hit(venue=venue, rules_version="v1", hit=hit, now=ts)
    shadow, _ = store.record_shadow_action(
        incident=incident, action=action, target_id=f"target-{group}", now=ts
    )
    return shadow


def _snapshot(conn: Any) -> list[Any]:
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM security_incidents ORDER BY incident_id")
        incidents = cur.fetchall()
        cur.execute("SELECT * FROM security_watch_actions ORDER BY action_id")
        actions = cur.fetchall()
    conn.commit()
    return [incidents, actions]


def test_a_label_is_appended_and_changes_no_incident_or_action(label_pg: Any) -> None:
    conn, _schema = label_pg
    store = IncidentStore(conn)
    shadow = _seed(store, venue="site-a", group="alice", action="disable_trigger", ts=NOW)
    before = _snapshot(conn)

    label = store.label_action(
        incident_id=shadow.incident_id,
        action_id=shadow.action_id,
        verdict="wrong",
        labelled_by="root",
        note="reached from 192.0.2.7",
        now=NOW + 5,
    )

    assert label is not None
    assert (label.verdict, label.labelled_by, label.labelled_ts) == ("wrong", "root", NOW + 5)
    assert label.note == "reached from <ip>"
    assert _snapshot(conn) == before
    assert store.labels_for(shadow.incident_id) == [label]
    assert "label" not in json.dumps(
        [action.as_dict() for action in store.actions_for(shadow.incident_id)]
    )


def test_a_label_needs_the_action_of_that_incident(label_pg: Any) -> None:
    conn, _schema = label_pg
    store = IncidentStore(conn)
    one = _seed(store, venue="site-a", group="alice", action="disable_trigger", ts=NOW)
    two = _seed(store, venue="site-a", group="bob", action="disable_trigger", ts=NOW)
    for incident_id, action_id in (
        (two.incident_id, one.action_id),
        (one.incident_id, "action:missing"),
        ("incident:missing", one.action_id),
    ):
        refused = store.label_action(
            incident_id=incident_id, action_id=action_id, verdict="correct", labelled_by="root"
        )
        assert refused is None
    with pytest.raises(ValueError, match="verdict"):
        store.label_action(
            incident_id=one.incident_id, action_id=one.action_id, verdict="fine", labelled_by="root"
        )
    with pytest.raises(ValueError, match="admin"):
        store.label_action(
            incident_id=one.incident_id, action_id=one.action_id, verdict="correct", labelled_by=""
        )
    assert store.labels_for(one.incident_id) == store.labels_for(two.incident_id) == []


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE security_watch_action_labels SET verdict = 'correct'",
        "UPDATE security_watch_action_labels SET note = 'rewritten'",
        "DELETE FROM security_watch_action_labels",
        "TRUNCATE security_watch_action_labels",
    ],
)
def test_a_label_cannot_be_edited_or_deleted_in_the_database(
    label_pg: Any, statement: str
) -> None:
    import psycopg2

    conn, _schema = label_pg
    store = IncidentStore(conn)
    shadow = _seed(store, venue="site-a", group="alice", action="disable_trigger", ts=NOW)
    first = store.label_action(
        incident_id=shadow.incident_id,
        action_id=shadow.action_id,
        verdict="wrong",
        labelled_by="root",
    )
    with pytest.raises(psycopg2.Error, match="append-only"), conn.cursor() as cur:
        cur.execute(statement)
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute(f'SET search_path TO "{_schema}"')
    conn.commit()
    assert store.labels_for(shadow.incident_id) == [first]


def test_the_newest_label_supersedes_and_both_are_kept(label_pg: Any) -> None:
    conn, _schema = label_pg
    store = IncidentStore(conn)
    shadow = _seed(store, venue="site-a", group="alice", action="disable_trigger", ts=NOW)
    for verdict in ("wrong", "wrong", "correct"):
        # The same clock on purpose: order comes from the row sequence.
        store.label_action(
            incident_id=shadow.incident_id,
            action_id=shadow.action_id,
            verdict=verdict,
            labelled_by="root",
            now=NOW,
        )
    assert [label.verdict for label in store.labels_for(shadow.incident_id)] == [
        "wrong",
        "wrong",
        "correct",
    ]
    counts = {row.action: row for row in store.label_counts()}["disable_trigger"]
    assert (counts.would_be_actions, counts.correct, counts.wrong, counts.unclear) == (1, 1, 0, 0)


START = NOW - 20 * DAY


def _label(store: IncidentStore, shadow: Any, verdict: str) -> None:
    store.label_action(
        incident_id=shadow.incident_id,
        action_id=shadow.action_id,
        verdict=verdict,
        labelled_by="root",
    )


@pytest.fixture
def two_sites(label_pg: Any) -> IncidentStore:
    """site-a: 12 would-be trigger disables (9 correct, 1 wrong, 1 unclear, 1
    unlabelled) over 20 days; site-b: one wrong lease revoke."""
    store = IncidentStore(label_pg[0])
    verdicts = ["correct"] * 9 + ["wrong", "unclear", ""]
    for index, verdict in enumerate(verdicts):
        shadow = _seed(
            store,
            venue="site-a",
            group=f"user-{index}",
            action="disable_trigger",
            ts=START + index * 60,
        )
        if verdict:
            _label(store, shadow, verdict)
    other = _seed(store, venue="site-b", group="zed", action="revoke_job_leases", ts=NOW - DAY)
    _label(store, other, "wrong")
    return store


def test_counts_are_per_action_type_and_venue(two_sites: IncidentStore) -> None:
    site_a = two_sites.label_counts(venue="site-a")
    assert site_a == [
        LabelCounts(
            action="disable_trigger",
            would_be_actions=12,
            first_shadow_ts=START,
            last_shadow_ts=START + 11 * 60,
            correct=9,
            wrong=1,
            unclear=1,
        )
    ]
    every = two_sites.label_counts()
    assert [row.action for row in every] == ["disable_trigger", "revoke_job_leases"]
    assert two_sites.label_counts(venue="site-c") == []


def test_the_report_reads_the_store_and_obeys_the_watch_switch(two_sites: IncidentStore) -> None:
    report = precision.precision_report(two_sites, venue="site-a", now=NOW, watch_on=True)
    by_action = {row["action"]: row for row in report["actions"]}
    assert by_action["disable_trigger"] == {
        "action": "disable_trigger",
        "would_be_actions": 12,
        "first_shadow_ts": START,
        "last_shadow_ts": START + 11 * 60,
        "shadow_days": 20.0,
        "labelled": 11,
        "correct": 9,
        "wrong": 1,
        "unclear": 1,
        "precision": 0.9,
        "eligible": True,
        "blockers": [],
    }
    assert _eligible(report) == ["disable_trigger"]
    off = precision.precision_report(two_sites, venue="site-a", now=NOW, watch_on=False)
    assert _eligible(off) == []


def test_a_reader_role_without_a_grant_cannot_read_or_write_labels(label_pg: Any) -> None:
    """The watch reads through its own role; that role has no right on labels."""
    import psycopg2

    conn, schema = label_pg
    role = f"swl_reader_{uuid.uuid4().hex[:12]}"
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE ROLE "{role}" NOLOGIN')
            cur.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO "{role}"')
            cur.execute(f'GRANT SELECT ON security_incidents TO "{role}"')
        conn.commit()
    except psycopg2.Error as exc:
        conn.rollback()
        pytest.skip(f"cannot create a test role: {exc}")
    try:
        for statement in (
            "SELECT verdict FROM security_watch_action_labels",
            "INSERT INTO security_watch_action_labels (label_id, action_id, incident_id, "
            "verdict, labelled_by, labelled_ts) VALUES ('l', 'a', 'i', 'correct', 'w', 1)",
        ):
            with conn.cursor() as cur:
                cur.execute(f'SET search_path TO "{schema}"')
                cur.execute(f'SET ROLE "{role}"')
                cur.execute("SELECT count(*) FROM security_incidents")
                with pytest.raises(psycopg2.Error, match="permission denied"):
                    cur.execute(statement)
            conn.rollback()
    finally:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute("RESET ROLE")
            cur.execute(f'DROP OWNED BY "{role}"')
            cur.execute(f'DROP ROLE "{role}"')
            cur.execute(f'SET search_path TO "{schema}"')
        conn.commit()
