"""Trusted-edge request venue resolution and audit attribution (H-4a)."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from umrs.api import audit_events, audit_store
from umrs.api import request_venue as venue_module

from umrs_protocol.handshake_hmac import sign_claims

_SECRET = "request-venue-test-secret"


class _AuditStore:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def write(self, row: dict) -> None:
        self.rows.append(row)


class _ExistingAuditSchemaCursor:
    """Cursor double for an existing v1 table without a venue column."""

    def __init__(self, connection: _ExistingAuditSchemaConnection) -> None:
        self.connection = connection

    def __enter__(self) -> _ExistingAuditSchemaCursor:
        return self

    def __exit__(self, *args) -> None:
        return None

    def execute(self, statement: str, params=None) -> None:
        del params
        self.connection.statements.append(statement)
        if "ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS venue" in statement:
            self.connection.venue_column = True
        if "idx_audit_events_venue" in statement and not self.connection.venue_column:
            raise RuntimeError("venue index created before the venue column")

    def fetchone(self) -> tuple[int]:
        return (1,)

    def close(self) -> None:
        return None


class _ExistingAuditSchemaConnection:
    def __init__(self) -> None:
        self.statements: list[str] = []
        self.venue_column = False

    def cursor(self) -> _ExistingAuditSchemaCursor:
        return _ExistingAuditSchemaCursor(self)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None


def _edge_headers(venue: str | None = None) -> dict[str, str]:
    headers = {
        "X-User-ID": "alice",
        "X-Verified-Project-ID": "project-a",
        "X-Verified-HMAC": sign_claims(_SECRET, "alice", "project-a", False),
    }
    if venue is not None:
        headers["X-UMRS-Venue"] = venue
    return headers


def test_venue_header_is_honoured_only_from_the_trusted_edge(monkeypatch):
    client, store = _venue_app(monkeypatch)

    _assert_trusted_venue(client, store)
    _assert_unsigned_header_is_ignored(client, store)
    _assert_unknown_venue_is_refused(client, store)
    _assert_migration_adds_venue_columns()


def test_claim_empty_venue_flag_does_not_declare_a_venue(monkeypatch):
    client, store = _venue_app(monkeypatch)
    monkeypatch.setenv("UMRS_CLAIM_EMPTY_VENUE", "0")

    response = client.get("/probe", headers=_edge_headers("0"))

    assert response.status_code == 400
    assert "unknown_venue" in response.text
    assert store.rows == []


def test_edge_venue_name_uses_the_issuer_length_limit(monkeypatch):
    client, store = _venue_app(monkeypatch)
    venue = "a" * 33
    monkeypatch.setenv(
        f"UMRS_{venue.upper()}_PUBLIC_GATEWAY_URL",
        "https://gateway.example/overlong",
    )

    response = client.get("/probe", headers=_edge_headers(venue))

    assert response.status_code == 400
    assert "unknown_venue" in response.text
    assert store.rows == []


def test_existing_audit_schema_adds_venue_before_its_index(monkeypatch):
    connection = _ExistingAuditSchemaConnection()
    monkeypatch.setattr(audit_store, "current_ledger_version", lambda *_: 1)
    monkeypatch.setattr(audit_store, "schema_ddl_lock", lambda _: nullcontext())

    audit_store.ensure_audit_schema(connection)

    assert connection.venue_column


def _venue_app(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", _SECRET)
    monkeypatch.setenv("UMRS_ALPHA_PUBLIC_GATEWAY_URL", "https://gateway.example/alpha")
    monkeypatch.setenv("UMRS_BETA_PUBLIC_GATEWAY_URL", "https://gateway.example/beta")
    monkeypatch.setattr(venue_module, "server_venue", lambda: "local")

    store = _AuditStore()
    monkeypatch.setattr(audit_events, "_audit_store", store)
    monkeypatch.setattr(audit_events, "_audit_buffer", [])

    app = FastAPI()
    app.add_middleware(venue_module.RequestVenueMiddleware)

    @app.get("/probe")
    def probe(request: Request) -> dict[str, str]:
        audit_events.emit_audit("venue.probe", actor="alice")
        return {"venue": venue_module.request_venue(request)}

    return TestClient(app), store


def _assert_trusted_venue(client: TestClient, store: _AuditStore) -> None:
    trusted = client.get("/probe", headers=_edge_headers("alpha"))
    assert trusted.status_code == 200, trusted.text
    assert trusted.json() == {"venue": "alpha"}
    assert store.rows[-1]["venue"] == "alpha"


def _assert_unsigned_header_is_ignored(client: TestClient, store: _AuditStore) -> None:
    unsigned = client.get("/probe", headers={"X-UMRS-Venue": "beta"})
    assert unsigned.status_code == 200, unsigned.text
    assert unsigned.json() == {"venue": "local"}
    assert store.rows[-1]["venue"] == "local"


def _assert_unknown_venue_is_refused(client: TestClient, store: _AuditStore) -> None:
    unknown = client.get("/probe", headers=_edge_headers("unknown"))
    assert unknown.status_code == 400
    assert "unknown_venue" in unknown.text
    assert len(store.rows) == 2


def _assert_migration_adds_venue_columns() -> None:
    migration = (
        Path(__file__).parents[1] / "src/umrs/migrations/0160_request_venue_audit.sql"
    ).read_text()
    assert "ALTER TABLE gateway_audit_log" in migration
    assert "ADD COLUMN IF NOT EXISTS venue" in migration
    assert "ALTER TABLE audit_events" in migration
