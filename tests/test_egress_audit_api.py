"""Tests for persisted UMRS egress audit records."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import egress_audit
from umrs.api.egress_audit import EgressAuditRecord

# pylint: disable=protected-access,too-few-public-methods


def _audit_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "request_id": "11111111-1111-4111-8111-111111111111",
        "user_id": "alice",
        "project_id": "project-alpha",
        "agent_session_id": "not-a-uuid-session-id",
        "tool_name": "web_fetch",
        "destination_url": "https://api.example.com/data",
        "destination_domain": "api.example.com",
        "method": "GET",
        "payload_hash": "sha256:empty",
        "payload_size_bytes": 0,
        "sensitivity_flags": {},
        "user_tags": ["smoke"],
        "action": "allowed",
        "response_status": 200,
        "response_size_bytes": 42,
    }
    payload.update(overrides)
    return payload


def _make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(egress_audit.router)
    return app


# Every variable the store's DSN chain reads (``_asyncpg_pool.sync_store_dsn``,
# H-10.1): clearing only UMRS_DB_URL no longer pins the memory store on a host
# (or CI leg) whose environment points at Postgres.
_DSN_VARS = (
    "UMRS_DB_URL",
    "UMRS_DATA_CATALOG_DB",
    "DATABASE_URL",
    "DB_HOST",
    "DB_PORT",
    "UMRS_JOBS_DB",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "DB_SUPERUSER",
    "DB_SUPERUSER_PASSWORD",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
)


def test_egress_audit_post_then_list_memory_store(monkeypatch) -> None:
    for var in _DSN_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(egress_audit, "_store", None)
    client = TestClient(_make_app())

    created = client.post("/umrs/egress/audit", json=_audit_payload())
    assert created.status_code == 201
    assert created.json() == {
        "request_id": "11111111-1111-4111-8111-111111111111",
        "persisted": False,
    }

    listed = client.get(
        "/umrs/egress/audit",
        params={"user_id": "alice", "project_id": "project-alpha", "limit": 10},
    )
    assert listed.status_code == 200
    body = listed.json()
    assert body["count"] == 1
    assert body["items"][0]["agent_session_id"] == "not-a-uuid-session-id"
    assert body["items"][0]["destination_domain"] == "api.example.com"


def test_egress_audit_store_uses_configured_database(monkeypatch) -> None:
    rows: list[tuple[Any, ...]] = []

    class FakeCursor:
        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

        def execute(self, sql: str, params: list[Any] | tuple[Any, ...]) -> None:
            if sql.lstrip().upper().startswith("INSERT"):
                rows.append(tuple(params))

        def fetchall(self) -> list[tuple[Any, ...]]:
            return rows

    class FakeConnection:
        def __enter__(self) -> FakeConnection:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def commit(self) -> None:
            return None

    monkeypatch.setenv("UMRS_DB_URL", "postgresql://audit-db.example/umrs")
    monkeypatch.setitem(
        sys.modules,
        "psycopg2",
        SimpleNamespace(connect=lambda _url, **_kw: FakeConnection()),
    )

    store = egress_audit._EgressAuditStore()
    record = EgressAuditRecord(
        **_audit_payload(
            request_id="22222222-2222-4222-8222-222222222222",
            created_at=datetime.now(timezone.utc),
        )
    )

    assert store.db_enabled
    assert store.insert(record) is True

    items = store.query(user_id="alice", project_id="project-alpha", limit=10)
    assert len(items) == 1
    assert items[0].request_id == "22222222-2222-4222-8222-222222222222"
    assert items[0].agent_session_id == "not-a-uuid-session-id"


def _paging_records() -> list[EgressAuditRecord]:
    records = []
    for index in range(8):
        user_id, project_id = (
            ("alice", "project-alpha")
            if index % 2 == 0
            else ("bob", "project-alpha")
            if index % 4 == 1
            else ("alice", "project-beta")
        )
        records.append(
            EgressAuditRecord(
                **_audit_payload(
                    request_id=f"row-{index}",
                    user_id=user_id,
                    project_id=project_id,
                    created_at=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index),
                )
            )
        )
    return records


def _page_ids(store, offset: int) -> list[str]:
    return [
        item.request_id
        for item in store.query(
            user_id="alice",
            project_id="project-alpha",
            limit=2,
            offset=offset,
        )
    ]


def _assert_paging_pages(store, expected: list[str]) -> None:
    first_page = _page_ids(store, 0)
    second_page = _page_ids(store, 2)
    assert first_page == expected[:2]
    assert second_page == expected[2:]
    assert first_page + second_page == expected
    assert len(set(first_page + second_page)) == len(expected)


def _assert_paging_route(memory_store, expected: list[str], monkeypatch) -> None:
    monkeypatch.setattr(egress_audit, "_store", memory_store)
    client = TestClient(_make_app())
    response = client.get(
        "/umrs/egress/audit",
        params={
            "user_id": "alice",
            "project_id": "project-alpha",
            "limit": 2,
            "offset": 2,
        },
    )
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert [item["request_id"] for item in response.json()["items"]] == expected[2:]

    first_page = client.get(
        "/umrs/egress/audit",
        params={"user_id": "alice", "project_id": "project-alpha", "limit": 2},
    )
    assert first_page.status_code == 200
    assert [item["request_id"] for item in first_page.json()["items"]] == expected[:2]

    negative = client.get("/umrs/egress/audit", params={"offset": -1})
    assert negative.status_code == 422


def test_egress_audit_pages_memory_and_database_results(monkeypatch) -> None:
    for var in _DSN_VARS:
        monkeypatch.delenv(var, raising=False)

    records = _paging_records()
    expected = ["row-6", "row-4", "row-2", "row-0"]

    monkeypatch.setattr(egress_audit, "_store", None)
    memory_store = egress_audit.get_store()
    memory_store._buffer.extend(records)

    def db_row(record: EgressAuditRecord) -> tuple[Any, ...]:
        return (
            record.request_id,
            record.user_id,
            record.project_id,
            record.agent_session_id,
            record.tool_name,
            record.destination_url,
            record.destination_domain,
            record.method,
            record.payload_hash,
            record.payload_size_bytes,
            record.sensitivity_flags,
            record.user_tags,
            record.action,
            record.deny_reason,
            record.response_status,
            record.response_size_bytes,
            record.created_at,
        )

    class FakeCursor:
        def __init__(self) -> None:
            self.rows: list[tuple[Any, ...]] = []

        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

        def execute(self, sql: str, params: list[Any]) -> None:
            assert "user_id = %s" in sql
            assert "project_id = %s" in sql
            assert "ORDER BY created_at DESC LIMIT %s OFFSET %s" in sql
            user_id, project_id, limit, offset = params
            matches = [
                record
                for record in reversed(records)
                if record.user_id == user_id and record.project_id == project_id
            ]
            self.rows = [db_row(record) for record in matches[offset : offset + limit]]

        def fetchall(self) -> list[tuple[Any, ...]]:
            return self.rows

    class FakeConnection:
        def __enter__(self) -> FakeConnection:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

        def cursor(self) -> FakeCursor:
            return FakeCursor()

    database = SimpleNamespace(fail=False)

    def connect(_url: str, **_kwargs: Any) -> FakeConnection:
        if database.fail:
            raise RuntimeError("database unavailable")
        return FakeConnection()

    monkeypatch.setenv("UMRS_DB_URL", "postgresql://audit-db.example/umrs")
    monkeypatch.setitem(sys.modules, "psycopg2", SimpleNamespace(connect=connect))
    database_store = egress_audit._EgressAuditStore()
    assert database_store.db_enabled
    # An empty fallback buffer makes these assertions exercise the database path.
    assert not database_store._buffer

    _assert_paging_pages(memory_store, expected)
    _assert_paging_pages(database_store, expected)

    database_store._buffer.extend(records)
    database.fail = True
    assert _page_ids(database_store, 2) == expected[2:]
    _assert_paging_route(memory_store, expected, monkeypatch)
