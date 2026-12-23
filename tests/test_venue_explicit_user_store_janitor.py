"""The user store and the janitor use the venue they are given (D-47/H-3a)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import pytest
from umrs.admin import user_store
from umrs.admin.user_store import UserStore
from umrs.api import audit_events
from umrs.orchestrator import provision_failure_cap as cap
from umrs.orchestrator.endpoint_registry import (
    STARTING_AT_KEY,
    EndpointRegistry,
    EndpointStatus,
)
from umrs.orchestrator.janitor import Janitor, JanitorConfig


class _Database:
    """Pool, connection and cursor of a ``users`` table keyed by (venue, name)."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], tuple] = {}
        self.read: list[tuple] = []
        self._found: tuple | None = None

    def getconn(self):
        return self

    def putconn(self, _conn) -> None:
        pass

    def cursor(self):
        return self

    def commit(self) -> None:
        pass

    def execute(self, sql: str, params: tuple) -> None:
        if "INSERT INTO users" in sql:
            self.rows[params[:2]] = params
            return
        assert "WHERE venue = %s AND username = %s" in sql
        self.read.append(params)
        row = self.rows.get(params)
        self._found = row[1:] if row else None

    def fetchone(self) -> tuple | None:
        return self._found


@pytest.fixture
def database(tmp_path):
    """The lane wired for process venue ``a``, no account yet."""
    db = _Database()
    user_store.configure_user_store_pg(db, store=UserStore(tmp_path / "none"), venue="a")
    yield db
    user_store.reset_user_store_pg()


@pytest.mark.parametrize(("venue", "used"), [(None, "a"), ("b", "b")])
def test_the_user_store_scopes_its_rows(database, tmp_path, venue, used) -> None:
    store = UserStore(tmp_path, venue=venue)
    store.create("alice", fullname="Alice")

    assert set(database.rows) == {(used, "alice")}
    assert store.get("alice").fullname == "Alice"
    assert database.read[-1] == (used, "alice")


@pytest.mark.parametrize(("venue", "known"), [(None, False), ("b", True)])
def test_a_row_only_the_named_venue_has(database, tmp_path, venue, known) -> None:
    UserStore(tmp_path / "b", venue="b").create("bob")

    assert UserStore(tmp_path / "other", venue=venue).names_account("bob") is known


def _reap(venue: str | None) -> None:
    """One cleanup of an endpoint an hour in STARTING."""
    registry = EndpointRegistry()
    registry.register(
        project_id="project", model="model", job_id="1", host="node", port=1, backend="slurm"
    )
    registry.update_status("1", EndpointStatus.STARTING)
    row = registry.get_by_job_id("1")
    row.created_at = datetime.utcnow() - timedelta(hours=1)
    row.metadata[STARTING_AT_KEY] = row.created_at.isoformat()
    janitor = Janitor(config=JanitorConfig(), registry=registry, venue=venue)
    assert asyncio.run(janitor._reap_stuck(row, "stuck")) is not None


@pytest.mark.parametrize(("venue", "used"), [(None, "a"), ("b", "b")])
def test_the_janitor_records_a_reap_for_its_venue(monkeypatch, venue, used) -> None:
    monkeypatch.setattr(audit_events, "_audit_store", None)
    monkeypatch.setattr(audit_events, "_audit_buffer", [])
    monkeypatch.setenv("UMRS_CLUSTER", "a")
    monkeypatch.setattr(Janitor, "_cleanup_endpoint", _removed)

    _reap(venue)

    recorded = [
        name
        for name in ("a", "b")
        if cap.recent_attempts(cap.AttemptKey("project", "model", None, name), since=0)
    ]
    assert recorded == [used]


async def _removed(_janitor: Janitor, _job_id: str) -> bool:
    return True
