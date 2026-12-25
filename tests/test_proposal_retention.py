"""ADR-118 D-6: declined knowledge proposals are purged after 90 days.

The rules run on a real Postgres (``--db-url`` / ``UMRS_TEST_DB_URL``,
migrated) in one transaction that is rolled back.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs import migrations
from umrs.api.knowledge_proposals import _PerGraphStats
from umrs.api.projects import router as projects_router
from umrs.knowledge import proposal_retention as mod
from umrs.knowledge.graph_registry import ProposalStore

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
MIGRATION = migrations.MIGRATIONS_DIR / "0173_declined_proposal_retention.sql"


class _Pool:
    """One connection, never committed: ``with conn`` leaves it open."""

    def __init__(self, conn: Any) -> None:
        self.conn = conn

    def getconn(self) -> _Pool:
        return self

    def putconn(self, _conn: Any) -> None:
        return None

    def commit(self) -> None:
        return None

    rollback = commit

    def __enter__(self) -> _Pool:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def cursor(self, **kwargs: Any) -> Any:
        return self.conn.cursor(**kwargs)

    def run(self, sql: str, params: Any = None) -> None:
        with self.conn.cursor() as cur:
            cur.execute(sql, params)

    def ids(self) -> set[str]:
        with self.conn.cursor() as cur:
            cur.execute("SELECT proposal_id FROM knowledge_graph_proposals")
            return {row[0] for row in cur.fetchall()}

    def propose(
        self, name: str, days: float | None, status: str = "declined", graph: str = "pr-g"
    ) -> None:
        """A proposal decided *days* before NOW (None: no decision time)."""
        decided = None if days is None else NOW - timedelta(days=days)
        self.run(
            "INSERT INTO knowledge_graph_proposals"
            " (proposal_id, target_graph_id, status, decided_at) VALUES (%s, %s, %s, %s)",
            (name, graph, status, decided),
        )


@pytest.fixture()
def pool(request: pytest.FixtureRequest) -> Iterator[_Pool]:
    psycopg2 = pytest.importorskip("psycopg2")
    url = request.config.getoption("--db-url") or os.environ.get("UMRS_TEST_DB_URL")
    if not url:
        pytest.skip("no database URL (--db-url / UMRS_TEST_DB_URL)")
    conn = psycopg2.connect(url)
    db = _Pool(conn)
    try:
        db.run("DELETE FROM knowledge_graph_proposals")
        db.run(
            "INSERT INTO projects (project_id, owner_id, declined_proposal_retention_days)"
            " VALUES ('pr-p', 'u', NULL), ('pr-short', 'u', 10), ('pr-long', 'u', 200)"
        )
        db.run(
            "INSERT INTO knowledge_graphs (graph_id, name, project_id) VALUES"
            " ('pr-g', 'a', 'pr-p'), ('pr-g2', 'b', 'pr-p'), ('pr-g-short', 'c', 'pr-short'),"
            " ('pr-g-long', 'd', 'pr-long'), ('pr-g-none', 'e', NULL),"
            " ('pr-g-unlisted', 'f', 'pr-unlisted')"
        )
        yield db
    finally:
        conn.rollback()
        conn.close()


@pytest.mark.integration
def test_only_a_declined_proposal_older_than_90_days_goes(pool: _Pool) -> None:
    pool.propose("old", 90 + 1 / 86400)
    pool.propose("edge", 90)
    pool.propose("no-time", None)
    for status in ("pending", "approved", "executed"):
        pool.propose(status, 900, status)
    assert mod.ProposalRetention(pool).purge(NOW) == {"pr-p": 1}
    assert pool.ids() == {"edge", "no-time", "pending", "approved", "executed"}


@pytest.mark.integration
def test_a_project_sets_its_own_days(pool: _Pool) -> None:
    pool.propose("short-due", 11, graph="pr-g-short")
    pool.propose("short-kept", 9, graph="pr-g-short")
    pool.propose("long-due", 201, graph="pr-g-long")
    pool.propose("long-kept", 199, graph="pr-g-long")
    assert mod.ProposalRetention(pool).purge(NOW) == {"pr-short": 1, "pr-long": 1}
    assert pool.ids() == {"short-kept", "long-kept"}


@pytest.mark.integration
def test_a_graph_without_a_project_row_uses_the_default(pool: _Pool) -> None:
    for graph in ("pr-g-none", "pr-g-unlisted"):
        pool.propose(f"{graph}-due", 91, graph=graph)
        pool.propose(f"{graph}-kept", 89, graph=graph)
    assert mod.ProposalRetention(pool).purge(NOW) == {"": 1, "pr-unlisted": 1}
    assert pool.ids() == {"pr-g-none-kept", "pr-g-unlisted-kept"}


@pytest.mark.integration
def test_the_dry_run_counts_and_deletes_nothing(pool: _Pool) -> None:
    pool.propose("a", 91)
    pool.propose("b", 92, graph="pr-g2")
    pool.propose("c", 11, graph="pr-g-short")
    assert mod.ProposalRetention(pool).due(NOW) == {"pr-p": 2, "pr-short": 1}
    assert pool.ids() == {"a", "b", "c"}


@pytest.mark.integration
def test_a_pass_is_bounded_and_a_repeated_one_does_nothing(
    pool: _Pool, caplog: pytest.LogCaptureFixture
) -> None:
    for days in (91, 92, 93):
        pool.propose(f"d{days}", days)
    retention = mod.ProposalRetention(pool)
    with caplog.at_level(logging.INFO, logger=mod.__name__):
        assert retention.purge(NOW, limit=2) == {"pr-p": 2}
    assert "project pr-p: 2 declined proposals purged" in caplog.text
    assert pool.ids() == {"d91"}  # the oldest decisions go first
    assert retention.purge(NOW, limit=2) == {"pr-p": 1}
    before = ProposalStore(pool).acceptance_stats(target_graph_id="pr-g")
    assert retention.purge(NOW, limit=2) == {}
    assert ProposalStore(pool).acceptance_stats(target_graph_id="pr-g") == before


def _stats(pool: _Pool) -> tuple[Any, ...]:
    """The statistics of every route: one graph, all graphs, and per graph."""
    store = ProposalStore(pool)
    per_graph = {
        row["target_graph_id"]: (row["accepted"], row["declined"], row["pending"])
        for row in _PerGraphStats(pool).per_graph_counts()
        if row["target_graph_id"].startswith("pr-g")
    }
    return store.acceptance_stats(target_graph_id="pr-g"), store.acceptance_stats(), per_graph


@pytest.mark.integration
def test_a_purge_leaves_the_acceptance_rate_as_it_was(pool: _Pool) -> None:
    pool.propose("yes", 100, "approved")
    pool.propose("ran", 100, "executed")
    pool.propose("open", None, "pending")
    pool.propose("no", 100)
    pool.propose("no-recent", 5)
    pool.propose("only-one", 100, graph="pr-g2")  # its graph keeps no proposal
    before = _stats(pool)
    assert before[0]["acceptance_rate"] == 0.5
    assert before[2] == {"pr-g": (2, 2, 1), "pr-g2": (0, 1, 0)}
    assert mod.ProposalRetention(pool).purge(NOW) == {"pr-p": 2}
    assert _stats(pool) == before


@pytest.mark.integration
def test_the_migration_repeats_and_refuses_a_bad_number_of_days(pool: _Pool) -> None:
    import psycopg2

    pool.run(MIGRATION.read_text())
    for days in (0, 36501):
        pool.run("SAVEPOINT refused")
        with pytest.raises(psycopg2.errors.CheckViolation):
            pool.run("UPDATE projects SET declined_proposal_retention_days = %s", (days,))
        pool.run("ROLLBACK TO SAVEPOINT refused")


@pytest.mark.integration
def test_the_server_runs_the_purge_on_the_janitor(
    pool: _Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient
    from umrs.orchestrator.janitor import Janitor
    from umrs.server.http_sidecar import _create_app

    janitor = Janitor(registry=object(), backend=object())  # type: ignore[arg-type]
    monkeypatch.setattr("umrs.orchestrator.janitor.get_janitor", lambda: janitor)
    monkeypatch.setattr("umrs.orchestrator.janitor.start_janitor", lambda: None)
    monkeypatch.setattr("umrs.orchestrator.janitor.stop_janitor", lambda: None)
    monkeypatch.setattr("umrs.server.http_sidecar._start_durable_runtime", lambda: None)
    app = _create_app()
    with TestClient(app):
        pass
    purge = janitor._periodic_passes[mod.PASS_NAME]
    app.state.umrs_db_pool = None
    assert purge() == {}
    app.state.umrs_db_pool = pool
    pool.run(
        "INSERT INTO knowledge_graph_proposals (proposal_id, target_graph_id, status,"
        " decided_at) VALUES ('real-clock', 'pr-g', 'declined', now() - interval '91 days')"
    )
    assert purge() == {"pr-p": 1}


@pytest.mark.integration
def test_the_command_only_reports(
    pool: _Pool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pool.propose("old", 36500)
    monkeypatch.setattr("umrs.shared.pg.get_default_sync_pool", lambda: pool)
    assert mod.main() == 0
    assert '"pr-p": 1' in capsys.readouterr().out
    assert pool.ids() == {"old"}


@pytest.mark.integration
def test_the_days_an_owner_sets_are_the_days_the_purge_uses(pool: _Pool) -> None:
    app = FastAPI()
    app.state.umrs_db_pool = pool
    app.include_router(projects_router)
    client = TestClient(app)

    def set_days(days: int | None) -> int:
        answer = client.patch(
            "/umrs/projects/pr-p",
            json={"action": "set_proposal_retention", "declined_proposal_retention_days": days},
            headers={"X-User-ID": "u", "X-Verified-Project-ID": "pr-p"},
        )
        assert answer.status_code == 200, answer.text
        return answer.json()["project"]["declined_proposal_retention_days"]

    pool.propose("p", 11)
    retention = mod.ProposalRetention(pool)
    assert [set_days(days) for days in (1, 36500, 10)] == [1, 36500, 10]
    assert retention.due(NOW) == {"pr-p": 1}
    assert set_days(None) == 90
    assert retention.due(NOW) == {}
    listed = client.get(
        "/umrs/projects", headers={"X-User-ID": "u", "X-Verified-Project-ID": "pr-p"}
    ).json()["projects"]
    shown = {p["project_id"]: p["declined_proposal_retention_days"] for p in listed}
    assert shown == {"pr-p": 90, "pr-short": 10, "pr-long": 200}
