"""Worker-clone DSN and shared-conftest contracts for standalone CI."""

from __future__ import annotations

import os
from pathlib import Path

import psycopg2
import pytest

from tools import worker_database

ROOT = Path(__file__).resolve().parents[2]


def test_point_url_at_clone_rewrites_only_the_template(monkeypatch) -> None:
    original = "postgresql://u:p@db:5433/umrs_test?sslmode=require"
    monkeypatch.setenv("UMRS_TEST_DB_URL", original)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db:5433/somebody_else")
    worker_database.point_url_at_clone("UMRS_TEST_DB_URL", "umrs_test", "umrs_test_gw2")
    worker_database.point_url_at_clone("DATABASE_URL", "umrs_test", "umrs_test_gw2")
    assert os.environ["UMRS_TEST_DB_URL"] == (
        "postgresql://u:p@db:5433/umrs_test_gw2?sslmode=require"
    )
    assert os.environ["DATABASE_URL"] == "postgresql://u:p@db:5433/somebody_else"


class _Cursor:
    def __init__(self) -> None:
        self.statements = []

    def execute(self, statement) -> None:
        self.statements.append(statement)

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None


class _Connection:
    def __init__(self) -> None:
        self.autocommit = False
        self.cur = _Cursor()
        self.closed = False

    def cursor(self) -> _Cursor:
        return self.cur

    def close(self) -> None:
        self.closed = True


def _worker_environment(monkeypatch) -> None:
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw3")
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_DB", "umrs_test")
    monkeypatch.setenv("POSTGRES_USER", "test")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test")
    for name in worker_database.CLONED_URL_VARIABLES:
        monkeypatch.setenv(name, "postgresql://test:test@localhost:5432/umrs_test")


def test_each_worker_gets_one_clone_and_every_direct_dsn_is_rewritten(monkeypatch) -> None:
    _worker_environment(monkeypatch)
    connection = _Connection()
    monkeypatch.setattr(psycopg2, "connect", lambda **_kwargs: connection)
    worker_database.clone_database_for_xdist_worker()
    assert len(connection.cur.statements) == 2
    assert connection.closed
    assert os.environ["POSTGRES_DB"] == "umrs_test_gw3"
    for name in worker_database.CLONED_URL_VARIABLES:
        assert os.environ[name] == "postgresql://test:test@localhost:5432/umrs_test_gw3"


def test_serial_run_does_not_clone_or_rewrite(monkeypatch) -> None:
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setenv("POSTGRES_DB", "umrs_test")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/umrs_test")
    monkeypatch.setattr(
        psycopg2,
        "connect",
        lambda **_kwargs: pytest.fail("serial test setup must not connect"),
    )
    worker_database.clone_database_for_xdist_worker()
    assert os.environ["DATABASE_URL"] == "postgresql://test:test@localhost/umrs_test"


@pytest.mark.parametrize("relative", ["tests/conftest.py", "packages/umrs-r4/tests/conftest.py"])
def test_core_and_extension_share_the_worker_clone_implementation(relative) -> None:
    source = (ROOT / relative).read_text(encoding="utf-8")
    assert "from tools.worker_database import clone_database_for_xdist_worker" in source
    assert "clone_database_for_xdist_worker()" in source
    assert "collect_ignore" not in source
