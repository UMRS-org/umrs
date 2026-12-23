"""Explicit venue selection for the endpoint registry backend (D-47/H-3a)."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

from umrs.orchestrator.endpoint_registry import EndpointStatus, RegisteredEndpoint
from umrs.orchestrator.registry_backend import get_backend


def _endpoint() -> RegisteredEndpoint:
    return RegisteredEndpoint(
        project_id="project",
        model="model",
        job_id="job",
        host="node",
        port=1,
        status=EndpointStatus.READY,
        backend="slurm",
        created_at=datetime(2026, 12, 21),
    )


def _postgres_connection() -> tuple[MagicMock, MagicMock]:
    connection = MagicMock()
    connection.closed = False
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = None
    cursor.fetchall.return_value = []
    cursor.rowcount = 1
    return connection, cursor


def test_explicit_venue_scopes_every_registry_read_and_write(monkeypatch):
    """An explicit venue wins over the configured site for all registry SQL."""
    monkeypatch.setenv("UMRS_REGISTRY_BACKEND", "postgres")
    monkeypatch.setenv("UMRS_ENDPOINT_REGISTRY_SHARED", "1")
    monkeypatch.delenv("UMRS_REGISTRY_READ_ONLY", raising=False)
    monkeypatch.delenv("UMRS_REGISTRY_VENUE", raising=False)
    connection, cursor = _postgres_connection()

    with (
        patch("umrs.orchestrator.registry_backend._shared_registry_dsn", return_value="test-dsn"),
        patch(
            "umrs.orchestrator.registry_backend._shared_registry_venue", return_value="a"
        ) as configured_venue,
        patch("psycopg2.connect", return_value=connection),
    ):
        backend = get_backend(venue="b")
        backend.save(_endpoint())
        backend.load("project", "model")
        backend.load_by_job_id("job")
        backend.list_all()
        backend.delete("job")
        backend.clear_all()

    configured_venue.assert_not_called()
    statements = []
    for call in cursor.execute.call_args_list:
        sql = " ".join(str(call.args[0]).split())
        if any(
            fragment in sql
            for fragment in (
                "INSERT INTO endpoint_registry",
                "FROM endpoint_registry",
                "DELETE FROM endpoint_registry",
            )
        ):
            statements.append((sql, call.args[1]))

    assert len(statements) == 6
    for sql, params in statements:
        assert "b" in params, (sql, params)
        assert "a" not in params, (sql, params)


def test_no_venue_keeps_the_configured_shared_registry_scope(monkeypatch):
    """The no-argument factory retains its existing configured-site default."""
    monkeypatch.setenv("UMRS_REGISTRY_BACKEND", "postgres")
    monkeypatch.setenv("UMRS_ENDPOINT_REGISTRY_SHARED", "1")
    monkeypatch.delenv("UMRS_REGISTRY_READ_ONLY", raising=False)

    with (
        patch("umrs.orchestrator.registry_backend._shared_registry_dsn", return_value="test-dsn"),
        patch("umrs.orchestrator.registry_backend._shared_registry_venue", return_value="a"),
        patch("umrs.orchestrator.registry_backend.PostgresBackend") as backend_type,
    ):
        get_backend()

    backend_type.assert_called_once_with("test-dsn", venue="a")
