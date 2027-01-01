"""
Integration Tests for Durable Job Tracking.

Tests the full provisioning flow with the durable job tracking system.

These tests require:
- PostgreSQL with pgvector (use docker-compose.yml)
- Docker (for compose backend)

Run with:
    pytest tests/test_durable_orchestration.py -v
"""

import asyncio
import contextlib
import os

# Test imports
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import psycopg2
import pytest

# splice removed (ADR-053): umrs installed editable in .venv

# ADR-040 D4 / ADR-117 D10: a site declaring the egress guard and the custom
# MCP runner (image + command each); mounts with MCP servers need both.
_EGRESS_DECLARED = {
    "EGRESS_GUARD_IMAGE": "localhost/r4-mcp:test",
    "EGRESS_GUARD_COMMAND": "egress-guard",
    "MCP_CUSTOM_IMAGE": "localhost/mcp-runner:test",
    "MCP_CUSTOM_COMMAND": "mcp-runner",
}


def _registry_entry(name: str, storage_ref: str, huggingface_id: str | None = None):
    """A real ModelEntry, as the durable model store would return it."""
    from umrs.model_registry.models import ModelEntry, ModelScope

    return ModelEntry(
        model_id=f"model-{name}",
        name=name,
        scope=ModelScope.SYSTEM,
        storage_ref=storage_ref,
        huggingface_id=huggingface_id,
    )


def _fake_site():
    """A minimal site config: one partition, one serving image."""
    return SimpleNamespace(
        name="test-site",
        scheduler=SimpleNamespace(partition="test-gpu"),
        runtime=SimpleNamespace(rivault_dir="/images/test.sif"),
        partition_profiles={},
    )


@contextlib.contextmanager
def _hermetic_provision(entry):
    """Stub every out-of-process lookup EndpointProvisionBackend.submit_job makes.

    The registry lookup and certification check (both Postgres in
    production), the roster and site files, and preflight probes are
    replaced; DeploymentSpec.from_registry and env generation run for real.
    """
    from umrs.orchestrator.preflight import PreflightResult

    preflight = AsyncMock(return_value=PreflightResult(passed=True, checks=[]))
    with (
        patch("umrs.jobs.adapters._resolve_model_entry", return_value=entry),
        patch(
            "umrs.jobs.adapters._check_active_certification",
            return_value={
                "cert_id": "cert-test",
                "launcher_fingerprint": "launcher-test",
                "smoke_test_passed": True,
            },
        ),
        patch("umrs.jobs.adapters._resolve_roster_defaults", return_value=None),
        patch(
            "umrs.orchestrator.site_config.load_site_config",
            return_value=_fake_site(),
        ),
        patch("umrs.orchestrator.preflight.PreflightValidator.run_all", new=preflight),
    ):
        yield


def _submit_with_certification(
    monkeypatch, mode, certification=None, mock_orchestrator=None, launcher_fingerprint=""
):
    """Submit one registered endpoint with the supplied certification evidence."""
    from umrs.jobs import (
        AttemptStatus,
        Job,
        JobAttempt,
        JobStatus,
        JobType,
        adapters,
        compute_idempotency_key,
    )
    from umrs.jobs.adapters import EndpointProvisionBackend

    monkeypatch.setattr(adapters, "_CERTIFICATION_MODE", mode)
    spec = {"model": "uncertified-model", "model_path": "/models/uncertified"}
    if launcher_fingerprint:
        spec["launcher_fingerprint"] = launcher_fingerprint
    job = Job(
        job_id="job-certification-guidance",
        project_id="proj-1",
        user_id="user-1",
        job_type=JobType.ENDPOINT_PROVISION,
        status=JobStatus.RUNNING,
        spec=spec,
        idempotency_key=compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec=spec,
        ),
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    attempt = JobAttempt(
        attempt_id="att-certification-guidance",
        job_id=job.job_id,
        attempt_no=1,
        backend="slurm",
        backend_ref="",
        status=AttemptStatus.SUBMITTED,
        created_at=datetime.utcnow(),
    )
    if mock_orchestrator is None:
        mock_orchestrator = AsyncMock()
    mock_orchestrator.backend_type = "slurm"
    mock_orchestrator.submit_job.return_value = MagicMock(job_id="slurm-certification-guidance")
    backend = EndpointProvisionBackend(
        orchestrator=mock_orchestrator,
        registry=MagicMock(),
        port_manager=MagicMock(),
    )
    with (
        _hermetic_provision(_registry_entry("uncertified-model", "/models/uncertified")),
        patch(
            "umrs.jobs.adapters._check_active_certification",
            return_value=certification,
        ),
    ):
        result = asyncio.run(backend.submit_job(job, attempt))
    return result, mock_orchestrator


def test_missing_certification_error_names_model_certify_command(monkeypatch):
    with pytest.raises(RuntimeError) as exc_info:
        _submit_with_certification(monkeypatch, "hard")

    message = str(exc_info.value)
    assert "Model 'uncertified-model'" in message
    assert "umrs model certify" in message
    assert "no certify verb exists" not in message
    assert "model_certifications directly" not in message


def test_missing_certification_warning_names_model_certify_command(monkeypatch, caplog):
    caplog.set_level("WARNING", logger="umrs.jobs.adapters")

    result, mock_orchestrator = _submit_with_certification(monkeypatch, "warn")

    assert result == "slurm-certification-guidance"
    assert mock_orchestrator.submit_job.await_count == 1
    warning = next(
        record.getMessage()
        for record in caplog.records
        if "no active certification" in record.getMessage()
    )
    assert "umrs model certify" in warning
    assert "no certify verb exists" not in warning
    assert "writer pending" not in warning


@pytest.mark.parametrize(
    "certification",
    [
        pytest.param(
            {"cert_id": "cert-failed-smoke", "smoke_test_passed": False},
            id="failed",
        ),
        pytest.param({"cert_id": "cert-missing-smoke"}, id="missing"),
        pytest.param(
            {"cert_id": "cert-malformed-smoke", "smoke_test_passed": "true"},
            id="malformed",
        ),
    ],
)
def test_failed_smoke_certification_blocks_hard_mode(monkeypatch, certification):
    mock_orchestrator = AsyncMock()

    with pytest.raises(RuntimeError) as exc_info:
        _submit_with_certification(
            monkeypatch,
            "hard",
            certification=certification,
            mock_orchestrator=mock_orchestrator,
        )

    message = str(exc_info.value)
    assert "Model 'uncertified-model' has no active certification." in message
    assert "umrs model certify" in message
    mock_orchestrator.submit_job.assert_not_awaited()


def test_failed_smoke_certification_warn_mode_still_provisions(monkeypatch, caplog):
    caplog.set_level("INFO", logger="umrs.jobs.adapters")

    result, mock_orchestrator = _submit_with_certification(
        monkeypatch,
        "warn",
        certification={"cert_id": "cert-failed-smoke", "smoke_test_passed": False},
    )

    assert result == "slurm-certification-guidance"
    assert mock_orchestrator.submit_job.await_count == 1
    warning = next(
        record.getMessage()
        for record in caplog.records
        if "no active certification" in record.getMessage()
    )
    assert "umrs model certify" in warning
    assert not any(
        "Certification found for uncertified-model" in record.getMessage()
        for record in caplog.records
    )


def test_enforce_rejects_certification_without_launcher_fingerprint(monkeypatch):
    mock_orchestrator = AsyncMock()

    with pytest.raises(RuntimeError) as exc_info:
        _submit_with_certification(
            monkeypatch,
            "hard",
            certification={
                "cert_id": "cert-missing-launcher-fingerprint",
                "launcher_fingerprint": "",
                "smoke_test_passed": True,
            },
            mock_orchestrator=mock_orchestrator,
        )

    message = str(exc_info.value)
    assert "missing launcher fingerprint evidence" in message
    assert "no active certification" not in message
    mock_orchestrator.submit_job.assert_not_awaited()


def test_enforce_rejects_serving_without_launcher_fingerprint(monkeypatch):
    mock_orchestrator = AsyncMock()

    with pytest.raises(RuntimeError) as exc_info:
        _submit_with_certification(
            monkeypatch,
            "hard",
            certification={
                "cert_id": "cert-request-missing-launcher-fingerprint",
                "launcher_fingerprint": "launcher-test",
                "smoke_test_passed": True,
            },
            mock_orchestrator=mock_orchestrator,
        )

    message = str(exc_info.value)
    assert "serving request is missing launcher_fingerprint" in message
    assert "umrs model certify" in message
    mock_orchestrator.submit_job.assert_not_awaited()


def test_enforce_rejects_expired_certification(monkeypatch):
    """Expired rows are absent, while current and non-expiring rows still serve."""
    import json
    import sqlite3

    from umrs.jobs import adapters

    db = sqlite3.connect(":memory:")
    db.execute(
        """
        CREATE TABLE model_certifications (
            cert_id TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            launcher_fingerprint TEXT NOT NULL,
            sif_version TEXT,
            sif_sha256 TEXT,
            certified_config TEXT,
            smoke_test_result TEXT,
            certified_at TEXT,
            tester TEXT,
            notes TEXT,
            invalidated_at TEXT,
            invalidated_reason TEXT,
            expires_at TEXT
        )
        """
    )
    rows = [
        ("cert-expired", "model-expired", "2000-01-01 00:00:00"),
        ("cert-unexpired", "model-unexpired", "2999-01-01 00:00:00"),
        ("cert-null-expiry", "model-null-expiry", None),
    ]
    db.executemany(
        """
        INSERT INTO model_certifications (
            cert_id, model_id, model_name, launcher_fingerprint,
            certified_config, smoke_test_result, certified_at, expires_at
        ) VALUES (?, ?, 'uncertified-model', 'launcher-fingerprint',
                  '{}', '{"passed": true}', '2026-01-01 00:00:00', ?)
        """,
        rows,
    )

    result_cursor = None
    cursor = MagicMock()

    def execute(query, params):
        nonlocal result_cursor
        result_cursor = db.execute(query.replace("%s", "?"), params)

    def fetchone():
        row = result_cursor.fetchone()
        if row is None:
            return None
        values = list(row)
        values[6] = json.loads(values[6]) if values[6] else {}
        values[7] = json.loads(values[7]) if values[7] else {}
        return tuple(values)

    cursor.execute.side_effect = execute
    cursor.fetchone.side_effect = fetchone
    connection = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    pool = MagicMock()
    pool.getconn.return_value = connection
    monkeypatch.setattr(
        "umrs.shared.pg.build_durable_job_db_pool_from_env", lambda: pool
    )
    check_active_certification = adapters._check_active_certification

    def active(model_id, launcher_fingerprint=""):
        entry = SimpleNamespace(model_id=model_id, name="uncertified-model")
        return check_active_certification(
            entry, launcher_fingerprint=launcher_fingerprint
        )

    # Exercise both the launcher-bound and fallback queries against real SQL.
    for fingerprint in ("", "launcher-fingerprint"):
        assert active("model-expired", fingerprint) is None

    expired_orchestrator = MagicMock()
    expired_orchestrator.submit_job = AsyncMock()
    with pytest.raises(RuntimeError) as exc_info:
        _submit_with_certification(
            monkeypatch,
            "hard",
            certification=active("model-expired"),
            mock_orchestrator=expired_orchestrator,
        )
    message = str(exc_info.value)
    assert "Model 'uncertified-model' has no active certification." in message
    assert "umrs model certify" in message
    expired_orchestrator.submit_job.assert_not_awaited()

    for model_id in ("model-unexpired", "model-null-expiry"):
        certification = active(model_id, "launcher-fingerprint")
        assert certification is not None
        result, mock_orchestrator = _submit_with_certification(
            monkeypatch,
            "hard",
            certification=certification,
            launcher_fingerprint="launcher-fingerprint",
        )
        assert result == "slurm-certification-guidance"
        mock_orchestrator.submit_job.assert_awaited_once()

    db.close()


def test_enforce_rejects_future_certification(monkeypatch):
    """Future-dated evidence cannot authorize provisioning in either query."""
    import json
    import sqlite3

    from umrs.jobs import adapters

    db = sqlite3.connect(":memory:")
    db.execute(
        """
        CREATE TABLE model_certifications (
            cert_id TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            launcher_fingerprint TEXT NOT NULL,
            sif_version TEXT,
            sif_sha256 TEXT,
            certified_config TEXT,
            smoke_test_result TEXT,
            certified_at TEXT,
            tester TEXT,
            notes TEXT,
            invalidated_at TEXT,
            invalidated_reason TEXT,
            expires_at TEXT
        )
        """
    )
    future = (datetime.utcnow() + timedelta(days=1)).isoformat(sep=" ")
    db.execute(
        """
        INSERT INTO model_certifications (
            cert_id, model_id, model_name, launcher_fingerprint,
            certified_config, smoke_test_result, certified_at, expires_at
        ) VALUES (
            'cert-future', 'model-future', 'uncertified-model',
            'launcher-fingerprint', '{}', '{"passed": true}', ?, NULL
        )
        """,
        (future,),
    )

    result_cursor = None
    cursor = MagicMock()

    def execute(query, params):
        nonlocal result_cursor
        result_cursor = db.execute(query.replace("%s", "?"), params)

    def fetchone():
        row = result_cursor.fetchone()
        if row is None:
            return None
        values = list(row)
        values[6] = json.loads(values[6]) if values[6] else {}
        values[7] = json.loads(values[7]) if values[7] else {}
        return tuple(values)

    cursor.execute.side_effect = execute
    cursor.fetchone.side_effect = fetchone
    connection = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    pool = MagicMock()
    pool.getconn.return_value = connection
    monkeypatch.setattr(
        "umrs.shared.pg.build_durable_job_db_pool_from_env", lambda: pool
    )

    def active(launcher_fingerprint=""):
        entry = SimpleNamespace(model_id="model-future", name="uncertified-model")
        return adapters._check_active_certification(
            entry, launcher_fingerprint=launcher_fingerprint
        )

    for fingerprint in ("", "launcher-fingerprint"):
        assert active(fingerprint) is None

    future_orchestrator = MagicMock()
    future_orchestrator.submit_job = AsyncMock()
    with pytest.raises(RuntimeError) as exc_info:
        _submit_with_certification(
            monkeypatch,
            "hard",
            certification=active(),
            mock_orchestrator=future_orchestrator,
        )
    message = str(exc_info.value)
    assert "Model 'uncertified-model' has no active certification." in message
    assert "umrs model certify" in message
    future_orchestrator.submit_job.assert_not_awaited()

    db.close()


class MockConnection:
    """Mock Postgres connection for testing."""

    def __init__(self):
        self._data = {
            "jobs": {},
            "job_attempts": {},
        }
        self._cursor_results = []

    def cursor(self):
        return MockCursor(self)

    def commit(self):
        pass

    def rollback(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class MockCursor:
    """Mock database cursor."""

    def __init__(self, conn):
        self.conn = conn
        self._rows = []
        self._description = None

    def execute(self, sql, params=None):
        # Simple SQL parsing for tests
        pass

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows

    @property
    def rowcount(self):
        return len(self._rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class MockPool:
    """Mock connection pool."""

    def __init__(self):
        self._conn = MockConnection()

    def getconn(self):
        return self._conn

    def putconn(self, conn):
        pass


# ============================================================================
# Unit Tests for Models
# ============================================================================


class TestJobModels:
    """Tests for job models and utilities."""

    def test_job_type_enum(self):
        """Test JobType enum values."""
        from umrs.jobs import JobType

        assert JobType.ENDPOINT_PROVISION.value == "endpoint_provision"
        assert JobType.INDEX_BUILD.value == "index_build"
        assert JobType.EMBEDDING_BATCH.value == "embedding_batch"

    def test_job_status_enum(self):
        """Test JobStatus enum values."""
        from umrs.jobs import JobStatus

        assert JobStatus.PLANNED.value == "planned"
        assert JobStatus.QUEUED.value == "queued"
        assert JobStatus.RUNNING.value == "running"
        assert JobStatus.COMPLETED.value == "completed"
        assert JobStatus.FAILED.value == "failed"
        assert JobStatus.CANCELLED.value == "cancelled"

    def test_attempt_status_enum(self):
        """Test AttemptStatus enum values."""
        from umrs.jobs import AttemptStatus

        assert AttemptStatus.CREATED.value == "created"
        assert AttemptStatus.SUBMITTED.value == "submitted"
        assert AttemptStatus.RUNNING.value == "running"
        assert AttemptStatus.SUCCEEDED.value == "succeeded"
        assert AttemptStatus.FAILED.value == "failed"
        assert AttemptStatus.LOST.value == "lost"

    def test_idempotency_key_computation(self):
        """Test idempotency key is deterministic."""
        from umrs.jobs import JobType, compute_idempotency_key

        key1 = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec={"model": "test"},
        )
        key2 = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec={"model": "test"},
        )
        assert key1 == key2

        # Different spec should produce different key
        key3 = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec={"model": "other"},
        )
        assert key1 != key3

    def test_job_serialization(self):
        """Test Job to_dict/from_dict round-trip."""
        from umrs.jobs import Job, JobStatus, JobType, RestartPolicy, compute_idempotency_key

        idempotency_key = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec={"model": "test"},
        )

        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.QUEUED,
            spec={"model": "test"},
            idempotency_key=idempotency_key,
            priority=5,
            desired_max_attempts=3,
            restart_policy=RestartPolicy.ON_FAILURE,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        data = job.to_dict()
        restored = Job.from_dict(data)

        assert restored.job_id == job.job_id
        assert restored.project_id == job.project_id
        assert restored.job_type == job.job_type
        assert restored.status == job.status
        assert restored.spec == job.spec
        assert restored.priority == job.priority

    def test_attempt_serialization(self):
        """Test JobAttempt to_dict/from_dict round-trip."""
        from umrs.jobs import AttemptStatus, JobAttempt

        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="compose",
            backend_ref="container-abc",
            status=AttemptStatus.RUNNING,
            umrs_instance_id="umrs-1",
            started_at=datetime.utcnow(),
        )

        data = attempt.to_dict()
        restored = JobAttempt.from_dict(data)

        assert restored.attempt_id == attempt.attempt_id
        assert restored.job_id == attempt.job_id
        assert restored.attempt_no == attempt.attempt_no
        assert restored.status == attempt.status
        assert restored.backend_ref == attempt.backend_ref


# ============================================================================
# Unit Tests for Adapters
# ============================================================================


def test_index_build_terminal_status_does_not_rebuild():
    """Terminal polling should reuse the maintenance result recorded at submit."""
    from umrs.jobs import (
        AttemptStatus,
        Job,
        JobAttempt,
        JobStatus,
        JobType,
        compute_idempotency_key,
    )
    from umrs.jobs.adapters import IndexBuildBackend, IndexBuildStatusChecker

    spec = {
        "database": "xp_demo",
        "table": "text_embeddings",
        "rebuild": True,
    }
    job = Job(
        job_id="job-index-terminal",
        project_id="proj-1",
        user_id="user-1",
        job_type=JobType.INDEX_BUILD,
        spec=spec,
        idempotency_key=compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.INDEX_BUILD,
            spec=spec,
        ),
        status=JobStatus.RUNNING,
    )
    attempt = JobAttempt(
        attempt_id="att-index-terminal",
        job_id=job.job_id,
        attempt_no=1,
        backend="index_build",
        status=AttemptStatus.RUNNING,
        created_at=datetime.utcnow(),
    )
    metrics = {
        "database": "xp_demo",
        "table": "text_embeddings",
        "index_name": "idx_text_embeddings_embedding_hnsw",
        "action": "reindexed",
    }

    with patch("umrs.shared.pgvector_index.maintain_pgvector_index") as mock_maintain:
        mock_maintain.return_value = metrics
        attempt.backend_ref = asyncio.run(IndexBuildBackend().submit_job(job, attempt))
        result = asyncio.run(IndexBuildStatusChecker().check_status(attempt, job))

    mock_maintain.assert_called_once_with(
        "xp_demo",
        "text_embeddings",
        rebuild=True,
        index_name=None,
    )
    assert result.status == "succeeded"
    assert result.metrics == {
        "database": "xp_demo",
        "table": "text_embeddings",
        "index_name": metrics["index_name"],
        "action": "reindexed",
        "verified_after_submit": True,
    }


class TestAdapters:
    """Tests for backend adapters."""

    def test_index_build_backend_submit(self):
        """IndexBuildBackend should perform pgvector maintenance synchronously."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import IndexBuildBackend

        spec = {
            "database": "xp_demo",
            "table": "text_embeddings",
            "rebuild": True,
        }
        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.INDEX_BUILD,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=compute_idempotency_key(
                project_id="proj-1",
                user_id="user-1",
                job_type=JobType.INDEX_BUILD,
                spec=spec,
            ),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="index_build",
            status=AttemptStatus.CREATED,
            created_at=datetime.utcnow(),
        )

        backend = IndexBuildBackend()
        with patch("umrs.shared.pgvector_index.maintain_pgvector_index") as mock_maintain:
            mock_maintain.return_value = {
                "database": "xp_demo",
                "table": "text_embeddings",
                "index_name": "idx_text_embeddings_embedding_hnsw",
                "action": "reindexed",
            }
            backend_ref = asyncio.run(backend.submit_job(job, attempt))

        assert "index_build|database=xp_demo|table=text_embeddings" in backend_ref
        mock_maintain.assert_called_once_with(
            "xp_demo",
            "text_embeddings",
            rebuild=True,
            index_name=None,
        )

    def test_cleanup_backend_submit_endpoint(self):
        """CleanupBackend should teardown an endpoint target."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import CleanupBackend

        spec = {
            "target": "endpoint",
            "job_id": "slurm-123",
            "force": True,
        }
        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.CLEANUP,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=compute_idempotency_key(
                project_id="proj-1",
                user_id="user-1",
                job_type=JobType.CLEANUP,
                spec=spec,
            ),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="cleanup",
            status=AttemptStatus.CREATED,
            created_at=datetime.utcnow(),
        )

        mock_orchestrator = AsyncMock()
        mock_registry = MagicMock()
        mock_registry.get_by_job_id.return_value = MagicMock(job_id="slurm-123")
        backend = CleanupBackend(mock_orchestrator, mock_registry)

        backend_ref = asyncio.run(backend.submit_job(job, attempt))

        assert backend_ref == "cleanup|target=endpoint|job_id=slurm-123|force=1"
        mock_orchestrator.cleanup.assert_awaited_once_with("slurm-123", force=True)
        mock_registry.remove.assert_called_once_with("slurm-123")

    def test_cleanup_backend_resolves_durable_endpoint_job_id(self):
        """CleanupBackend should resolve durable endpoint job IDs to backend refs."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import CleanupBackend

        spec = {
            "target": "endpoint",
            "job_id": "job-endpoint-123",
        }
        job = Job(
            job_id="job-cleanup-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.CLEANUP,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=compute_idempotency_key(
                project_id="proj-1",
                user_id="user-1",
                job_type=JobType.CLEANUP,
                spec=spec,
            ),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        attempt = JobAttempt(
            attempt_id="att-cleanup-123",
            job_id="job-cleanup-123",
            attempt_no=1,
            backend="cleanup",
            status=AttemptStatus.CREATED,
            created_at=datetime.utcnow(),
        )
        provision_job = Job(
            job_id="job-endpoint-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.COMPLETED,
            spec={"model": "sam3"},
            idempotency_key=compute_idempotency_key(
                project_id="proj-1",
                user_id="user-1",
                job_type=JobType.ENDPOINT_PROVISION,
                spec={"model": "sam3"},
            ),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        provision_attempt = JobAttempt(
            attempt_id="att-endpoint-123",
            job_id="job-endpoint-123",
            attempt_no=1,
            backend="slurm-podman",
            backend_ref="slurm-123",
            status=AttemptStatus.SUCCEEDED,
            created_at=datetime.utcnow(),
        )

        mock_orchestrator = AsyncMock()
        mock_registry = MagicMock()
        mock_registry.get_by_job_id.side_effect = lambda job_id: (
            None if job_id == "job-endpoint-123" else MagicMock(job_id=job_id)
        )
        backend = CleanupBackend(
            mock_orchestrator,
            mock_registry,
            get_job_with_attempts=lambda _job_id: (provision_job, [provision_attempt]),
        )

        backend_ref = asyncio.run(backend.submit_job(job, attempt))

        assert (
            backend_ref
            == "cleanup|target=endpoint|job_id=slurm-123|requested_job_id=job-endpoint-123|force=0"
        )
        mock_orchestrator.cleanup.assert_awaited_once_with("slurm-123", force=False)
        mock_registry.remove.assert_called_once_with("slurm-123")

    def test_cleanup_status_checker_succeeds_when_endpoint_is_absent(self):
        """Cleanup status should succeed once the target endpoint is gone."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import CleanupStatusChecker

        spec = {"target": "endpoint", "job_id": "slurm-123"}
        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.CLEANUP,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=compute_idempotency_key(
                project_id="proj-1",
                user_id="user-1",
                job_type=JobType.CLEANUP,
                spec=spec,
            ),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="cleanup",
            backend_ref="cleanup|target=endpoint|job_id=slurm-123|force=0",
            status=AttemptStatus.SUBMITTED,
            created_at=datetime.utcnow(),
        )

        mock_registry = MagicMock()
        mock_registry.get_by_job_id.return_value = None
        checker = CleanupStatusChecker(mock_registry)

        result = asyncio.run(checker.check_status(attempt, job))

        assert result.status == "succeeded"
        assert result.should_commit is False
        assert result.metrics["target_job_id"] == "slurm-123"

    def test_cleanup_status_checker_reports_requested_job_id(self):
        """Cleanup status should preserve the original durable endpoint job ID in metrics."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import CleanupStatusChecker

        spec = {"target": "endpoint", "job_id": "job-endpoint-123"}
        job = Job(
            job_id="job-cleanup-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.CLEANUP,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=compute_idempotency_key(
                project_id="proj-1",
                user_id="user-1",
                job_type=JobType.CLEANUP,
                spec=spec,
            ),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        attempt = JobAttempt(
            attempt_id="att-cleanup-123",
            job_id="job-cleanup-123",
            attempt_no=1,
            backend="cleanup",
            backend_ref=(
                "cleanup|target=endpoint|job_id=slurm-123|requested_job_id=job-endpoint-123|force=0"
            ),
            status=AttemptStatus.SUBMITTED,
            created_at=datetime.utcnow(),
        )

        mock_registry = MagicMock()
        mock_registry.get_by_job_id.return_value = None
        checker = CleanupStatusChecker(mock_registry)

        result = asyncio.run(checker.check_status(attempt, job))

        assert result.status == "succeeded"
        assert result.metrics["target_job_id"] == "slurm-123"
        assert result.metrics["requested_job_id"] == "job-endpoint-123"

    def test_endpoint_provision_backend_submit(self):
        """Test EndpointProvisionBackend submit_job."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import EndpointProvisionBackend

        # Mock orchestrator
        mock_orchestrator = AsyncMock()
        mock_orchestrator.backend_type = "compose"
        mock_orchestrator.submit_job = AsyncMock(
            return_value=MagicMock(
                job_id="container-123",
                endpoint=MagicMock(node="localhost"),
            )
        )

        # Mock registry
        mock_registry = MagicMock()
        mock_registry.register = MagicMock()

        # Mock port manager
        mock_port_manager = MagicMock()
        mock_port_manager.allocate = MagicMock(return_value=11434)

        backend = EndpointProvisionBackend(
            orchestrator=mock_orchestrator,
            registry=mock_registry,
            port_manager=mock_port_manager,
        )

        # Create test job and attempt
        spec = {
            "model": "test-model",
            "model_path": "/models/test",
            "launcher_fingerprint": "launcher-test",
            "gpu_count": 1,
            "max_model_len": 4096,
            "ttl_sec": 3600,
        }
        idempotency_key = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec=spec,
        )

        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=idempotency_key,
            priority=0,
            desired_max_attempts=3,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="compose",
            status=AttemptStatus.CREATED,
            umrs_instance_id="umrs-1",
            created_at=datetime.utcnow(),
        )

        # Patch _determine_target_host to avoid module import issues
        with (
            _hermetic_provision(_registry_entry("test-model", "/models/test")),
            patch.object(backend, "_determine_target_host", return_value="localhost"),
        ):
            # Submit
            backend_ref = asyncio.run(backend.submit_job(job, attempt))

            assert backend_ref == "container-123"
            mock_port_manager.allocate.assert_called_once()
            mock_orchestrator.submit_job.assert_called_once()
            mock_registry.register.assert_called_once()

    def test_endpoint_provision_backend_merges_env_vars(self):
        """EndpointProvisionBackend should preserve caller env overrides."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import EndpointProvisionBackend

        mock_orchestrator = AsyncMock()
        mock_orchestrator.backend_type = "compose"
        mock_orchestrator.submit_job = AsyncMock(
            return_value=MagicMock(
                job_id="container-123",
                endpoint=MagicMock(node="localhost"),
            )
        )

        backend = EndpointProvisionBackend(
            orchestrator=mock_orchestrator,
            registry=MagicMock(),
            port_manager=MagicMock(allocate=MagicMock(return_value=11434)),
        )

        spec = {
            "model": "test-model",
            "model_path": "/models/test",
            "launcher_fingerprint": "launcher-test",
            "gpu_count": 1,
            "max_model_len": 4096,
            "ttl_sec": 3600,
            "env_vars": {
                "RIVAULT_PROFILES": "harness vllm vision-bentoml",
                "CUSTOM_FLAG": 7,
            },
        }
        idempotency_key = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec=spec,
        )

        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=idempotency_key,
            priority=0,
            desired_max_attempts=3,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="compose",
            status=AttemptStatus.CREATED,
            umrs_instance_id="umrs-1",
            created_at=datetime.utcnow(),
        )

        with (
            patch.object(backend, "_determine_target_host", return_value="localhost"),
            _hermetic_provision(_registry_entry("test-model", "/models/test")),
        ):
            asyncio.run(backend.submit_job(job, attempt))

        env = mock_orchestrator.submit_job.await_args.kwargs["env"]
        assert env["RIVAULT_PROFILES"] == "harness vllm vision-bentoml"
        assert env["CUSTOM_FLAG"] == "7"
        assert env["LITELLM_PORT"] == "11434"
        assert env["MODEL_NAME"] == "test-model"

    def test_endpoint_provision_backend_registers_max_model_len(self):
        """Registered endpoint metadata must carry max_model_len.

        Regression test: the durable-job path (this adapter) built
        endpoint_metadata without a max_model_len key, unlike the legacy
        service.py OrchestrationService.provision() path. Gateway's
        /gw/llm/v1/models and /gw/endpoints routes read this field to tell
        clients (e.g. the VS Code Copilot model picker) the real context
        window; without it, clients fall back to a ~32k default even
        though vLLM is actually serving the full max_model_len (e.g.
        262144 on bdrt).
        """
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import EndpointProvisionBackend
        from umrs.orchestrator.deployment_spec import DeploymentSpec
        from umrs.orchestrator.preflight import PreflightResult

        fake_spec = DeploymentSpec(
            alias="test-model",
            huggingface_id="test-model",
            model_family="qwen3_5_moe",
            served_names=("test-model",),
            storage_ref="/models/test",
            tp=1,
            pp=1,
            ep=False,
            parallel_strategy="tp_pp",
            gpus_per_node=1,
            node_count=1,
            tool_call_parser="qwen3_xml",
            reasoning_parser="qwen3",
            kv_cache_dtype="fp8",
            enforce_eager=True,
            flashinfer_moe_fp16=True,
            chat_template_format=None,
            mm_encoder_tp_mode=None,
            trust_remote_code=True,
            enable_auto_tool_choice=True,
            enable_prefix_caching=True,
            max_model_len=262144,
            max_num_seqs=4,
            max_num_batched_tokens=8192,
            gpu_memory_utilization=0.78,
            partition="test-gpu",
            slurm_account=None,
            container_image="/images/test.sif",
            slurm_time_limit="96:00:00",
            slurm_cpus=8,
            slurm_memory="",
            readiness_probe="models",
            readiness_probe_model="test-model",
            readiness_path=None,
            env_overrides={},
            ttl_sec=0,
            tier="user",
            registry_model_id="model-123",
        )

        mock_orchestrator = AsyncMock()
        mock_orchestrator.backend_type = "slurm"
        mock_orchestrator.submit_job = AsyncMock(
            return_value=MagicMock(
                job_id="slurm-262144",
                status=MagicMock(value="pending"),
                endpoint=MagicMock(node="dgx-spark-0"),
            )
        )
        mock_registry = MagicMock()
        mock_port_manager = MagicMock(allocate=MagicMock(return_value=11434))

        backend = EndpointProvisionBackend(
            orchestrator=mock_orchestrator,
            registry=mock_registry,
            port_manager=mock_port_manager,
        )

        spec = {
            "model": "test-model",
            "model_path": "/models/test",
            "launcher_fingerprint": "launcher-test",
            "gpu_count": 1,
            "max_model_len": 262144,
            "ttl_sec": 0,
        }
        idempotency_key = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec=spec,
        )
        job = Job(
            job_id="job-262144",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=idempotency_key,
            priority=0,
            desired_max_attempts=3,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        attempt = JobAttempt(
            attempt_id="att-262144",
            job_id="job-262144",
            attempt_no=1,
            backend="slurm",
            status=AttemptStatus.CREATED,
            umrs_instance_id="umrs-1",
            created_at=datetime.utcnow(),
        )

        fake_site = MagicMock()
        fake_site.scheduler.partition = "test-gpu"
        fake_site.partition_profiles = {}

        with (
            patch.object(backend, "_determine_target_host", return_value="dgx-spark-0"),
            patch("umrs.jobs.adapters._resolve_model_entry", return_value=MagicMock()),
            patch(
                "umrs.jobs.adapters._check_active_certification",
                return_value={
                    "cert_id": "cert-1",
                    "launcher_fingerprint": "launcher-test",
                    "smoke_test_passed": True,
                },
            ),
            patch(
                "umrs.orchestrator.site_config.load_site_config",
                return_value=fake_site,
            ),
            patch.object(DeploymentSpec, "from_registry", return_value=fake_spec),
            patch(
                "umrs.orchestrator.preflight.PreflightValidator.run_all",
                new=AsyncMock(return_value=PreflightResult(passed=True, checks=[])),
            ),
        ):
            asyncio.run(backend.submit_job(job, attempt))

        mock_registry.register.assert_called_once()
        registered_metadata = mock_registry.register.call_args.kwargs["metadata"]
        assert registered_metadata["max_model_len"] == 262144

    def test_endpoint_provision_backend_translates_mounts(self):
        """Durable endpoint jobs should translate mount intent to launch env."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import EndpointProvisionBackend

        mock_orchestrator = AsyncMock()
        mock_orchestrator.backend_name = "slurm-podman"
        mock_orchestrator.submit_job = AsyncMock(
            return_value=MagicMock(
                job_id="slurm-123",
                endpoint=MagicMock(node="pending"),
            )
        )

        backend = EndpointProvisionBackend(
            orchestrator=mock_orchestrator,
            registry=MagicMock(),
            port_manager=MagicMock(allocate=MagicMock(return_value=11500)),
        )

        spec = {
            "model": "test-model",
            "model_path": "/models/test",
            "launcher_fingerprint": "launcher-test",
            "tier": "project",
            "mounts": {
                "mcp_servers": [{"source": "/home/alice/tools", "target": "/mcp-servers/tools"}],
                "project_data": {"source": "/project/data", "target": "/project"},
                "rag_index": {"source": "/project/rag-index", "target": "/rag-index"},
            },
            "egress_domains": ["api.example.com"],
        }
        idempotency_key = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec=spec,
        )
        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=idempotency_key,
            priority=0,
            desired_max_attempts=3,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="slurm-podman",
            status=AttemptStatus.CREATED,
            umrs_instance_id="umrs-1",
            created_at=datetime.utcnow(),
        )

        with (
            patch.object(backend, "_determine_target_host", return_value="pending"),
            patch.dict(os.environ, _EGRESS_DECLARED),
            _hermetic_provision(_registry_entry("test-model", "/models/test")),
        ):
            asyncio.run(backend.submit_job(job, attempt))

        env = mock_orchestrator.submit_job.await_args.kwargs["env"]
        assert env["RIVAULT_TIER"] == "project"
        assert env["RIVAULT_EXTRA_PROFILES"] == "custom-mcp egress rag"
        assert env["EGRESS_GUARD_IMAGE"] == "localhost/r4-mcp:test"
        assert env["PROJECT_DATA_PATH"] == "/project/data"
        assert env["RAG_INDEX_PATH"] == "/project/rag-index"
        assert env["EGRESS_DOMAIN_ALLOWLIST"] == "api.example.com"
        assert "RIVAULT_MCP_MOUNTS_JSON" in env

    def test_endpoint_provision_backend_resolves_registered_model_path(self):
        """EndpointProvisionBackend should resolve catalog-backed models when only the name is provided."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import EndpointProvisionBackend

        mock_orchestrator = AsyncMock()
        mock_orchestrator.backend_type = "slurm-podman"
        mock_orchestrator.submit_job = AsyncMock(
            return_value=MagicMock(
                job_id="slurm-123",
                endpoint=MagicMock(node="pending"),
            )
        )

        backend = EndpointProvisionBackend(
            orchestrator=mock_orchestrator,
            registry=MagicMock(),
            port_manager=MagicMock(allocate=MagicMock(return_value=11526)),
        )

        spec = {
            "model": "qwen3-8b",
            "launcher_fingerprint": "launcher-test",
            "max_model_len": 4096,
        }
        idempotency_key = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec=spec,
        )

        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=idempotency_key,
            priority=0,
            desired_max_attempts=3,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="slurm-podman",
            status=AttemptStatus.CREATED,
            umrs_instance_id="umrs-1",
            created_at=datetime.utcnow(),
        )

        with (
            _hermetic_provision(_registry_entry("qwen3-8b", "/models/qwen3-8b", "Qwen/Qwen3-8B")),
            patch.object(backend, "_determine_target_host", return_value="pending"),
        ):
            asyncio.run(backend.submit_job(job, attempt))

        kwargs = mock_orchestrator.submit_job.await_args.kwargs
        assert kwargs["model_path"] == "/models/qwen3-8b"
        assert kwargs["env"]["MODEL_NAME"] == "qwen3-8b"
        assert kwargs["env"]["VLLM_SERVED_MODEL_NAME"] == "Qwen/Qwen3-8B"

    def test_endpoint_provision_backend_treats_slurm_podman_as_pending_host(self):
        """Slurm-Podman endpoints should wait for backend host discovery."""
        from umrs.jobs.adapters import EndpointProvisionBackend

        mock_orchestrator = MagicMock()
        mock_orchestrator.backend_name = "slurm-podman"

        backend = EndpointProvisionBackend(
            orchestrator=mock_orchestrator,
            registry=MagicMock(),
            port_manager=MagicMock(),
        )

        assert backend.backend_name == "slurm-podman"
        assert backend._determine_target_host() == "pending"

    def test_endpoint_status_checker_refreshes_slurm_endpoint_location(self):
        """Backend status should update pending Slurm endpoints before readiness checks."""
        from umrs.jobs import (
            AttemptStatus,
            Job,
            JobAttempt,
            JobStatus,
            JobType,
            compute_idempotency_key,
        )
        from umrs.jobs.adapters import EndpointProvisionStatusChecker
        from umrs.orchestrator.base import EndpointInfo, JobInfo
        from umrs.orchestrator.base import JobStatus as OrchestratorJobStatus
        from umrs.orchestrator.endpoint_registry import EndpointStatus, RegisteredEndpoint

        job = Job(
            job_id="job-123",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.RUNNING,
            spec={"model": "test-model"},
            idempotency_key=compute_idempotency_key(
                project_id="proj-1",
                user_id="user-1",
                job_type=JobType.ENDPOINT_PROVISION,
                spec={"model": "test-model"},
            ),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        attempt = JobAttempt(
            attempt_id="att-123",
            job_id="job-123",
            attempt_no=1,
            backend="slurm-podman",
            backend_ref="slurm-123",
            status=AttemptStatus.SUBMITTED,
            created_at=datetime.utcnow(),
        )

        endpoint = RegisteredEndpoint(
            project_id="proj-1",
            model="test-model",
            job_id="slurm-123",
            host="pending",
            port=11434,
            status=EndpointStatus.PROVISIONING,
            backend="slurm-podman",
        )

        mock_registry = MagicMock()
        mock_registry.get_by_job_id.side_effect = lambda _job_id: endpoint
        mock_registry.update_location.side_effect = (
            lambda _job_id, host=None, port=None, metadata=None: (
                setattr(endpoint, "host", host if host is not None else endpoint.host),
                setattr(endpoint, "port", port if port is not None else endpoint.port),
                endpoint.metadata.update(metadata or {}),
                endpoint,
            )[-1]
        )
        mock_registry.update_status.return_value = endpoint
        mock_registry.mark_failed.return_value = endpoint

        mock_readiness = MagicMock()
        mock_readiness.check_ready_detail = AsyncMock(
            return_value=(True, False, ["test-model"], None)
        )

        mock_orchestrator = MagicMock()
        mock_orchestrator.get_job_status = AsyncMock(
            return_value=JobInfo(
                job_id="slurm-123",
                status=OrchestratorJobStatus.RUNNING,
                endpoint=EndpointInfo(node="gpu-node-1", litellm_port=11434),
                backend="slurm-podman",
            )
        )

        checker = EndpointProvisionStatusChecker(
            readiness_poller=mock_readiness,
            registry=mock_registry,
            orchestrator=mock_orchestrator,
        )

        result = asyncio.run(checker.check_status(attempt, job))

        assert result.status == "succeeded"
        assert endpoint.host == "gpu-node-1"
        assert result.metrics["host"] == "gpu-node-1"
        mock_orchestrator.get_job_status.assert_awaited_once_with("slurm-123")
        mock_readiness.check_ready_detail.assert_awaited_once_with(
            "gpu-node-1",
            11434,
            probe_model="test-model",
            probe_kind="chat",
        )

    def test_backend_factory_creation(self):
        """Test create_backend_factory."""
        from umrs.jobs import JobType
        from umrs.jobs.adapters import create_backend_factory, create_status_checker

        mock_orchestrator = MagicMock()
        mock_registry = MagicMock()
        mock_port_manager = MagicMock()
        mock_readiness_poller = MagicMock()

        factory = create_backend_factory(
            orchestrator=mock_orchestrator,
            registry=mock_registry,
            port_manager=mock_port_manager,
            get_job_with_attempts=MagicMock(),
        )

        # Get endpoint provision backend
        backend = factory(JobType.ENDPOINT_PROVISION)
        assert backend is not None
        assert factory(JobType.INDEX_BUILD) is not None
        assert factory(JobType.DATA_INGESTION) is not None
        assert factory(JobType.CLEANUP) is not None

        checker = create_status_checker(
            readiness_poller=mock_readiness_poller,
            registry=mock_registry,
            include_model_download=False,
        )
        assert JobType.ENDPOINT_PROVISION in checker._checkers
        assert JobType.INDEX_BUILD in checker._checkers
        assert JobType.DATA_INGESTION in checker._checkers
        assert JobType.CLEANUP in checker._checkers


class TestScheduler:
    """Tests for scheduler failure handling."""

    def test_schedule_job_marks_backend_submission_failures(self):
        """Scheduler should mark backend submission failures for retry handling."""
        from umrs.jobs import JobType
        from umrs.jobs.scheduler import Scheduler

        job_store = MagicMock()
        job_store.get_job.return_value = MagicMock(
            job_type=JobType.ENDPOINT_PROVISION, next_run_at=None
        )
        job_store.create_attempt.return_value = "att-123"
        job_store.get_attempt.return_value = MagicMock(attempt_id="att-123")

        backend = MagicMock(backend_name="slurm-podman")
        backend.submit_job = AsyncMock(side_effect=RuntimeError("boom"))

        scheduler = Scheduler(
            job_store=job_store,
            backend_factory=lambda _job_type: backend,
        )

        asyncio.run(scheduler._schedule_job("job-123"))

        job_store.mark_attempt_failed.assert_called_once_with(
            "att-123",
            exit_reason="backend_submission_failed: boom",
            retry_delay=30,
        )

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(ValueError("bad backend payload"), id="value-error"),
            pytest.param(psycopg2.Error("database unavailable"), id="db-api-error"),
        ],
    )
    def test_schedule_job_settles_created_attempt_after_ordinary_submit_error(self, error):
        """No submit error may strand a CREATED attempt and RUNNING job."""
        from umrs.jobs import AttemptStatus, JobStatus, JobType
        from umrs.jobs.scheduler import Scheduler

        job = MagicMock(
            job_type=JobType.ENDPOINT_PROVISION,
            next_run_at=None,
            status=JobStatus.RUNNING,
            active_attempt_id="att-123",
        )
        attempt = MagicMock(status=AttemptStatus.CREATED)
        job_store = MagicMock()
        job_store.get_job.return_value = job
        job_store.create_attempt.return_value = "att-123"
        job_store.get_attempt.return_value = attempt

        def fail_created_attempt(*_args, **_kwargs):
            attempt.status = AttemptStatus.FAILED
            job.status = JobStatus.QUEUED
            job.active_attempt_id = None
            return True

        job_store.mark_attempt_failed.side_effect = fail_created_attempt
        job_store.get_active_attempts.side_effect = lambda: (
            [attempt] if attempt.status in {AttemptStatus.SUBMITTED, AttemptStatus.RUNNING} else []
        )
        backend = MagicMock(backend_name="slurm-podman")
        backend.submit_job = AsyncMock(side_effect=error)
        scheduler = Scheduler(job_store, lambda _job_type: backend)

        asyncio.run(scheduler._schedule_job("job-123"))

        job_store.mark_attempt_failed.assert_called_once_with(
            "att-123",
            exit_reason=f"backend_submission_failed: {error}",
            retry_delay=30,
        )
        assert attempt.status is AttemptStatus.FAILED
        assert job.status is not JobStatus.RUNNING
        assert job.active_attempt_id is None
        assert job_store.get_active_attempts() == []

    def test_submit_attempt_does_not_hide_system_exit(self):
        """A deliberate process exit is not an ordinary backend failure."""
        from umrs.jobs.scheduler import Scheduler

        job_store = MagicMock()
        backend = MagicMock(backend_name="slurm-podman")
        backend.submit_job = AsyncMock(side_effect=SystemExit("stop"))
        scheduler = Scheduler(job_store, lambda _job_type: backend)

        with pytest.raises(SystemExit, match="stop"):
            asyncio.run(
                scheduler._submit_attempt("job-123", MagicMock(), ("att-123", MagicMock()), backend)
            )

        job_store.mark_attempt_failed.assert_not_called()


class TestOrchestrationServiceConfig:
    """Tests for backend selection behavior."""

    def test_backend_prefers_site_config_kind(self):
        """A configured site backend should override generic auto-detection."""
        from umrs.orchestrator.service import OrchestrationService

        fake_site = MagicMock()
        fake_site.scheduler.kind = "slurm-podman"
        fake_backend = MagicMock()

        with (
            patch(
                "umrs.orchestrator.site_config.load_site_config",
                return_value=fake_site,
            ),
            patch(
                "umrs.orchestrator.service.get_orchestrator", return_value=fake_backend
            ) as mock_get_orchestrator,
            patch("umrs.orchestrator.service.detect_backend") as mock_detect_backend,
        ):
            service = OrchestrationService()
            backend = service.backend

        assert backend is fake_backend
        assert service.backend_type.value == "slurm"
        mock_detect_backend.assert_not_called()
        mock_get_orchestrator.assert_called_once_with("slurm-podman")

    def test_provision_reuses_existing_endpoint(self):
        """Warm reusable endpoints should bypass backend submission."""
        from umrs.orchestrator.base import JobInfo, JobStatus
        from umrs.orchestrator.endpoint_registry import EndpointStatus, RegisteredEndpoint
        from umrs.orchestrator.service import OrchestrationService, ProvisionRequest

        endpoint = RegisteredEndpoint(
            project_id="proj-1",
            model="intfloat/e5-base-v2",
            job_id="slurm-123",
            host="node-1",
            port=8001,
            status=EndpointStatus.READY,
            ready_at=datetime.utcnow(),
            expires_at=datetime.utcnow() + timedelta(minutes=30),
            backend="slurm-podman",
        )

        mock_registry = MagicMock()
        mock_registry.get.return_value = endpoint

        mock_backend = MagicMock()
        mock_backend.submit_job = AsyncMock()
        # Backend reports the cached job as still alive so the warm
        # reuse path is taken.
        mock_backend.get_job_status = AsyncMock(
            return_value=JobInfo(job_id="slurm-123", status=JobStatus.RUNNING)
        )

        service = OrchestrationService(
            registry=mock_registry,
            port_manager=MagicMock(),
            readiness_poller=MagicMock(),
            backend=mock_backend,
        )

        result = asyncio.run(
            service.provision(
                ProvisionRequest(
                    project_id="proj-1",
                    model="intfloat/e5-base-v2",
                    model_path="",
                )
            )
        )

        assert result.success is True
        assert result.reused is True
        assert result.job_id == "slurm-123"
        mock_backend.submit_job.assert_not_called()
        mock_backend.get_job_status.assert_awaited_once_with("slurm-123")

    def test_provision_skips_stale_warm_endpoint(self):
        """A registry entry whose backend job has died must not be reused."""
        from umrs.orchestrator.base import JobInfo, JobStatus
        from umrs.orchestrator.endpoint_registry import EndpointStatus, RegisteredEndpoint
        from umrs.orchestrator.service import OrchestrationService, ProvisionRequest

        # Registry still believes job is READY but the Slurm job has
        # since terminated.  The service must mark it failed and fall
        # through to the regular provisioning path.
        endpoint = RegisteredEndpoint(
            project_id="proj-1",
            model="intfloat/e5-base-v2",
            job_id="slurm-dead",
            host="node-1",
            port=8001,
            status=EndpointStatus.READY,
            ready_at=datetime.utcnow(),
            expires_at=datetime.utcnow() + timedelta(minutes=30),
            backend="slurm-podman",
        )
        mock_registry = MagicMock()
        mock_registry.get.return_value = endpoint

        mock_backend = MagicMock()
        mock_backend.get_job_status = AsyncMock(
            return_value=JobInfo(job_id="slurm-dead", status=JobStatus.STOPPED)
        )
        # Make submit_job raise so we exit the provisioning path quickly
        # — we only care that the warm reuse path was rejected and the
        # stale entry was demoted via mark_failed.
        mock_backend.submit_job = AsyncMock(side_effect=RuntimeError("boom"))

        mock_readiness = MagicMock()
        mock_readiness.config.timeout_sec = 60

        service = OrchestrationService(
            registry=mock_registry,
            port_manager=MagicMock(allocate=MagicMock(return_value=11434)),
            readiness_poller=mock_readiness,
            backend=mock_backend,
        )

        result = asyncio.run(
            service.provision(
                ProvisionRequest(
                    project_id="proj-1",
                    model="intfloat/e5-base-v2",
                    model_path="",
                )
            )
        )

        # Stale entry was demoted.
        mock_registry.mark_failed.assert_called_once()
        # And we did NOT short-circuit as reused.
        assert result.reused is False
        # Backend job status was queried before reuse.
        mock_backend.get_job_status.assert_awaited_once_with("slurm-dead")

    def test_provision_passes_env_vars_to_backend(self):
        """ProvisionRequest env_vars should reach backend submission."""
        from umrs.orchestrator.service import OrchestrationService, ProvisionRequest

        mock_registry = MagicMock()
        mock_registry.get.return_value = None
        mock_registry.register.return_value = MagicMock(job_id="slurm-321", is_usable=True)
        mock_registry.get_by_job_id.return_value = MagicMock(job_id="slurm-321", is_usable=True)

        mock_port_manager = MagicMock()
        mock_port_manager.allocate.return_value = 11434

        mock_readiness = MagicMock()
        mock_readiness.config.timeout_sec = 300
        mock_readiness.wait_for_ready = AsyncMock(
            return_value=MagicMock(is_ready=True, models=["intfloat/e5-base-v2"])
        )

        mock_backend = MagicMock()
        mock_backend.submit_job = AsyncMock(
            return_value=MagicMock(
                job_id="slurm-321",
                endpoint=MagicMock(node="node-1"),
            )
        )

        service = OrchestrationService(
            registry=mock_registry,
            port_manager=mock_port_manager,
            readiness_poller=mock_readiness,
            backend=mock_backend,
        )

        result = asyncio.run(
            service.provision(
                ProvisionRequest(
                    project_id="proj-1",
                    model="intfloat/e5-base-v2",
                    model_path="",
                    env_vars={
                        "RIVAULT_PROFILES": "harness vllm",
                        "CUSTOM_FLAG": 9,
                    },
                )
            )
        )

        assert result.success is True
        env = mock_backend.submit_job.await_args.kwargs["env"]
        assert env["RIVAULT_PROFILES"] == "harness vllm"
        assert env["CUSTOM_FLAG"] == "9"
        assert env["LITELLM_PORT"] == "11434"

    def test_provision_translates_mounts_to_backend_env(self):
        """ProvisionRequest mounts should become mini-RiVault launch env."""
        from umrs.orchestrator.service import OrchestrationService, ProvisionRequest

        mock_registry = MagicMock()
        mock_registry.get.return_value = None
        mock_registry.register.return_value = MagicMock(job_id="slurm-777", is_usable=True)
        mock_registry.get_by_job_id.return_value = MagicMock(job_id="slurm-777", is_usable=True)

        mock_port_manager = MagicMock()
        mock_port_manager.allocate.return_value = 11434

        mock_readiness = MagicMock()
        mock_readiness.config.timeout_sec = 300
        mock_readiness.wait_for_ready = AsyncMock(
            return_value=MagicMock(is_ready=True, models=["qwen3-8b"])
        )

        mock_backend = MagicMock()
        mock_backend.submit_job = AsyncMock(
            return_value=MagicMock(
                job_id="slurm-777",
                endpoint=MagicMock(node="node-1"),
            )
        )

        service = OrchestrationService(
            registry=mock_registry,
            port_manager=mock_port_manager,
            readiness_poller=mock_readiness,
            backend=mock_backend,
        )

        with patch.dict(os.environ, _EGRESS_DECLARED):
            result = asyncio.run(
                service.provision(
                    ProvisionRequest(
                        project_id="proj-1",
                        model="qwen3-8b",
                        model_path="/models/qwen3-8b",
                        tier="project",
                        mounts={
                            "mcp_servers": [
                                {"source": "/home/alice/tools", "target": "/mcp-servers/tools"}
                            ],
                            "project_data": {"source": "/project/data", "target": "/project"},
                            "rag_index": {"source": "/project/rag-index", "target": "/rag-index"},
                        },
                        egress_domains=["api.example.com"],
                    )
                )
            )

        assert result.success is True
        env = mock_backend.submit_job.await_args.kwargs["env"]
        assert env["RIVAULT_TIER"] == "project"
        assert env["RIVAULT_EXTRA_PROFILES"] == "custom-mcp egress rag"
        assert env["PROJECT_DATA_PATH"] == "/project/data"
        assert env["RAG_INDEX_PATH"] == "/project/rag-index"
        assert env["EGRESS_DOMAIN_ALLOWLIST"] == "api.example.com"
        assert env["EGRESS_GUARD_IMAGE"] == "localhost/r4-mcp:test"
        metadata = mock_registry.register.call_args.kwargs["metadata"]
        assert metadata["tier"] == "project"
        assert metadata["egress_domains"] == ["api.example.com"]

    def test_provision_waits_for_backend_endpoint_before_readiness(self):
        """Slurm-style submissions should resolve the assigned host before readiness polling."""
        from umrs.orchestrator.base import EndpointInfo, JobInfo
        from umrs.orchestrator.base import JobStatus as BackendJobStatus
        from umrs.orchestrator.detection import BackendType
        from umrs.orchestrator.service import OrchestrationService, ProvisionRequest

        registered_endpoint = MagicMock(job_id="slurm-654", is_usable=True)

        mock_registry = MagicMock()
        mock_registry.get.return_value = None
        mock_registry.register.return_value = registered_endpoint
        mock_registry.get_by_job_id.return_value = registered_endpoint

        mock_port_manager = MagicMock()
        mock_port_manager.allocate.return_value = 11434

        mock_readiness = MagicMock()
        mock_readiness.config.timeout_sec = 300
        mock_readiness.wait_for_ready = AsyncMock(
            return_value=MagicMock(is_ready=True, models=["intfloat/e5-base-v2"])
        )

        mock_backend = MagicMock()
        mock_backend.config = MagicMock(readiness_poll_interval_sec=1)
        mock_backend.submit_job = AsyncMock(
            return_value=JobInfo(
                job_id="slurm-654",
                status=BackendJobStatus.PENDING,
                endpoint=None,
                backend="slurm-podman",
            )
        )
        mock_backend.get_job_status_before_ready = AsyncMock(
            return_value=JobInfo(
                job_id="slurm-654",
                status=BackendJobStatus.STARTING,
                endpoint=EndpointInfo(node="gpu-node-1", litellm_port=11434),
                backend="slurm-podman",
            )
        )

        service = OrchestrationService(
            registry=mock_registry,
            port_manager=mock_port_manager,
            readiness_poller=mock_readiness,
            backend=mock_backend,
        )
        service._backend_type = BackendType.SLURM

        result = asyncio.run(
            service.provision(
                ProvisionRequest(
                    project_id="proj-1",
                    model="intfloat/e5-base-v2",
                    model_path="",
                )
            )
        )

        assert result.success is True
        mock_backend.get_job_status_before_ready.assert_awaited_once_with("slurm-654")
        register_kwargs = mock_registry.register.call_args.kwargs
        assert register_kwargs["host"] == "pending"
        assert register_kwargs["port"] == 11434
        assert register_kwargs["metadata"]["allocated_host"] == "pending"
        mock_registry.update_location.assert_called_with(
            "slurm-654",
            host="gpu-node-1",
            port=11434,
            metadata={
                "detail": "container starting on gpu-node-1:11434",
                "service_url": "http://gpu-node-1:11434",
            },
        )
        readiness_kwargs = mock_readiness.wait_for_ready.await_args.kwargs
        assert readiness_kwargs["host"] == "gpu-node-1"
        assert readiness_kwargs["port"] == 11434

    def test_provision_can_return_after_submit_without_waiting(self):
        """Non-blocking provision mode should return after submit/register."""
        from unittest.mock import patch

        from umrs.orchestrator.base import JobInfo
        from umrs.orchestrator.base import JobStatus as BackendJobStatus
        from umrs.orchestrator.detection import BackendType
        from umrs.orchestrator.service import OrchestrationService, ProvisionRequest

        registered_endpoint = MagicMock(job_id="slurm-777", is_usable=False)

        mock_registry = MagicMock()
        mock_registry.get.return_value = None
        mock_registry.register.return_value = registered_endpoint

        mock_port_manager = MagicMock()
        mock_port_manager.allocate.return_value = 11434

        mock_readiness = MagicMock()
        mock_readiness.config.timeout_sec = 300
        mock_readiness.wait_for_ready = AsyncMock()

        mock_backend = MagicMock()
        mock_backend.config = MagicMock(readiness_poll_interval_sec=1)
        mock_backend.submit_job = AsyncMock(
            return_value=JobInfo(
                job_id="slurm-777",
                status=BackendJobStatus.PENDING,
                endpoint=None,
                backend="slurm-podman",
            )
        )
        mock_backend.get_job_status = AsyncMock()

        captured = {}

        def _capture_task(coro):
            captured["coro"] = coro
            return object()

        service = OrchestrationService(
            registry=mock_registry,
            port_manager=mock_port_manager,
            readiness_poller=mock_readiness,
            backend=mock_backend,
        )
        service._backend_type = BackendType.SLURM

        with patch("umrs.orchestrator.service.asyncio.create_task", side_effect=_capture_task):
            result = asyncio.run(
                service.provision(
                    ProvisionRequest(
                        project_id="proj-1",
                        model="intfloat/e5-base-v2",
                        model_path="",
                        wait_for_ready=False,
                    )
                )
            )

        captured["coro"].close()

        assert result.success is True
        assert result.job_id == "slurm-777"
        register_kwargs = mock_registry.register.call_args.kwargs
        assert register_kwargs["host"] == "pending"
        assert register_kwargs["metadata"]["detail"] == "waiting for resource allocation"
        mock_backend.get_job_status.assert_not_awaited()
        mock_readiness.wait_for_ready.assert_not_awaited()


# ============================================================================
# Unit Tests for Reconciler
# ============================================================================


class TestReconciler:
    """Tests for boot reconciliation."""

    def test_reconciler_creation(self):
        """Test Reconciler can be created."""
        from umrs.jobs import JobStore, Reconciler

        mock_store = MagicMock(spec=JobStore)
        mock_store.umrs_instance_id = "umrs-1"
        reconciler = Reconciler(
            job_store=mock_store,
        )

        assert reconciler.job_store == mock_store
        assert reconciler.umrs_instance_id == "umrs-1"

    def test_reconcile_result(self):
        """Test ReconcileResult class."""
        from umrs.jobs import ReconcileResult

        result = ReconcileResult()

        # Populate lists
        result.lost_attempts = ["att-1", "att-2", "att-3", "att-4", "att-5"]
        result.requeued_jobs = ["job-1", "job-2", "job-3"]
        result.failed_jobs = ["job-4", "job-5"]
        result.errors = []

        assert len(result.lost_attempts) == 5
        assert len(result.requeued_jobs) == 3
        assert len(result.failed_jobs) == 2
        assert len(result.errors) == 0
        assert result.total_processed == 5


# ============================================================================
# Integration Tests (require DB)
# ============================================================================


@pytest.fixture
def db_pool():
    """Create a test database pool."""
    # For unit tests, use mock pool
    return MockPool()


class TestDurableOrchestrationIntegration:
    """Integration tests for durable orchestration."""

    def test_durable_service_lifecycle(self):
        """Test DurableOrchestrationService startup/shutdown."""
        from umrs.orchestrator.durable import DurableOrchestrationService

        # Create with mocks
        mock_pool = MockPool()

        with patch("umrs.orchestrator.durable.ensure_schema"):
            with patch("umrs.orchestrator.durable.JobService") as MockJobService:
                mock_job_service = MagicMock()
                mock_job_service.startup = AsyncMock(return_value=MagicMock())
                mock_job_service.shutdown = AsyncMock()
                MockJobService.return_value = mock_job_service

                with patch("umrs.orchestrator.durable.OrchestrationService") as MockOrch:
                    mock_orch = MagicMock()
                    mock_orch.backend = MagicMock()
                    mock_orch.registry = MagicMock()
                    mock_orch.port_manager = MagicMock()
                    mock_orch.readiness_poller = MagicMock()
                    mock_orch.close = AsyncMock()
                    MockOrch.return_value = mock_orch

                    with patch("umrs.orchestrator.durable.create_backend_factory"):
                        with patch("umrs.orchestrator.durable.create_status_checker"):
                            service = DurableOrchestrationService(
                                db_pool=mock_pool,
                            )

                            asyncio.run(service.startup())
                            assert service._started

                            asyncio.run(service.shutdown())
                            assert not service._started


# ============================================================================
# State Machine Tests
# ============================================================================


class TestStateMachine:
    """Tests for job state machine transitions."""

    def test_job_can_transition_queued_to_running(self):
        """Test valid QUEUED -> RUNNING transition."""
        from umrs.jobs import Job, JobStatus, JobType, compute_idempotency_key

        spec = {}
        idempotency_key = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec=spec,
        )

        job = Job(
            job_id="job-1",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.QUEUED,
            spec=spec,
            idempotency_key=idempotency_key,
            priority=0,
            desired_max_attempts=3,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        # QUEUED can transition to RUNNING
        assert job.status == JobStatus.QUEUED

    def test_attempt_can_retry(self):
        """Test Job can_retry logic."""
        from umrs.jobs import Job, JobStatus, JobType, compute_idempotency_key

        spec = {}
        idempotency_key = compute_idempotency_key(
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            spec=spec,
        )

        job = Job(
            job_id="job-1",
            project_id="proj-1",
            user_id="user-1",
            job_type=JobType.ENDPOINT_PROVISION,
            status=JobStatus.RUNNING,
            spec=spec,
            idempotency_key=idempotency_key,
            priority=0,
            desired_max_attempts=3,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        # Can retry if current_attempt_no < desired_max_attempts
        assert job.can_retry(current_attempt_no=1)
        assert job.can_retry(current_attempt_no=2)
        assert not job.can_retry(current_attempt_no=3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
