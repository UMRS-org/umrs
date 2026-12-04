"""The stand-alone compose stack migrates its database before the server boots.

Before 2026-12-04 ``docker/docker-compose.yml`` started ``umrs-server``
straight on a Postgres that only ran ``init_pgvector.sql``: nothing applied
the numbered migrations (the server never does), so a stand-alone stack ran
without ``schema_migrations`` and every table the migrations own. A one-shot
``migrate`` service on the server's image now runs the migration runner
(``umrs.migrations.apply_migrations``) on the pool the server itself builds
from the same ``DB_*`` settings, and the server waits for it to exit 0. The
target database is not spelled out a second time (review 2026-12-04: a
hard-coded DSN drifts from the server's settings). The Postgres service also gained the ``ports:`` key its
``"5432:5432"`` entry had lost (it sat in ``environment``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

COMPOSE = Path(__file__).resolve().parents[1] / "docker" / "docker-compose.yml"


@pytest.fixture(scope="module")
def services() -> dict:
    return yaml.safe_load(COMPOSE.read_text())["services"]


def _env(service: dict) -> dict[str, str]:
    env = service.get("environment") or {}
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return dict(item.split("=", 1) for item in env)


def test_migrate_runs_the_migration_runner_on_the_server_image(services):
    migrate, server = services["migrate"], services["umrs-server"]
    assert migrate["build"] == server["build"]
    assert migrate["image"] == server["image"]
    command = " ".join(migrate["command"])
    assert "apply_migrations" in command
    assert "build_durable_job_db_pool_from_env" in command
    assert migrate.get("restart") == "no"


def test_the_migrate_command_is_valid_python(services):
    command = services["migrate"]["command"]
    assert command[:2] == ["python", "-c"]
    compile(command[2], "<migrate>", "exec")


def test_migrate_targets_the_database_the_server_uses(services):
    migrate_env = _env(services["migrate"])
    server_env = _env(services["umrs-server"])
    pool_keys = ("DB_HOST", "DB_PORT", "DB_SUPERUSER", "DB_SUPERUSER_PASSWORD", "UMRS_JOBS_DB")
    for key in pool_keys:
        assert migrate_env.get(key) == server_env.get(key), key
    # No second spelling of the target that could drift from the pool's.
    assert "DATABASE_URL" not in migrate_env


def test_server_waits_for_a_successful_migration(services):
    depends = services["umrs-server"]["depends_on"]
    assert depends["migrate"] == {"condition": "service_completed_successfully"}
    assert services["migrate"]["depends_on"]["postgres"] == {"condition": "service_healthy"}
    assert "healthcheck" in services["postgres"]


def test_postgres_publishes_its_port_and_no_stray_environment(services):
    postgres = services["postgres"]
    assert "5432:5432" in postgres["ports"]
    assert all("=" in item for item in postgres["environment"])
