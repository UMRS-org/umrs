"""One new user, the ``umrs`` command only, one small local model.

An administrator installs a server, adds a user and starts the server. The
user logs in, uploads a few text lines and exports their embeddings. Every
step is the real command in a child process with its own scratch home; the
object store and the database are real. The user's commands carry no admin
token. On this plain ZeroMQ path the token only supplies the user name;
its signature is not verified, so this is not an authentication test.

For throwaway services only: a run sets the password of the Postgres role
``umrs_server_db_user`` on the cluster it is pointed at (see the support
module). It runs where the environment names such services with test-only
variables (the UMRS core CI job does) and is skipped elsewhere. No
``integration`` marker: the gate is the module's own variable list.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from tests import umrs_only_journey_support as journey

requires_services = pytest.mark.skipif(
    bool(journey.missing_gate_variables()), reason=journey.gate_reason()
)


@pytest.fixture
def site(tmp_path: Path) -> Iterator[journey.Site]:
    site = journey.new_site(tmp_path, journey.Services.from_env())
    try:
        yield site
    finally:
        journey.remove_site(site)


def _administrator_sets_up(site: journey.Site) -> str:
    """Install the server, add the user, start the server; return the token."""
    journey.refuse_a_postgres_in_use(site.services)
    journey.build_tiny_encoder(site.model_dir)
    journey.write_site_files(site)
    journey.create_site_database(site)
    journey.migrate_site_database(site)
    # The server refuses an empty user list, so the first user comes first.
    site.admin(
        "--config", str(site.conf), "--no-reload", "user", "add", site.username,
        "--fullname", "Journey User", "--role", "user",
    )  # fmt: skip
    journey.set_bucket_model(site)
    journey.start_server(site)
    journey.hand_over_s3_key_file(site)
    return journey.issue_token(site)


def _user_indexes_lines(site: journey.Site, token: str, export: Path) -> list[dict]:
    """Log in, upload the lines, export the embeddings; ``umrs`` only."""
    port = str(site.control_port)
    first, last = site.data_ports
    site.umrs(
        "login", "--host", "127.0.0.1", "--port", port,
        "--api-key", token, "--profile-name", "journey",
    )  # fmt: skip
    # ``umrs login`` assumes the object store on port 9000. This second
    # command is how a user names another address today.
    site.umrs(
        "profile", "init", "--name", "journey", "--mode", "direct",
        "--host", "127.0.0.1", "--control-port", port,
        "--data-port-start", str(first), "--data-port-end", str(last),
        "--minio-url", site.services.s3_endpoint, "--force",
    )  # fmt: skip
    lines = site.user_home / "lines.txt"
    lines.write_text("\n".join(journey.LINES) + "\n", encoding="utf-8")
    site.umrs("data", "upload", str(lines), site.bucket_alias)
    return journey.export_until(site, export, len(journey.LINES))


@requires_services
def test_new_user_indexes_text_lines_with_umrs_only(site: journey.Site) -> None:
    token = _administrator_sets_up(site)

    rows = _user_indexes_lines(site, token, site.user_home / "embeddings.csv")

    assert len(rows) == len(journey.LINES)
    assert len({row["s3_object"] for row in rows}) == len(journey.LINES)
    assert len({row["embedding"] for row in rows}) == len(journey.LINES)
    for row in rows:
        assert len(json.loads(row["embedding"])) == journey.VECTOR_SIZE


@pytest.fixture
def isolated_site(tmp_path: Path) -> journey.Site:
    """Synthetic addresses only; these tests never contact a service."""
    services = journey.Services(
        "http://s3.invalid",
        "test-key",
        "test-secret",
        "http://iam.invalid",
        "pg.invalid",
        "5432",
        "test-user",
        "test-password",
    )
    return journey.Site(services, tmp_path, "1234abcd", 24000)


def test_server_is_loopback_offline_and_has_bounded_pool(
    isolated_site: journey.Site,
) -> None:
    env = isolated_site.server_env()
    assert env["UMRS_TUNNEL_MODE"] == "1"
    assert env["UMRS_POOL_MAX_WORKERS"] == "2"
    assert env["UMRS_HTTP_SIDECAR_ENABLED"] == "false"
    assert env["UMRS_DISABLE_DURABLE_RUNTIME"] == "1"
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"


def test_generic_service_variables_do_not_open_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in journey.GATE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "pg.invalid")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")
    assert journey.missing_gate_variables() == list(journey.GATE_VARIABLES)
    assert "UMRS_TEST_DB_URL" in journey.gate_reason()


def test_timeout_hides_command_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    argv = ["umrs", "login", "--host", "localhost", "--api-key", "test-token"]
    expired = subprocess.TimeoutExpired(argv, 1, output=b"partial output")
    monkeypatch.setattr(journey.subprocess, "run", Mock(side_effect=expired))
    with pytest.raises(AssertionError, match="partial output") as caught:
        journey.run_command(argv, {}, tmp_path)
    assert "test-token" not in str(caught.value)
    assert caught.value.__suppress_context__


@pytest.mark.parametrize("failed_step", ["stop_server", "_delete_user"])
def test_cleanup_drops_databases_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    isolated_site: journey.Site,
    failed_step: str,
) -> None:
    isolated_site.config_dir.mkdir(parents=True)
    isolated_site.admin_key_file.touch()
    monkeypatch.setattr(journey, "stop_server", Mock())
    monkeypatch.setattr(journey, "_delete_user", Mock())
    monkeypatch.setattr(journey, failed_step, Mock(side_effect=AssertionError("failed")))
    drop = Mock()
    monkeypatch.setattr(journey, "_database_statement", drop)
    with pytest.raises(AssertionError, match="failed"):
        journey.remove_site(isolated_site)
    assert [call.args[2] for call in drop.call_args_list] == [
        isolated_site.umrs_db,
        isolated_site.site_db,
    ]
    assert not isolated_site.admin_key_file.exists()


def test_admin_key_file_goes_when_the_teardown_is_cut_short(
    isolated_site: journey.Site,
) -> None:
    """xdist kills an interrupted worker while the user is being deleted."""
    isolated_site.config_dir.mkdir(parents=True)
    isolated_site.admin_key_file.touch()
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    isolated_site.process = subprocess.Popen(sleeper, start_new_session=True)
    watchdog = journey._start_watchdog(isolated_site.process.pid, isolated_site.admin_key_file)
    isolated_site.watchdog = watchdog
    journey.stop_server(isolated_site)
    assert isolated_site.process.returncode is not None
    assert isolated_site.admin_key_file.exists()
    # A killed test process closes its end of the pipe; nothing else runs.
    if watchdog.stdin is not None and not watchdog.stdin.closed:
        watchdog.stdin.close()
    watchdog.wait(timeout=30)
    assert not isolated_site.admin_key_file.exists()


def test_cleanup_attempts_second_drop_when_first_fails(
    monkeypatch: pytest.MonkeyPatch,
    isolated_site: journey.Site,
) -> None:
    isolated_site.config_dir.mkdir(parents=True)
    isolated_site.admin_key_file.touch()
    monkeypatch.setattr(journey, "stop_server", Mock())
    monkeypatch.setattr(journey, "_delete_user", Mock())
    drop = Mock(side_effect=[RuntimeError("first drop failed"), None])
    monkeypatch.setattr(journey, "_database_statement", drop)
    with pytest.raises(RuntimeError, match="first drop failed"):
        journey.remove_site(isolated_site)
    assert [call.args[2] for call in drop.call_args_list] == [
        isolated_site.umrs_db,
        isolated_site.site_db,
    ]
    assert not isolated_site.admin_key_file.exists()


def test_cleanup_reports_leftover_resources(
    monkeypatch: pytest.MonkeyPatch,
    isolated_site: journey.Site,
) -> None:
    monkeypatch.setattr(journey, "stop_server", Mock())
    monkeypatch.setattr(journey, "_delete_user", Mock())
    monkeypatch.setattr(journey, "_database_statement", Mock())
    monkeypatch.setattr(journey, "left_on_services", Mock(return_value=["bucket leftover"]))
    with pytest.raises(AssertionError, match="bucket leftover"):
        journey.remove_site(isolated_site)


def test_journey_rejects_identical_vectors(
    monkeypatch: pytest.MonkeyPatch,
    isolated_site: journey.Site,
) -> None:
    rows = [
        {"s3_object": str(index), "embedding": json.dumps([0.0] * journey.VECTOR_SIZE)}
        for index in range(len(journey.LINES))
    ]
    monkeypatch.setattr(__name__ + "._administrator_sets_up", Mock(return_value="token"))
    monkeypatch.setattr(__name__ + "._user_indexes_lines", Mock(return_value=rows))
    with pytest.raises(AssertionError):
        test_new_user_indexes_text_lines_with_umrs_only(isolated_site)


def test_existing_role_with_other_password_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    isolated_site: journey.Site,
) -> None:
    import contextlib

    import psycopg2

    cursor = Mock()
    cursor.fetchone.return_value = (1,)
    monkeypatch.setattr(journey, "_superuser", lambda _: contextlib.nullcontext(cursor))
    connect = Mock(side_effect=psycopg2.OperationalError("password authentication failed"))
    monkeypatch.setattr(journey, "_connect", connect)
    with pytest.raises(AssertionError, match="throwaway services only"):
        journey.refuse_a_postgres_in_use(isolated_site.services)
    connect.assert_called_once_with(isolated_site.services, journey.SERVER_ROLE)


def test_cleanup_cannot_silently_pass_when_inspection_fails(
    monkeypatch: pytest.MonkeyPatch,
    isolated_site: journey.Site,
) -> None:
    monkeypatch.setattr(journey, "stop_server", Mock())
    monkeypatch.setattr(journey, "_delete_user", Mock())
    monkeypatch.setattr(journey, "_database_statement", Mock())
    monkeypatch.setattr(journey, "left_on_services", Mock(side_effect=OSError("offline")))
    with pytest.raises(AssertionError, match="may still be there"):
        journey.remove_site(isolated_site)
