"""Generic front lifecycle scripts require external operator inventory."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "deploy" / "umrs-front"
MODEL_TESTS = ROOT / "src" / "umrs" / "mini-rivault-llm" / "tests"


def _isolated_script(tmp_path: Path, name: str) -> Path:
    target = tmp_path / name
    shutil.copyfile(FRONT / name, target)
    return target


def _fake_podman(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "podman.log"
    executable = bindir / "podman"
    executable.write_text(
        """#!/bin/bash
case "${1:-}" in
    info) exit 0 ;;
    image) exit 1 ;;
esac
printf '%s\n' "$*" >> "$PODMAN_TEST_LOG"
if [[ "${1:-}" == "run" ]]; then
    exit "${PODMAN_TEST_RUN_STATUS:-0}"
fi
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    env = {
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "PODMAN_TEST_LOG": str(log),
        "XDG_RUNTIME_DIR": str(tmp_path),
        "HOME": str(tmp_path),
    }
    return env, log


def _run_script(script: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=10,
    )


def _write_start_env(tmp_path: Path, updates: dict[str, str] | None = None) -> None:
    config_root = tmp_path / "site-config"
    settings = {
        "UMRS_FRONT_CLUSTERS": "alpha,beta",
        "UMRS_FRONT_CONFIG_ROOT": str(config_root),
        "UMRS_FRONT_COMPOSE_FILE": str(tmp_path / "compose.yaml"),
        "S3_ROOT_USER": "test-user",
        "S3_ROOT_PASSWORD": "test-password",
        "POSTGRES_PASSWORD": "test-password",
        "UMRS_RAG_ENABLE": "false",
        "UMRS_FRONT_ENABLE_DOCMODELS": "false",
        "ALPHA_S3_TUNNEL_ENABLED": "false",
        "BETA_S3_TUNNEL_ENABLED": "false",
    }
    for cluster, prefix, http_port, zmq_port, range_start in (
        ("alpha", "ALPHA", "18000", "19000", "19100"),
        ("beta", "BETA", "18001", "19001", "19200"),
    ):
        settings[f"UMRS_{prefix}_PORT"] = http_port
        settings[f"UMRS_{prefix}_ZMQ_PORT"] = zmq_port
        settings[f"UMRS_{prefix}_DATA_PORT_RANGE"] = f"{range_start}-{int(range_start) + 3}"
        settings[f"POSTGRES_DB_{prefix}"] = f"{cluster}_db"
        site_dir = config_root / f"{cluster}-front"
        site_dir.mkdir(parents=True, exist_ok=True)
        (site_dir / "site.yaml").write_text(f"name: {cluster}-front\n", encoding="utf-8")
    settings.update(updates or {})
    (tmp_path / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    lines = [f"{name}={value}" for name, value in settings.items()]
    (tmp_path / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_setup_refuses_to_create_env_without_an_external_template(tmp_path: Path) -> None:
    script = _isolated_script(tmp_path, "setup.sh")
    env, podman_log = _fake_podman(tmp_path)
    result = _run_script(script, env)
    assert result.returncode == 1
    assert "UMRS_FRONT_ENV_TEMPLATE" in result.stderr
    assert not podman_log.exists()  # no install or lifecycle work was attempted


def test_stop_requires_an_explicit_cluster_list(tmp_path: Path) -> None:
    script = _isolated_script(tmp_path, "stop.sh")
    env, podman_log = _fake_podman(tmp_path)
    env["UMRS_FRONT_COMPOSE_FILE"] = str(tmp_path / "compose.yaml")
    result = _run_script(script, env)
    assert result.returncode == 2
    assert "UMRS_FRONT_CLUSTERS" in result.stderr
    assert not podman_log.exists()


def test_stop_derives_container_names_from_the_external_list(tmp_path: Path) -> None:
    script = _isolated_script(tmp_path, "stop.sh")
    compose = tmp_path / "compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")
    env, podman_log = _fake_podman(tmp_path)
    env["UMRS_FRONT_COMPOSE_FILE"] = str(compose)
    env["UMRS_FRONT_CLUSTERS"] = "alpha,beta"
    result = _run_script(script, env)
    assert result.returncode == 0, result.stderr
    calls = podman_log.read_text(encoding="utf-8").splitlines()
    expected = "umrs-server-alpha umrs-server-beta"
    assert calls[0] == f"compose --project-directory {tmp_path} -f {compose} stop {expected}"
    assert calls[1].endswith(f"rm -f {expected}")


def test_stop_only_removes_tunnels_for_the_declared_roster(tmp_path: Path) -> None:
    script = _isolated_script(tmp_path, "stop.sh")
    compose = tmp_path / "compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")
    for name in ("alpha-s3", "beta-minio", "outside-s3"):
        (tmp_path / f"{name}-reverse-tunnel.pid").write_text("99999999\n", encoding="utf-8")
    env, _ = _fake_podman(tmp_path)
    env["UMRS_FRONT_COMPOSE_FILE"] = str(compose)
    env["UMRS_FRONT_CLUSTERS"] = "alpha,beta"
    result = _run_script(script, env)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "alpha-s3-reverse-tunnel.pid").exists()
    assert not (tmp_path / "beta-minio-reverse-tunnel.pid").exists()
    assert (tmp_path / "outside-s3-reverse-tunnel.pid").exists()


def test_lifecycle_scripts_have_no_embedded_inventory_fallbacks() -> None:
    text = "\n".join(
        (FRONT / name).read_text(encoding="utf-8") for name in ("setup.sh", "start.sh", "stop.sh")
    )
    for name in (
        "UMRS_FRONT_CLUSTERS",
        "UMRS_FRONT_CONFIG_ROOT",
        "UMRS_FRONT_COMPOSE_FILE",
        "UMRS_RAG_REGISTRY_VENUE",
    ):
        assert not re.search(rf"\${{{name}:-[^}}$]+}}", text)


def test_start_requires_explicit_inventory_and_site_root(tmp_path: Path) -> None:
    script = _isolated_script(tmp_path, "start.sh")
    (tmp_path / ".env").write_text(
        f"UMRS_FRONT_COMPOSE_FILE={tmp_path / 'compose.yaml'}\n", encoding="utf-8"
    )
    env, podman_log = _fake_podman(tmp_path)
    result = _run_script(script, env, "--server")
    assert result.returncode == 2
    assert "UMRS_FRONT_CLUSTERS" in result.stderr
    assert not podman_log.exists()


@pytest.mark.parametrize(
    ("updates", "expected_error"),
    [
        ({"UMRS_FRONT_CLUSTERS": "alpha,Invalid"}, "invalid cluster service label"),
        ({"UMRS_BETA_PORT": ""}, "UMRS_BETA_PORT"),
        ({"UMRS_BETA_ZMQ_PORT": "19000"}, "duplicates"),
        ({"UMRS_BETA_PORT": "018000"}, "duplicates"),
        ({"UMRS_BETA_DATA_PORT_RANGE": "19000-19003"}, "duplicates"),
        ({"ALPHA_S3_TUNNEL_ENABLED": "true"}, "ALPHA_SSH_TARGET"),
        ({"UMRS_RAG_ENABLE": "true"}, "UMRS_RAG_REGISTRY_VENUE"),
    ],
)
def test_start_refuses_invalid_or_incomplete_cluster_config(
    tmp_path: Path, updates: dict[str, str], expected_error: str
) -> None:
    script = _isolated_script(tmp_path, "start.sh")
    _write_start_env(tmp_path, updates)
    env, podman_log = _fake_podman(tmp_path)
    result = _run_script(script, env, "--server")
    assert result.returncode == 2
    assert expected_error in result.stderr
    assert not podman_log.exists()


def test_start_accepts_generic_roster_and_builds_its_first_service(tmp_path: Path) -> None:
    script = _isolated_script(tmp_path, "start.sh")
    _write_start_env(tmp_path)
    env, podman_log = _fake_podman(tmp_path)
    env["PODMAN_TEST_RUN_STATUS"] = "42"
    result = _run_script(script, env, "--server")
    assert result.returncode == 42, result.stderr
    first_call = podman_log.read_text(encoding="utf-8").splitlines()[0]
    assert first_call.endswith(" build umrs-server-alpha")


@pytest.mark.parametrize("name", ["model-mcp-test.py", "model-mcp-test2.py", "mcp-time-test.py"])
def test_model_mcp_scripts_require_an_explicit_endpoint(tmp_path: Path, name: str) -> None:
    stub = tmp_path / "openai.py"
    stub.write_text("class OpenAI:\n    pass\n", encoding="utf-8")
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(tmp_path),
    }
    result = subprocess.run(
        [sys.executable, str(MODEL_TESTS / name)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=10,
    )
    assert result.returncode == 2
    assert "UMRS_TEST_LLM_ENDPOINT" in result.stderr


def test_integration_runner_uses_a_generic_profile_by_default(tmp_path: Path) -> None:
    test_dir = tmp_path / "tests"
    demo_dir = tmp_path / "demos" / "01_health_check"
    bindir = tmp_path / "bin"
    test_dir.mkdir()
    demo_dir.mkdir(parents=True)
    bindir.mkdir()
    script = test_dir / "run_integration_tests.sh"
    shutil.copyfile(ROOT / "tests" / script.name, script)
    (demo_dir / "README.md").write_text("# Example\n", encoding="utf-8")
    client_log = tmp_path / "client.log"
    client = bindir / "umrs"
    client.write_text('#!/bin/bash\nprintf \'%s\n\' "$*" >> "$CLIENT_TEST_LOG"\n', encoding="utf-8")
    client.chmod(0o755)
    env = {
        "CLIENT_TEST_LOG": str(client_log),
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "UMRS_CLIENT": str(client),
    }
    result = _run_script(script, env, "01_health_check")
    assert result.returncode == 0, result.stderr
    assert client_log.read_text(encoding="utf-8").strip() == "--profile default --help"
