"""The stand-alone compose stack is wired to the services it actually starts.

After the ``umrs_protocol`` import was fixed (issue #219) the stack still did
not boot, for reasons that had each drifted on their own until 2026-12-14:

- ``docker/s3cfg*`` named the host ``minio:9000``; the service has been
  ``seaweedfs`` since the MinIO retirement (ADR-055);
- the admin keys in ``docker/s3cfg`` were not the keys ``seaweedfs`` starts
  with, so the server's first S3 call was refused;
- ``S3_BACKEND`` was unset, which selects the MinIO adapter and its ``mc``
  client, and ``seaweedfs`` ran without its IAM service, which the SeaweedFS
  adapter provisions users through;
- the bundled user files configure a Resnet-50 modality whose checkpoint is
  not in the repository, fatal since modality errors stop startup;
- backend auto-detection answered ``unknown`` and the janitor failed every
  cycle;
- the HTTP API bound ``127.0.0.1:8082`` while compose published container
  port 8000, so the README's ``curl http://localhost:8001/docs`` got nothing;
- ``src/requirements.txt`` lacked ``asyncpg``, a server-core dependency.
"""

from __future__ import annotations

import configparser
from pathlib import Path

import pytest
import yaml

UMRS_ROOT = Path(__file__).resolve().parents[1]
DOCKER = UMRS_ROOT / "docker"
S3CFGS = ("s3cfg", "s3cfg_user1", "s3cfg_user2")


@pytest.fixture(scope="module")
def services() -> dict:
    return yaml.safe_load((DOCKER / "docker-compose.yml").read_text(encoding="utf-8"))["services"]


def _env(service: dict) -> dict[str, str]:
    return dict(item.split("=", 1) for item in service["environment"])


def _s3cfg(name: str) -> configparser.SectionProxy:
    parser = configparser.ConfigParser()
    parser.read_string((DOCKER / name).read_text(encoding="utf-8"))
    return parser["default"]


def _weed_flag(services: dict, flag: str) -> str | None:
    """The value of ``-flag=value`` in the seaweedfs command, "" for a bare flag."""
    for word in services["seaweedfs"]["command"].split():
        name, _, value = word.partition("=")
        if name == f"-{flag}":
            return value
    return None


@pytest.mark.parametrize("name", S3CFGS)
def test_every_s3cfg_names_the_seaweedfs_service_and_its_s3_port(services, name):
    endpoint = f"seaweedfs:{_weed_flag(services, 's3.port')}"
    assert "seaweedfs" in services
    assert _s3cfg(name)["host_base"] == endpoint
    assert _s3cfg(name)["host_bucket"] == endpoint


def test_the_admin_s3cfg_carries_the_keys_seaweedfs_starts_with(services):
    admin, weed = _s3cfg("s3cfg"), _env(services["seaweedfs"])
    assert admin["access_key"] == weed["AWS_ACCESS_KEY_ID"]
    assert admin["secret_key"] == weed["AWS_SECRET_ACCESS_KEY"]
    assert "./s3cfg:/root/.s3cfg:ro" in services["umrs-server"]["volumes"]


def test_the_server_selects_the_seaweedfs_backend_and_its_iam_service(services):
    env = _env(services["umrs-server"])
    assert env["S3_BACKEND"] == "seaweedfs"
    assert _weed_flag(services, "iam") == ""
    assert env["S3_IAM_ENDPOINT_URL"] == f"http://seaweedfs:{_weed_flag(services, 'iam.port')}"


def test_the_iam_api_is_published_on_loopback_only(services):
    port = _weed_flag(services, "iam.port")
    assert f"127.0.0.1:{port}:{port}" in services["seaweedfs"]["ports"]
    assert f"{port}:{port}" not in services["seaweedfs"]["ports"]


def test_the_configured_orchestrator_backend_is_one_the_factory_knows(services):
    backend = _env(services["umrs-server"])["RIVAULT_ORCHESTRATOR"]
    factory = (UMRS_ROOT / "src" / "umrs" / "orchestrator" / "factory.py").read_text(
        encoding="utf-8"
    )
    assert backend == "compose"
    assert f'register_backend("{backend}", DockerComposeBackend)' in factory


def test_the_janitor_skips_the_orphan_sweep_it_cannot_run_here(services):
    assert _env(services["umrs-server"])["JANITOR_ENABLE_ORPHAN"] == "false"


def test_the_http_api_binds_the_container_port_compose_publishes(services):
    server = services["umrs-server"]
    env = _env(server)
    assert env["UMRS_HTTP_HOST"] == "0.0.0.0"
    assert f"127.0.0.1:8001:{env['UMRS_HTTP_PORT']}" in server["ports"]
    readme = (DOCKER / "README.md").read_text(encoding="utf-8")
    assert "curl http://localhost:8001/docs" in readme


def test_requirements_txt_carries_the_asyncpg_the_server_core_declares():
    src = UMRS_ROOT / "src"
    assert '    "asyncpg",\n' in (src / "pyproject.toml").read_text(encoding="utf-8")
    assert "asyncpg" in (src / "requirements.txt").read_text(encoding="utf-8").splitlines()


def test_the_server_starts_without_the_modality_whose_checkpoint_is_not_bundled(services):
    command = services["umrs-server"]["command"]
    assert command[:4] == ["python", "src/server_umrs.py", "-c", "/root/conf_umrs.json"]
    assert "--allow-modality-errors" in command
    server = (UMRS_ROOT / "src" / "server_umrs.py").read_text(encoding="utf-8")
    assert '"--allow-modality-errors"' in server


def test_the_readme_smoke_check_uses_a_client_action_that_exists():
    readme = (DOCKER / "README.md").read_text(encoding="utf-8")
    assert "list_buckets" not in readme
    assert "client_umrs.py --conf /root/user_files/user1.json bucket list user1" in readme
