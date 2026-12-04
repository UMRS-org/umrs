"""ADR-107 O-2: ops wrappers can execute code from a pinned UMRS checkout."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from umrs.jobs import cluster_venue
from umrs.jobs.models import Job, JobAttempt, JobType
from umrs.orchestrator import site_config as sc
from umrs.orchestrator.base import OrchestratorConfig
from umrs.orchestrator.remote_slurm_backend import RemoteSlurmBackend
from umrs.orchestrator.site_config import SchedulerConfig, SiteConfig
from umrs.orchestrator.slurm_podman_backend import SlurmPodmanBackend

UMRS = Path(__file__).resolve().parents[1]
OPS_WRAPPER = "/shared/r4-ops/sites/test/serve-model.slurm"
JOB_INFO_DIR = "/shared/r4-state/test/jobs"
CODE_REPO = "/pinned/umrs"
RIVAULT_DIR = f"{CODE_REPO}/src/umrs/mini-rivault-llm"
UMRS_SRC_DIR = f"{CODE_REPO}/src/umrs"


@pytest.fixture(scope="module")
def rl():
    """Import the launcher without optional model-runtime dependencies."""
    loading = ModuleType("umrs.inference.loading")
    loading.EmbeddingModel = object
    loading.load_model = lambda *_args: None
    with patch.dict(sys.modules, {"umrs.inference.loading": loading}):
        from umrs.server import rivault_launcher

        yield rivault_launcher


def _export_env(args: list[str]) -> dict[str, str]:
    export = next(arg for arg in args if arg.startswith("--export="))
    env: dict[str, str] = {}
    for item in export.removeprefix("--export=").split(","):
        if item == "ALL":
            continue
        key, value = item.split("=", 1)
        if key.endswith("_HEX"):
            key, value = key[:-4], bytes.fromhex(value).decode()
        env[key] = value
    return env


def _launcher_site(
    wrapper: str = OPS_WRAPPER, code_repo_dir: str = f"{CODE_REPO}///"
) -> SimpleNamespace:
    return SimpleNamespace(
        scheduler=SchedulerConfig(
            partition="",
            time_limit="",
            gpus=0,
            cpus=0,
            memory="",
        ),
        extra={
            "code_repo_dir": code_repo_dir,
            "slurm_wrapper_script": wrapper,
            "slurm_job_info_dir": JOB_INFO_DIR,
        },
    )


def _write_remote_site(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    wrapper: str = OPS_WRAPPER,
    code_repo_dir: str = f"{CODE_REPO}///",
) -> None:
    path = tmp_path / "site.yaml"
    path.write_text(
        "name: test\n"
        "extra:\n"
        "  ssh_target: unused\n"
        f"  code_repo_dir: {code_repo_dir}\n"
        f"  slurm_wrapper_script: {wrapper}\n"
        f"  slurm_job_info_dir: {JOB_INFO_DIR}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(path))


def _remote_backend_exports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested_env: dict[str, str],
    *,
    wrapper: str = OPS_WRAPPER,
) -> dict[str, str]:
    _write_remote_site(tmp_path, monkeypatch, wrapper=wrapper)
    backend = RemoteSlurmBackend(OrchestratorConfig())
    args = backend._build_wrapper_job_exports(
        model_path="/models/test",
        wrapper_script=wrapper,
        output_dir=JOB_INFO_DIR,
        requesting_user=None,
        project_id=None,
        requested_env=requested_env,
    )
    return _export_env(args)


def _podman_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SlurmPodmanBackend:
    wrapper = tmp_path / "ops" / "serve-model.slurm"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text("#!/bin/bash\n", encoding="utf-8")
    monkeypatch.setenv("RIVAULT_OUTPUT_DIR", str(tmp_path / "logs"))
    site = SiteConfig(
        name="test",
        scheduler=SchedulerConfig(partition="gpu"),
        extra={"code_repo_dir": f"{CODE_REPO}///"},
    )
    return SlurmPodmanBackend(site=site, slurm_script=str(wrapper))


@pytest.mark.parametrize("wrapper", ["serve-model.slurm", "serve-vision.slurm", "loop-job.slurm"])
def test_code_source_defaults_cover_supported_wrappers(wrapper):
    defaults = sc.wrapper_code_source_defaults(
        {"code_repo_dir": f"{CODE_REPO}///"}, f"/ops/site/{wrapper}"
    )
    assert defaults == {"RIVAULT_DIR": RIVAULT_DIR, "UMRS_SRC_DIR": UMRS_SRC_DIR}


@pytest.mark.parametrize("wrapper", ["serve.slurm", "serve-pd.slurm", "other.slurm"])
def test_code_source_defaults_exclude_ai4s_and_unknown_wrappers(wrapper):
    assert (
        sc.wrapper_code_source_defaults({"code_repo_dir": CODE_REPO}, f"/ops/site/{wrapper}") == {}
    )


def test_code_source_defaults_preserve_legacy_empty_declaration():
    assert sc.wrapper_code_source_defaults({}, OPS_WRAPPER) == {}
    assert sc.wrapper_code_source_defaults({"code_repo_dir": "  "}, OPS_WRAPPER) == {}


def test_remote_sbatch_env_uses_pinned_code_and_caller_precedence(rl):
    env = rl._remote_sbatch_env(_launcher_site(), {})
    assert env["RIVAULT_DIR"] == RIVAULT_DIR
    assert env["UMRS_SRC_DIR"] == UMRS_SRC_DIR

    overridden = rl._remote_sbatch_env(
        _launcher_site(),
        {"RIVAULT_DIR": "/caller/rivault", "UMRS_SRC_DIR": "/caller/src"},
    )
    assert overridden["RIVAULT_DIR"] == "/caller/rivault"
    assert overridden["UMRS_SRC_DIR"] == "/caller/src"


def test_remote_sbatch_args_preserves_direct_legacy_behavior(rl):
    env = _export_env(rl._remote_sbatch_args(_launcher_site(), {}))
    assert "RIVAULT_DIR" not in env
    assert "UMRS_SRC_DIR" not in env


def test_get_remote_slurm_node_applies_code_source_defaults(rl, monkeypatch, caplog):
    command = ""

    def fake_run(_site, submitted, timeout=60):
        nonlocal command
        command = submitted
        return SimpleNamespace(returncode=0, stdout="Submitted batch job 4242\n", stderr="")

    monkeypatch.setattr(rl, "_run_remote_slurm_command", fake_run)
    monkeypatch.setattr(rl, "_cache_job", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(rl, "wait_for_running", lambda *_args, **_kwargs: True)
    caplog.set_level(logging.INFO, logger="umrs.server.rivault_launcher")
    rl.get_remote_slurm_node(_launcher_site(), "model", sbatch_env={})
    assert f"RIVAULT_DIR={RIVAULT_DIR}" in command
    assert f"UMRS_SRC_DIR={UMRS_SRC_DIR}" in command
    assert "Remote job submitted with ID: 4242" in caplog.text
    assert "TypeError" not in caplog.text


def test_remote_sbatch_env_never_reinterprets_ai4s_sif(rl):
    site = _launcher_site("/shared/r4-ops/sites/ai4s/serve-pd.slurm")
    env = rl._remote_sbatch_env(site, {"RIVAULT_DIR": "/images/rivault.sif"})
    assert env["RIVAULT_DIR"] == "/images/rivault.sif"
    assert "UMRS_SRC_DIR" not in env


def test_remote_backend_uses_pinned_code_and_caller_precedence(tmp_path, monkeypatch):
    env = _remote_backend_exports(tmp_path, monkeypatch, {})
    assert env["RIVAULT_DIR"] == RIVAULT_DIR
    assert env["UMRS_SRC_DIR"] == UMRS_SRC_DIR

    overridden = _remote_backend_exports(
        tmp_path,
        monkeypatch,
        {"RIVAULT_DIR": "/caller/rivault", "UMRS_SRC_DIR": "/caller/src"},
    )
    assert overridden["RIVAULT_DIR"] == "/caller/rivault"
    assert overridden["UMRS_SRC_DIR"] == "/caller/src"


def test_podman_submission_env_uses_pinned_code_and_caller_precedence(tmp_path, monkeypatch):
    backend = _podman_backend(tmp_path, monkeypatch)
    with patch.dict(os.environ, {}, clear=True):
        env = backend._sbatch_env()
    assert env["RIVAULT_DIR"] == RIVAULT_DIR
    assert env["UMRS_SRC_DIR"] == UMRS_SRC_DIR

    with patch.dict(os.environ, {}, clear=True):
        overridden = backend._sbatch_env(RIVAULT_DIR="/caller/rivault", UMRS_SRC_DIR="/caller/src")
    assert overridden["RIVAULT_DIR"] == "/caller/rivault"
    assert overridden["UMRS_SRC_DIR"] == "/caller/src"


def test_podman_submission_env_without_code_repo_is_unchanged(tmp_path, monkeypatch):
    backend = _podman_backend(tmp_path, monkeypatch)
    backend.site.extra["code_repo_dir"] = ""
    with patch.dict(os.environ, {}, clear=True):
        env = backend._sbatch_env()
    assert "RIVAULT_DIR" not in env
    assert "UMRS_SRC_DIR" not in env


def _submit_cluster_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    (tmp_path / "site.yaml").write_text(
        "name: test\n"
        "network:\n"
        "  gateway_base: https://gw.example.test/base\n"
        "runtime:\n"
        "  loop_job_image: registry.example.test/loop:1\n"
        "extra:\n"
        f"  code_repo_dir: {CODE_REPO}///\n"
        "  slurm_wrapper_script: /shared/r4-ops/sites/test/loop-job.slurm\n"
        f"  slurm_job_info_dir: {JOB_INFO_DIR}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(tmp_path / "site.yaml"))
    monkeypatch.delenv("UMRS_GATEWAY_BASE", raising=False)
    monkeypatch.delenv("R4_GATEWAY_BASE", raising=False)
    monkeypatch.delenv("LOOP_JOB_IMAGE", raising=False)
    monkeypatch.setattr(cluster_venue, "_gateway_hmac_secret", lambda: "s")
    monkeypatch.setattr(cluster_venue, "_ledger_pending", lambda *_args: SimpleNamespace(tag="t"))
    monkeypatch.setattr(cluster_venue, "_ledger_submitted", lambda *_args: None)
    seen: dict = {}

    async def submit_wrapped(wrapper: str, env: dict) -> SimpleNamespace:
        seen.update(wrapper=wrapper, env=env)
        return SimpleNamespace(job_id="9")

    identity = SimpleNamespace(mode="service_account", to_metrics=lambda: {})
    submitter = cluster_venue.ClusterSlurmSubmitter(submit_wrapped, identity=lambda _job: identity)
    job = Job(
        job_id="job-1",
        project_id="p",
        user_id="alice",
        job_type=JobType.RESEARCH_LOOP,
        spec={},
        idempotency_key="k",
    )
    attempt = JobAttempt(attempt_id="att-1", job_id="job-1", attempt_no=1, backend="slurm")
    asyncio.run(submitter.submit(job=job, attempt=attempt, spec={"loop_id": "loop-1"}))
    return seen


def test_cluster_loop_resolves_from_ops_and_uses_pinned_code(tmp_path, monkeypatch):
    seen = _submit_cluster_loop(tmp_path, monkeypatch)
    assert seen["wrapper"] == "/shared/r4-ops/sites/test/loop-job.slurm"
    assert seen["env"]["RIVAULT_WRAPPER_DIR"] == "/shared/r4-ops/sites/test"
    assert seen["env"]["RIVAULT_DIR"] == RIVAULT_DIR
    assert seen["env"]["UMRS_SRC_DIR"] == UMRS_SRC_DIR


def test_cluster_deploy_dir_keeps_job_info_parent_fallback(tmp_path, monkeypatch):
    path = tmp_path / "site.yaml"
    path.write_text(
        "name: legacy\nextra:\n  slurm_job_info_dir: /legacy/deploy/site/jobs\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(path))
    assert cluster_venue._cluster_deploy_dir() == "/legacy/deploy/site"


@pytest.mark.parametrize("wrapper_name", ["serve-model.slurm", "loop-job.slurm"])
def test_shell_shim_runs_from_ops_with_pinned_code(tmp_path, wrapper_name):
    ops = tmp_path / "r4-ops" / "sites" / "test"
    code = tmp_path / "pinned" / "umrs"
    ops.mkdir(parents=True)
    (ops / "site.yaml").write_text("name: test\n", encoding="utf-8")
    shutil.copyfile(UMRS / "deploy" / "templates" / wrapper_name, ops / wrapper_name)
    if wrapper_name == "serve-model.slurm":
        canonical = code / "src" / "umrs" / "mini-rivault-llm" / "serve-model.slurm"
    else:
        canonical = code / "src" / "umrs" / "knowledge" / "_cluster_loop_job.sh"
    canonical.parent.mkdir(parents=True)
    canonical.write_text(
        "#!/bin/bash\n"
        'printf \'canonical=%s\\n\' "$(readlink -f "$0")"\n'
        "printf 'site=%s\\n' \"${UMRS_SITE_CONFIG}\"\n",
        encoding="utf-8",
    )
    defaults = sc.wrapper_code_source_defaults(
        {"code_repo_dir": f"{code}///"}, str(ops / wrapper_name)
    )
    done = subprocess.run(
        ["bash", str(ops / wrapper_name)],
        env={"PATH": os.environ["PATH"], "RIVAULT_WRAPPER_DIR": str(ops), **defaults},
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"canonical={canonical}" in done.stdout
    assert f"site={ops / 'site.yaml'}" in done.stdout


def _podman_trap(tmp_path: Path) -> tuple[str, Path]:
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    marker = tmp_path / "podman-called"
    podman = fake_bin / "podman"
    podman.write_text(f"#!/bin/sh\nprintf called > '{marker}'\n", encoding="utf-8")
    podman.chmod(0o755)
    return f"{fake_bin}:{os.environ['PATH']}", marker


def test_real_cluster_loop_seeks_venue_under_pinned_source(tmp_path):
    wrapper_dir = tmp_path / "ops" / "sites" / "test"
    wrapper_dir.mkdir(parents=True)
    source_dir = tmp_path / "pinned" / "umrs" / "src" / "umrs"
    path, podman_marker = _podman_trap(tmp_path)
    done = subprocess.run(
        ["bash", str(UMRS / "src" / "umrs" / "knowledge" / "_cluster_loop_job.sh")],
        env={
            "PATH": path,
            "LOOP_ID": "loop-1",
            "R4_DIR": str(source_dir),
            "RIVAULT_WRAPPER_DIR": str(wrapper_dir),
            "UMRS_GATEWAY_BASE": "https://gw.example.test/base",
            "LOOP_JOB_IMAGE": "registry.example.test/loop:1",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    expected = source_dir / "mini-rivault-llm" / "venue.sh"
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"venue.sh not found at {expected}" in done.stdout + done.stderr
    assert not podman_marker.exists(), "podman ran before the venue lookup"


def test_real_cluster_loop_keeps_legacy_venue_fallback(tmp_path):
    wrapper_dir = tmp_path / "ops" / "sites" / "test"
    wrapper_dir.mkdir(parents=True)
    legacy_venue = tmp_path / "ops" / "src" / "umrs" / "mini-rivault-llm" / "venue.sh"
    legacy_venue.parent.mkdir(parents=True)
    legacy_venue.write_text(
        f"printf 'legacy-venue=%s\\n' '{legacy_venue}'\n"
        "rivault_venue_prepare() { :; }\n"
        "rivault_net_create() { return 1; }\n",
        encoding="utf-8",
    )
    path, podman_marker = _podman_trap(tmp_path)
    done = subprocess.run(
        ["bash", str(UMRS / "src" / "umrs" / "knowledge" / "_cluster_loop_job.sh")],
        env={
            "PATH": path,
            "LOOP_ID": "loop-1",
            "RIVAULT_WRAPPER_DIR": str(wrapper_dir),
            "UMRS_GATEWAY_BASE": "https://gw.example.test/base",
            "LOOP_JOB_IMAGE": "registry.example.test/loop:1",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"legacy-venue={legacy_venue}" in done.stdout
    assert not podman_marker.exists(), "podman ran before the venue fallback stopped"


def test_schema_describes_the_separated_wrapper_code_declaration():
    schema = json.loads(
        (UMRS / "src" / "umrs" / "orchestrator" / "site-config.schema.json").read_text()
    )
    description = schema["properties"]["extra"]["description"]
    assert "code_repo_dir" in description
    assert "serve-model.slurm" in description
    assert "loop-job.slurm" in description
    assert "serve-vision.slurm" in description
    assert "serve.slurm" in description
    assert "serve-pd.slurm" in description
