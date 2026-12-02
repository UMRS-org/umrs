"""The reviewed site profile carries configless Slurm's conf-server setting."""

from __future__ import annotations

import hashlib
import io
import subprocess
from pathlib import Path

import pytest
from umrs.hpc_accounts.site_profile import build_site_profile, profile_bytes
from umrs.orchestrator.site_config import (
    HpcAccessConfig,
    SiteConfig,
    UserAccountAccess,
    load_site_config,
)

from umrs_protocol import hpc_gate

CONF_SERVER = "sctl1:6817,sctl2:6817"
LEGACY_PROFILE_SHA256 = "1318f973f54572e97eb39cfb86886814adcac40d8fc7af0463320a9e0cd6d1d2"
SITE_ROOT = Path(__file__).resolve().parents[1]


def _site(remote_env: dict | None = None, slurm_override: dict | None = None) -> SiteConfig:
    site = SiteConfig(name="test-site")
    if remote_env is not None:
        site.extra["ssh_remote_env"] = remote_env
    slurm = dict(slurm_override or {})
    profile = {"image_archive_dir": "/shared/archives"}
    if slurm:
        profile["slurm"] = slurm
    site.scheduler.hpc_access = HpcAccessConfig(
        operator="Centre X",
        modes_allowed=["user_account"],
        default_mode="user_account",
        user_account=UserAccountAccess(
            methods=["gated_key"],
            signing_domain="platform.example.org",
            profile=profile,
        ),
    )
    site.step_executor.partition = "gpu"
    return site


def _gate_config() -> hpc_gate.GateConfig:
    return hpc_gate.GateConfig(
        site="test-site",
        domain="platform.example.org",
        principal="alice",
        uv_required=False,
        allow_non_sk=True,
        gate_version=hpc_gate.GATE_VERSION,
    )


def _session(profile: dict, root: str = "/ignored") -> hpc_gate._Session:
    return hpc_gate._Session(
        cfg=_gate_config(),
        home="/home/alice",
        root=root,
        stdin=io.BytesIO(),
        stdout=io.BytesIO(),
        end=0.0,
        login="alice",
        profile=profile,
    )


@pytest.mark.parametrize(
    "remote_env",
    [None, {}, {"PATH": "/not/published", "SLURM_CONF": "also-not-published"}],
    ids=["no-remote-env", "empty-remote-env", "other-remote-env-only"],
)
def test_absent_conf_server_preserves_legacy_profile_bytes_and_hash(remote_env):
    profile = build_site_profile(_site(remote_env))

    assert profile["slurm"] == {
        "path": "/usr/bin",
        "owner_uids": [],
        "queue_seconds": 21600,
        "grace_seconds": 300,
    }
    assert hashlib.sha256(profile_bytes(profile)).hexdigest() == LEGACY_PROFILE_SHA256


def test_only_allowlisted_remote_env_enters_the_profile():
    site = _site(
        {
            "SLURM_CONF_SERVER": CONF_SERVER,
            "PATH": "/not/published",
            "RIVAULT_VENUE_ROOT": "do-not-publish-this-value",
        }
    )

    profile = build_site_profile(site)

    assert profile["slurm"]["conf_server"] == CONF_SERVER
    rendered = profile_bytes(profile)
    assert b"/not/published" not in rendered
    assert b"do-not-publish-this-value" not in rendered
    assert set(profile["slurm"]) == {
        "path",
        "owner_uids",
        "queue_seconds",
        "grace_seconds",
        "conf_server",
    }


def test_operator_slurm_override_can_still_supply_conf_server():
    profile = build_site_profile(_site(slurm_override={"conf_server": CONF_SERVER}))
    assert profile["slurm"]["conf_server"] == CONF_SERVER


def test_real_ai4s_site_loads_and_publishes_its_reviewed_conf_server():
    path = SITE_ROOT / "deploy" / "ai4s-front" / "site.yaml"
    site = load_site_config(str(path))
    site.scheduler.hpc_access.user_account = UserAccountAccess(
        methods=["gated_key"],
        signing_domain="platform.example.org",
        profile={"image_archive_dir": site.step_executor.image_archive_dir},
    )

    profile = build_site_profile(site)

    assert site.extra["ssh_remote_env"]["PATH"]
    assert profile["slurm"]["conf_server"] == CONF_SERVER
    assert b"/shared/software/apptainer" not in profile_bytes(profile)


@pytest.mark.parametrize(
    "value",
    [CONF_SERVER, "controller.example.org:1", "127.0.0.1:65535", "sctl-1:6817"],
    ids=["failover-list", "dns-and-min-port", "ipv4-and-max-port", "hyphenated-host"],
)
def test_profile_schema_accepts_conservative_conf_server_values(value):
    profile = build_site_profile(_site())
    profile["slurm"]["conf_server"] = value
    assert hpc_gate.validate_site_profile(profile) is profile


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "sctl1",
        "sctl1:",
        ":6817",
        "sctl1:0",
        "sctl1:65536",
        "sctl1:abc",
        "sctl1:-1",
        "sctl1:6817,",
        ",sctl1:6817",
        "sctl1:6817,,sctl2:6817",
        "sctl1:6817 sctl2:6817",
        "sctl1:6817;touch /tmp/pwned",
        "$(id):6817",
        "sctl1:6817\nsctl2:6817",
        "sctl1/:6817",
        "[::1]:6817",
    ],
    ids=[
        "empty",
        "blank",
        "missing-port",
        "empty-port",
        "empty-host",
        "zero-port",
        "port-too-large",
        "nonnumeric-port",
        "negative-port",
        "trailing-comma",
        "leading-comma",
        "empty-list-item",
        "space-separated-list",
        "shell-command-separator",
        "shell-substitution",
        "newline",
        "host-with-slash",
        "ipv6-not-supported",
    ],
)
def test_profile_schema_rejects_malformed_or_shell_like_conf_server_values(value):
    profile = build_site_profile(_site())
    profile["slurm"]["conf_server"] = value
    with pytest.raises(hpc_gate.ContractError):
        hpc_gate.validate_site_profile(profile)


def test_hello_loads_installed_profile_and_passes_conf_server_to_assocs(tmp_path, monkeypatch):
    profile = build_site_profile(_site())
    profile["slurm"]["conf_server"] = CONF_SERVER
    installed = hpc_gate.canonical_bytes(profile)
    (tmp_path / "site.json").write_bytes(installed)
    seen = []
    monkeypatch.setattr(hpc_gate, "_whoami", lambda: ("alice", 1234))
    monkeypatch.setattr(hpc_gate, "_openssh_version", lambda: "")
    monkeypatch.setattr(hpc_gate, "read_signers", lambda _path: [])
    monkeypatch.setattr(hpc_gate, "read_log_head", lambda _path: {"n": 0, "h": hpc_gate.GENESIS})
    monkeypatch.setattr(hpc_gate, "gate_sha256", lambda: "ab" * 32)

    def assocs(login, conf_server=""):
        seen.append((login, conf_server))
        return [{"cluster": "c", "account": "grp-a", "partition": "", "qos": ""}]

    monkeypatch.setattr(hpc_gate, "_assocs", assocs)

    hello = hpc_gate.cmd_hello(_gate_config(), str(tmp_path))

    assert seen == [("alice", CONF_SERVER)]
    assert hello["assocs"][0]["account"] == "grp-a"
    assert hello["site_profile_sha256"] == hashlib.sha256(installed).hexdigest()


def test_scheduler_env_is_sanitized_and_adds_only_explicit_conf_server(monkeypatch):
    monkeypatch.setenv("PATH", "/session/bin")
    monkeypatch.setenv("HOME", "/session/home")
    monkeypatch.setenv("SLURM_CONF_SERVER", "ambient.invalid:6817")
    baseline = {"PATH": "/session/bin", "LC_ALL": "C", "HOME": "/session/home"}

    assert hpc_gate._scheduler_env() == baseline
    assert hpc_gate._scheduler_env(conf_server=CONF_SERVER) == {
        **baseline,
        "SLURM_CONF_SERVER": CONF_SERVER,
    }


def test_slurm_env_is_sanitized_and_uses_only_profile_conf_server(monkeypatch):
    monkeypatch.setenv("SLURM_CONF_SERVER", "ambient.invalid:6817")
    session = _session({"slurm": {"path": "/usr/bin"}})
    baseline = {
        "PATH": "/usr/bin",
        "HOME": "/home/alice",
        "USER": "alice",
        "LOGNAME": "alice",
        "LC_ALL": "C",
    }

    assert hpc_gate._slurm_env(session) == baseline
    session.profile["slurm"]["conf_server"] = CONF_SERVER
    assert hpc_gate._slurm_env(session) == {
        **baseline,
        "SLURM_CONF_SERVER": CONF_SERVER,
    }


def test_missing_sacctmgr_is_a_scheduler_error_not_empty_assocs(monkeypatch):
    monkeypatch.setattr(hpc_gate.shutil, "which", lambda _tool: "")
    with pytest.raises(hpc_gate.GateError) as raised:
        hpc_gate._assocs("alice")
    assert (raised.value.error, raised.value.code) == (
        "scheduler",
        hpc_gate.EXIT_SCHEDULER,
    )


@pytest.mark.parametrize(
    "proc",
    [
        None,
        subprocess.CompletedProcess(["sacctmgr"], 1, stdout=b"", stderr=b"query failed"),
    ],
    ids=["did-not-finish", "nonzero-exit"],
)
def test_assocs_process_failures_remain_scheduler_errors(proc, monkeypatch):
    monkeypatch.setattr(hpc_gate.shutil, "which", lambda _tool: "/usr/bin/sacctmgr")
    monkeypatch.setattr(hpc_gate, "_run", lambda *_args: proc)
    with pytest.raises(hpc_gate.GateError) as raised:
        hpc_gate._assocs("alice", CONF_SERVER)
    assert (raised.value.error, raised.value.code) == (
        "scheduler",
        hpc_gate.EXIT_SCHEDULER,
    )
