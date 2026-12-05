"""R1-3: provisioner state machine + templates + hardening profile.

Fake podman runner drives every step ordering/failure path; templates are
asserted for no-token logging, deny ACLs, CPU-only worker (Amendment 1).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from umrs.jobs.secret_broker import SecretBroker

from umrs_r4.venues.frontend_podman import (
    SELFTEST_SCRIPT,
    FrontendPodmanProvisioner,
    ProvisionConfig,
    TeardownError,
    render_allowlist_file,
    render_nginx_conf,
    render_squid_conf,
    worker_run_args,
)


def _cfg(**over) -> ProvisionConfig:
    base = {
        "session_id": "sess-t1",
        "owner": "alice",
        "source_ids": ("11111111-1111-4111-8111-111111111111",),
        "default_source_id": "11111111-1111-4111-8111-111111111111",
        "subnet": "172.18.52.0/24",
        "infer_host": "umrs-infer",
        "worker_image": "r4-companion@sha256:abc",
        "nginx_image": "docker.io/nginx@sha256:def",
        "squid_image": "docker.io/squid@sha256:123",
        "gateway_host": "gw.example.org",
        "umrs_host": "umrs.example.org",
    }
    base.update(over)
    return ProvisionConfig(**base)


class FakePodman:
    """Records argv sequences; fails on demand per named step."""

    def __init__(self, fail_at: str | None = None):
        self.calls: list[tuple[str, ...]] = []
        self.controllers = "[cpu io memory pids]"
        self.fail_at = fail_at
        self.raise_on: str | None = None
        self.secret_stdin: str | None = None
        self.failure_stderr = "boom"

    def __call__(self, *args, input_text: str | None = None, **_kw) -> subprocess.CompletedProcess:
        self.calls.append(tuple(args))
        if args[:2] == ("secret", "create"):
            self.secret_stdin = input_text
        failed = self._failure_result(args)
        if failed is not None:
            return failed
        if args[0] == "info":
            return subprocess.CompletedProcess(args, 0, self.controllers + "\n", "")
        if args[:2] == ("pod", "inspect"):
            return subprocess.CompletedProcess(args, 0, "infra-abc123\n", "")
        if args[0] == "inspect":
            payload = [
                {"NetworkSettings": {"Networks": {"egress-net": {"IPAddress": "172.18.52.9"}}}}
            ]
            return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")
        return subprocess.CompletedProcess(args, 0, "", "")

    def _failure_result(self, args) -> subprocess.CompletedProcess | None:
        if self.raise_on and any(self.raise_on in a for a in args):
            raise OSError(self.failure_stderr)
        if self.fail_at and any(self.fail_at in a for a in args):
            return subprocess.CompletedProcess(args, 1, "", self.failure_stderr)
        return None


def _provision(tmp_path: Path, fail_at: str | None = None, **cfg_over):
    broker = SecretBroker()
    podman = FakePodman(fail_at)
    provisioner = FrontendPodmanProvisioner(
        broker, podman=podman, session_root=tmp_path / "sessions"
    )
    result = provisioner.provision(_cfg(**cfg_over))
    return provisioner, broker, podman, result


def _env_values(argv: tuple[str, ...]) -> list[str]:
    """Values following each ``--env`` flag."""
    return [argv[i + 1] for i, flag in enumerate(argv) if flag == "--env"]


class TestHappyPath:
    def test_ordered_steps(self, tmp_path):
        _, _, _, result = _provision(tmp_path)
        assert result.state == "running"
        assert result.steps == [
            "network",
            "lease",
            "secret",
            "configs",
            "egress-pod",
            "bind-egressip",
            "worker",
        ][:5] + ["bind-egress-ip", "worker"] or result.steps == [
            "network",
            "lease",
            "secret",
            "configs",
            "egress-pod",
            "bind-egress-ip",
            "worker",
        ]

    def test_lease_issued_and_ip_bound(self, tmp_path):
        _, broker, _, result = _provision(tmp_path)
        assert result.lease_id
        assert result.egress_ip == "172.18.52.9"
        lease = broker.get_lease(result.lease_id)
        assert lease.session_id == "sess-t1"
        assert lease.egress_ip == "172.18.52.9"

    def test_plaintext_token_only_in_podman_secret(self, tmp_path):
        _, _broker, podman, _result = _provision(tmp_path)
        assert podman.secret_stdin is not None
        # Token goes via stdin to the secret driver — never into worker env.
        worker_run = next(c for c in podman.calls if c[0] == "run" and "worker-sess-t1" in c)
        env_pairs = [worker_run[i + 1] for i, v in enumerate(worker_run) if v == "--env"]
        assert podman.secret_stdin not in env_pairs
        assert any("R4_VENUE_SESSION_TOKEN_FILE=/run/secrets/session_token" in e for e in env_pairs)

    def test_token_secret_is_owned_by_the_worker_user(self, tmp_path):
        """Live 2026-09-25: a type=mount secret without uid/gid is root-owned;
        at mode 0400 the worker (image USER r4user, uid 1000) could not read
        it and every venue worker exited 4 before consuming its queue."""
        _, _, podman, _ = _provision(tmp_path)
        worker_run = next(c for c in podman.calls if "worker-sess-t1" in c)
        secret = worker_run[list(worker_run).index("--secret") + 1]
        for part in ("target=/run/secrets/session_token", "uid=1000", "gid=1000", "mode=0400"):
            assert part in secret


class TestFailurePaths:
    @pytest.mark.parametrize("fail_at", ["--internal", "--name", "squid"])
    def test_steps_fail_compensating_teardown(self, fail_at, tmp_path):
        _, _broker, podman, result = _provision(tmp_path, fail_at=fail_at)
        assert result.state == "failed"
        assert result.reason
        # Teardown ran: network rm + secret rm + pod rm attempted.
        flattened = [" ".join(c) for c in podman.calls]
        assert any("rm -f worker-sess-t1" in c for c in flattened)
        assert any("pod rm -f egress-sess-t1" in c for c in flattened)
        assert any("network rm sess-sess-t1" in c for c in flattened)
        assert any("secret rm sess-sess-t1-token" in c for c in flattened)

    def test_worker_failure_revokes_lease(self, tmp_path):
        _, broker, _, result = _provision(tmp_path, fail_at="r4-companion@sha256:abc")
        assert result.state == "failed"
        lease = broker.get_lease(result.lease_id)
        assert lease is None or not lease.is_valid

    @pytest.mark.parametrize("failure_mode", ["returncode", "exception"])
    @pytest.mark.parametrize(
        ("fail_at", "resource"),
        [
            ("worker-cleanup", "container"),
            ("egress-cleanup", "pod"),
            ("network", "network"),
            ("secret", "secret"),
        ],
    )
    def test_cleanup_failure_is_sanitized_and_clean_retry_finishes(
        self, tmp_path, monkeypatch, fail_at, resource, failure_mode
    ):
        broker = SecretBroker()
        podman = FakePodman()
        if failure_mode == "returncode":
            podman.fail_at = fail_at
        else:
            podman.raise_on = fail_at
        podman.failure_stderr = "session_token=do-not-expose"
        revoked = []
        monkeypatch.setattr(
            broker,
            "revoke_by_session",
            lambda sid, actor: revoked.append((sid, actor)),
        )
        provisioner = FrontendPodmanProvisioner(broker, podman=podman, session_root=tmp_path)

        with pytest.raises(TeardownError) as caught:
            provisioner.teardown("cleanup")
        assert resource in caught.value.resources
        assert "do-not-expose" not in str(caught.value)
        assert "session_token" not in str(caught.value)
        assert revoked == []

        podman.fail_at = None
        podman.raise_on = None
        provisioner.teardown("cleanup")
        assert revoked == [("cleanup", "sweeper")]

    def test_filesystem_cleanup_failure_does_not_revoke_and_clean_retry_finishes(
        self, tmp_path, monkeypatch
    ):
        from umrs.hosts import inline

        broker = SecretBroker()
        revoked = []
        monkeypatch.setattr(
            broker,
            "revoke_by_session",
            lambda sid, actor: revoked.append((sid, actor)),
        )
        target = tmp_path / "cleanup"
        target.mkdir()
        original = inline.shutil.rmtree
        failed = []

        def fail_once(path, *args, **kwargs):
            if Path(path) == target and not failed:
                failed.append(target)
                raise PermissionError("session_token=do-not-expose")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(inline.shutil, "rmtree", fail_once)
        provisioner = FrontendPodmanProvisioner(broker, podman=FakePodman(), session_root=tmp_path)
        with pytest.raises(TeardownError, match="session_dir"):
            provisioner.teardown("cleanup")
        assert revoked == [] and target.exists()
        provisioner.teardown("cleanup")
        assert revoked == [("cleanup", "sweeper")] and not target.exists()

    def test_confirmed_absent_resources_are_idempotent_success(self, tmp_path):
        broker = SecretBroker()
        podman = FakePodman()
        podman.failure_stderr = "no such container"
        podman.fail_at = "worker-cleanup"
        provisioner = FrontendPodmanProvisioner(broker, podman=podman, session_root=tmp_path)
        provisioner.teardown("cleanup")


class TestTemplates:
    def test_nginx_conf_bootstrap_http_uplink_has_no_ca(self):
        conf = render_nginx_conf(_cfg(infer_uplink="http", infer_host="10.99.0.4"))
        assert "proxy_pass http://$um_infer" in conf
        assert "internal-ca.pem" not in conf
        assert "proxy_ssl_verify" not in conf
        assert "resolver " not in conf  # literal IP: no generic resolution needed

    def test_nginx_conf_https_uplink_needs_ca(self):
        conf = render_nginx_conf(_cfg(infer_uplink="https", infer_host="10.99.0.4"))
        assert "https://" in conf
        assert "internal-ca.pem" in conf
        assert "proxy_ssl_verify on" in conf

    def test_nginx_conf_name_upstream_gets_bridge_resolver(self):
        conf = render_nginx_conf(
            _cfg(infer_uplink="http", infer_host="umrs-infer", infer_resolve_via="172.20.8.1")
        )
        assert "resolver 172.20.8.1 valid=10s;" in conf
        assert "set $um_infer umrs-infer:8443;" in conf
        assert "rewrite ^/(.+)$ /s/sess-t1/$1 break;" in conf
        assert "proxy_pass http://$um_infer;" in conf

    def test_nginx_conf_absent_resolve_via_emits_no_resolver(self):
        conf = render_nginx_conf(_cfg(infer_uplink="http", infer_host="umrs-infer"))
        assert "resolver " not in conf
        assert "set $um_infer" in conf

    def test_nginx_conf_https_uplink_emits_tls_and_host_var(self):
        conf = render_nginx_conf(_cfg(infer_uplink="https", infer_host="umrs-infer"))
        assert "proxy_pass https://$um_infer" in conf
        assert "proxy_ssl_verify on" in conf

    def test_squid_deny_set_dedups_shared_hosts(self):
        conf = render_squid_conf(_cfg(gateway_host="data0.x", umrs_host="data0.x"))
        assert conf.count("data0.x") == 1  # duplicate dstdomain entries are a FATAL acl bug

    def test_nginx_conf_never_logs_authorization(self):
        conf = render_nginx_conf(_cfg())
        assert "$http_authorization" not in conf
        assert "listen 8080" in conf
        assert "proxy_buffering off" in conf
        assert "proxy_request_buffering off" in conf
        assert "client_max_body_size 512m" in conf
        assert "s/sess-t1/" in conf

    def test_squid_conf_deny_set(self):
        conf = render_squid_conf(_cfg())
        assert "http_access deny infra_ips" in conf
        assert "10.0.0.0/8" in conf
        assert "169.254.0.0/16" in conf
        # host.containers.internal must NOT sit next to .internal (squid fatal overlap).
        assert "host.containers.internal" not in conf
        assert ".internal" in conf
        assert "gw.example.org" in conf
        assert "http_access deny CONNECT !SSL_ports" in conf
        assert "http_access allow all" in conf

    def test_squid_allowlist_mode(self):
        conf = render_squid_conf(
            _cfg(web_policy="allowlist", web_allow_domains=("pypi.org", "github.com"))
        )
        assert "acl allowed dstdomain" in conf
        assert "http_access deny !allowed" in conf

    def test_squid_allowlist_file_egressguard_schema_parity(self):
        content = render_allowlist_file(("PYPI.ORG", "github.com.", " pypi.org ", ""))
        assert content == "github.com\npypi.org\n"  # normalized, deduped, sorted

    def test_allowlist_file_empty_means_deny_all_fail_closed(self):
        assert render_allowlist_file(()) == ""
        assert render_allowlist_file(("", " ", "..")) == ""

    def test_allowlist_mounts_allow_file(self, tmp_path):
        _, _, podman, _ = _provision(
            tmp_path, web_policy="allowlist", web_allow_domains=("pypi.org",)
        )
        flattened = [" ".join(c) for c in podman.calls]
        assert any("squid-allow.txt:/etc/squid/allow.txt" in c for c in flattened)
        assert any("squid.conf:/etc/squid/squid.conf" in c for c in flattened)

    def test_selftest_script_self_consistency(self):
        assert "exit 78" in SELFTEST_SCRIPT
        assert "egress" in SELFTEST_SCRIPT
        assert "example.com" in SELFTEST_SCRIPT


class TestWorkerHardening:
    def test_cpu_only_no_gpu(self):
        argv = " ".join(worker_run_args(_cfg()).argv)
        for forbidden in (
            "--gpus",
            "/dev/nvidia",
            "NVIDIA_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "vllm",
            "model_cache",
        ):
            assert forbidden not in argv
        assert "--cap-drop ALL" in argv
        assert "--read-only" in argv
        assert "--security-opt no-new-privileges" in argv
        assert "--network sess-sess-t1" in argv
        assert "egress-net" not in argv  # worker attaches the session net only

    def test_worker_command_and_rail_env(self):
        argv = worker_run_args(_cfg(rail_port=8081)).argv
        assert argv[-2:] == ("venue", "worker")
        assert argv[-3] == "r4-companion@sha256:abc"
        env_pairs = _env_values(argv)
        expected = {
            "R4_VENUE_SESSION_ID=sess-t1",
            "R4_VENUE_RAIL_URL=http://egress:8081",
            "R4_ENDPOINT_URL=http://egress:8080",
            "HOME=/tmp/home",
        }
        assert expected <= set(env_pairs)
        token_leaks = [e for e in env_pairs if e.startswith("R4_VENUE_SESSION_TOKEN=")]
        assert token_leaks == []

    def test_worker_env_carries_the_started_web_access(self):
        """ADR-099 D-9 (RS-1 fix W1): the worker's web guard follows the choice
        the sandbox was started with, the one squid enforces; a restored copy
        without a choice used to leave the worker's web tools refusing."""
        cases = (
            (_cfg(), "R4_WEB_ACCESS=public"),
            (_cfg(web_policy="none"), "R4_WEB_ACCESS=none"),
            (
                _cfg(web_policy="allowlist", web_allow_domains=(".arxiv.org", "pypi.org")),
                "R4_WEB_ACCESS=allowlist:.arxiv.org,pypi.org",
            ),
        )
        for cfg, expected in cases:
            env_pairs = _env_values(worker_run_args(cfg).argv)
            assert [e for e in env_pairs if e.startswith("R4_WEB_ACCESS=")] == [expected]

    def test_nginx_rail_listener_only_with_upstream(self):
        without = render_nginx_conf(_cfg())
        assert "listen 8081" not in without
        conf = render_nginx_conf(_cfg(rail_upstream="169.254.1.2:8000"))
        assert "listen 8081" in conf
        assert "location /umrs/companion/sessions/sess-t1/rail/" in conf
        assert "proxy_pass http://169.254.1.2:8000;" in conf
        for header in ("X-User-ID", "X-Verified-Project-ID", "X-Verified-HMAC", "X-Project-ID"):
            assert f'proxy_set_header {header} "";' in conf
        assert "location / { return 404; }" in conf
        assert "$http_authorization" not in conf

    def test_web_policy_none_skips_squid(self, tmp_path):
        _, _, podman, _ = _provision(tmp_path, web_policy="none")
        flattened = [" ".join(c) for c in podman.calls]
        assert not any("squid" in c for c in flattened)


class TestBrokerLeaseShape:
    def test_lease_bindings(self, tmp_path):
        _, broker, _, result = _provision(tmp_path)
        lease = broker.get_lease(result.lease_id)
        assert lease.scope == "inference"
        assert lease.owner_id == "alice"
        assert lease.source_ids == ("11111111-1111-4111-8111-111111111111",)
        assert lease.max_lifetime_at is not None


def test_every_podman_call_starts_with_a_real_subcommand(tmp_path):
    """`_run_ok(step, *args)` labels the step; the label is never an argv word.
    The live receipt of 2026-09-21 failed with `podman create --internal …`
    because the network step had dropped its leading `network`."""
    broker = SecretBroker()
    podman = FakePodman()
    prov = FrontendPodmanProvisioner(broker, podman=podman, session_root=tmp_path)
    prov.provision(_cfg(session_id="argv-1"))
    subcommands = {"network", "secret", "pod", "run", "inspect", "rm", "stop", "info"}
    for call in podman.calls:
        assert call[0] in subcommands, call
    network = next(c for c in podman.calls if c[:2] == ("network", "create"))
    assert network[2:4] == ("--internal", "--subnet") and network[-1] == "sess-argv-1"


def test_egress_ip_comes_from_the_pod_infra_container(tmp_path):
    """podman inspect on a POD name has no NetworkSettings; the provisioner must
    resolve the infra container id first (live receipt 5, 2026-09-22)."""
    broker = SecretBroker()
    podman = FakePodman()
    prov = FrontendPodmanProvisioner(broker, podman=podman, session_root=tmp_path)
    result = prov.provision(_cfg(session_id="ip-1"))
    assert result.state == "running" and result.egress_ip == "172.18.52.9"
    pod_inspect = next(c for c in podman.calls if c[:2] == ("pod", "inspect"))
    assert pod_inspect == ("pod", "inspect", "egress-ip-1", "--format", "{{.InfraContainerID}}")
    ctr_inspect = next(c for c in podman.calls if c[0] == "inspect")
    assert ctr_inspect == ("inspect", "--type", "container", "infra-abc123")


def test_cpu_limit_is_dropped_when_the_controller_is_not_delegated(tmp_path):
    """Rootless user slices without Delegate=cpu: crun refuses --cpus outright
    (live receipt 6, 2026-09-22) — the limit goes, the session stays."""
    broker = SecretBroker()
    podman = FakePodman()
    podman.controllers = "[memory pids]"
    prov = FrontendPodmanProvisioner(broker, podman=podman, session_root=tmp_path)
    result = prov.provision(_cfg(session_id="cg-1"))
    assert result.state == "running"
    worker = next(c for c in podman.calls if c[0] == "run" and "worker-cg-1" in c)
    assert "--cpus" not in worker and "--memory" in worker


def test_limits_apply_when_controllers_are_delegated_or_unknown(tmp_path):
    broker = SecretBroker()
    podman = FakePodman()
    prov = FrontendPodmanProvisioner(broker, podman=podman, session_root=tmp_path)
    prov.provision(_cfg(session_id="cg-2"))
    worker = next(c for c in podman.calls if c[0] == "run" and "worker-cg-2" in c)
    assert "--cpus" in worker and "--memory" in worker
    assert "--cpus" in worker_run_args(_cfg()).argv  # no probe → both limits
