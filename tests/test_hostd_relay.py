"""The host's token beside the worker's lease (ADR-098 D-6).

A lease issued to an agent host passes the worker rail and the inference
relay only with a token of that host. The sidecar adds it from one file the
agent keeps fresh; the worker never holds it. Before this change the launch
code had no place for it and every call of such a worker was refused
``host_token_required``.

The inline mode must not move: its sidecar configuration and its podman
arguments are held here against what they were before the seam.
"""

from __future__ import annotations

import hashlib
import json
import logging
import stat
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.test_hostd_agent import IMAGES, FakePodman, Rig
from tests.test_hosts_api import HOST, VENUE
from tests.test_hosts_work import WORKER, sandbox
from umrs.hosts.agent import cli
from umrs.hosts.agent.client import TOKEN_HEADER, HostApi
from umrs.hosts.agent.config import load_private_key
from umrs.hosts.agent.loop import Agent
from umrs.hosts.agent.relay import REFRESH_SECONDS, RelayRefused, RelayToken
from umrs.hosts.agent.sandbox import Sandboxes
from umrs.hosts.identity import (
    MAX_TOKEN_SECONDS,
    lease_host_refusal,
    unb64url,
    verify_host_token,
)
from umrs.hosts.inline import (
    HOST_TOKEN_INCLUDE,
    EdgeUplink,
    InlineHostRuntime,
    render_nginx_conf,
    sidecar_name,
)
from umrs.hosts.runtime import SandboxConfig
from umrs.jobs.secret_broker import SecretBroker

pytest.importorskip("cryptography")
pytest.importorskip("fastapi")

FLAG = "UMRS_HOST_AGENT_API_ENABLED"
RAIL = "/umrs/companion/sessions/sess-1/rail/"
# sha256 of the rendered text on ``devel`` before the seam (2026-12-25).
RENDERED_WITH_RAIL = "044bb14a4c8dd0e5efcc85abebf66f2f30a53891964718293656d77fdf2c1bba"
RENDERED_PLAIN = "a6bd6a5a668f9157cba9e0e277f6319572d9c9ae21625471d96e5f9d749c8593"
SIDECAR = sidecar_name("sess-1")


def _with_rail() -> SandboxConfig:
    return sandbox(rail_upstream="169.254.1.2:8000")


def _plain() -> SandboxConfig:
    return sandbox(infer_host="umrs-infer", infer_uplink="http", infer_resolve_via="10.89.0.1")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")


# ── the inline mode does not move ───────────────────────────────────────────


def test_the_inline_configuration_is_byte_identical_to_before_the_seam():
    assert _digest(render_nginx_conf(_with_rail(), rail_path=RAIL)) == RENDERED_WITH_RAIL
    assert _digest(render_nginx_conf(_plain())) == RENDERED_PLAIN
    explicit = render_nginx_conf(_with_rail(), rail_path=RAIL, host_token_include="")
    assert _digest(explicit) == RENDERED_WITH_RAIL


def test_the_seam_adds_one_include_to_each_proxied_location_and_nothing_else():
    before = render_nginx_conf(_with_rail(), rail_path=RAIL)
    after = render_nginx_conf(_with_rail(), rail_path=RAIL, host_token_include=HOST_TOKEN_INCLUDE)
    line = f"      include {HOST_TOKEN_INCLUDE};\n"
    assert after.count(line) == 2 and after.replace(line, "") == before
    for block in after.split("location ")[1:3]:
        body = block.split("}", 1)[0]
        assert "proxy_pass" in body and line in body  # beside the other headers


def _inline_calls(tmp_path: Path, **more: Any) -> tuple[FakePodman, Path]:
    podman, root = FakePodman(), tmp_path / "inline"
    runtime = InlineHostRuntime(
        SecretBroker(venue=VENUE), lambda _cfg: WORKER, podman=podman, session_root=root, **more
    )
    assert runtime.provision(_with_rail()).state == "running"
    return podman, root


def test_the_inline_runtime_writes_and_runs_what_it_did(tmp_path):
    podman, root = _inline_calls(tmp_path)
    text = (root / "sess-1" / "nginx.conf").read_text()
    assert _digest(text) == _digest(render_nginx_conf(_with_rail(), rail_path=WORKER.rail_path))
    assert "include" not in text and not (root / "sess-1" / "host").exists()
    (nginx,) = [call for call in podman.ran("run") if "--pod" in call and "CHOWN" in call]
    assert nginx == (
        "run",
        "-d",
        "--pod",
        "egress-sess-1",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--cap-add",
        "CHOWN",
        "--cap-add",
        "SETUID",
        "--cap-add",
        "SETGID",
        "--tmpfs",
        "/var/cache/nginx:rw,size=32m",
        "--tmpfs",
        "/var/run:rw,size=4m",
        "-v",
        f"{root}/sess-1/nginx.conf:/etc/nginx/nginx.conf:ro,z",
        _with_rail().nginx_image,
    )
    assert SIDECAR not in podman.containers


def test_with_a_host_token_only_the_sidecar_differs(tmp_path):
    plain, _root = _inline_calls(tmp_path / "a")
    written: list[Path] = []
    seamed, root = _inline_calls(tmp_path / "a", host_token=written.append)
    assert written == [root / "sess-1" / "host"]
    extra = ("--name", SIDECAR, "-v", f"{root}/sess-1/host:/etc/nginx/umrs-host:ro,z")
    changed = [(a, b) for a, b in zip(plain.calls, seamed.calls, strict=True) if a != b]
    ((before, after),) = changed
    at = after.index("--name")
    assert after[at : at + 4] == extra
    assert after[:at] + after[at + 4 :] == before


# ── the edge an agent host forwards to ──────────────────────────────────────


def _through(edge: EdgeUplink) -> str:
    return render_nginx_conf(
        _with_rail(), rail_path=RAIL, host_token_include=HOST_TOKEN_INCLUDE, uplink=edge
    )


def test_both_locations_go_to_the_edge_over_checked_tls():
    """Before: plain http to the front's own addresses, so the lease and the
    host token would have crossed the network in the clear."""
    text = _through(EdgeUplink("umrs.example:8443", "/site-a"))
    assert "rewrite ^/(.*)$ /site-a/gw/hosts/infer/sess-1/$1 break;" in text
    assert f"rewrite ^{RAIL}(.*)$ /site-a/gw/hosts/rail/sess-1/$1 break;" in text
    for line in (
        "proxy_pass https://umrs.example:8443;",
        "proxy_ssl_verify on;",
        "proxy_ssl_trusted_certificate /etc/nginx/umrs-host/ca.pem;",
        "proxy_ssl_server_name on;",
        "proxy_ssl_name umrs.example;",
        "proxy_set_header Host umrs.example:8443;",
        f"include {HOST_TOKEN_INCLUDE};",
    ):
        assert text.count(line) == 2, line
    assert text.count("proxy_pass ") == 2


def test_no_address_the_server_sent_is_left_in_the_sidecar():
    cfg, text = _with_rail(), _through(EdgeUplink("umrs.example"))
    assert cfg.rail_upstream not in text and cfg.infer_host not in text
    assert "http://" not in text


def test_the_rail_needs_no_address_of_the_front():
    text = render_nginx_conf(_plain(), rail_path=RAIL, uplink=EdgeUplink("umrs.example"))
    assert text.count("proxy_pass https://umrs.example;") == 2


# ── the agent host ──────────────────────────────────────────────────────────


class RelayRig(Rig):
    """The rig of ``test_hostd_agent`` with the agent as ``umrs-hostd run``
    builds it: its sandboxes are given the host's token."""

    def new_agent(self, wall: Any = None) -> Agent:
        self.restarts += 1
        later = self.restarts * 8  # as the base rig: a restart takes time
        self.api = HostApi(
            site=VENUE,
            host_id=HOST,
            private_key=load_private_key(self.config.key_file),
            transport=self.wire,
            wall=wall or (lambda: time.time() + later),
        )
        boxes = Sandboxes(
            HOST,
            podman=self.podman,
            session_root=self.config.session_dir,
            relay=RelayToken(self.api.relay_token),
        )
        self.agent = Agent(self.config, self.api, boxes, clock=self.clock, rng=lambda: 1.0)
        return self.agent

    @property
    def token_file(self) -> Path:
        return self.config.session_dir / "sess-1" / "host" / "token.conf"

    def file_token(self) -> str:
        directive, name, value = self.token_file.read_text().split()
        assert (directive, name) == ("proxy_set_header", TOKEN_HEADER)
        assert value.startswith('"') and value.endswith('";')
        return value[1:-2]

    def signals(self) -> list[tuple[str, ...]]:
        return self.podman.ran("kill")


@pytest.fixture()
def rig(tmp_path: Path) -> RelayRig:
    return RelayRig(tmp_path)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _steps(rig: Rig, times: int, seconds: float = 5) -> None:
    for _ in range(times):
        rig.step(seconds)


def _claims(token: str) -> dict[str, Any]:
    return json.loads(unb64url(token.split(".")[2]))


def test_umrs_hostd_gives_its_sandboxes_a_relay(rig):
    agent = cli.build_agent(rig.config, transport=rig.wire, podman=rig.podman)
    assert isinstance(agent._sandboxes._relay, RelayToken)
    assert "umrs-host.v1" not in repr(agent._sandboxes._relay)


def test_umrs_hostd_sends_its_sidecars_to_the_configured_edge(rig, tmp_path):
    ca = tmp_path / "site-ca.pem"
    ca.write_text("certificates of site-a\n")
    rig.config = replace(rig.config, ca_file=str(ca))
    agent = cli.build_agent(rig.config, transport=rig.wire, podman=rig.podman)
    boxes = agent._sandboxes
    assert boxes._uplink == EdgeUplink("umrs.example", "")
    boxes._relay.write(tmp_path / "host")
    assert (tmp_path / "host" / "ca.pem").read_text() == ca.read_text()
    assert _mode(tmp_path / "host" / "ca.pem") == 0o600
    assert sorted(p.name for p in (tmp_path / "host").iterdir()) == ["ca.pem", "token.conf"]


def test_a_direct_server_keeps_the_addresses_it_sent(rig):
    rig.config = replace(rig.config, server_url="http://127.0.0.1:8000", api_prefix="/umrs")
    agent = cli.build_agent(rig.config, transport=rig.wire, podman=rig.podman)
    assert agent._sandboxes._uplink is None
    assert agent._sandboxes._relay._ca_bundle is None


def test_the_sidecar_is_given_a_token_of_this_host_in_one_private_file(rig):
    rig.running()
    token = rig.file_token()
    claims = verify_host_token(token, rig.site.keys)
    assert (claims.host_id, claims.venue, claims.use) == (HOST, VENUE, "")
    assert claims.expires_at - claims.issued_at == MAX_TOKEN_SECONDS
    assert _mode(rig.token_file) == 0o600
    assert _mode(rig.token_file.parent) == 0o700


def test_the_sidecar_includes_the_file_and_mounts_it_read_only(rig):
    rig.running()
    conf = (rig.config.session_dir / "sess-1" / "nginx.conf").read_text()
    assert conf.count(f"include {HOST_TOKEN_INCLUDE};") == 1
    assert rig.file_token() not in conf
    nginx = rig.podman.ran("run")[0]
    assert SIDECAR in nginx
    assert f"{rig.token_file.parent}:/etc/nginx/umrs-host:ro,z" in nginx
    worker = rig.podman.ran("run")[-1]
    assert "worker-sess-1" in worker
    assert "umrs-host" not in " ".join(worker)  # the worker has no mount of it


def test_the_token_opens_the_lease_of_this_host_and_of_no_other(rig):
    """Before: nothing presented a host token, so the lease was refused."""
    rig.running()
    (lease_token,) = rig.podman.stdin
    lease = rig.site.broker.lease_by_plaintext_token(lease_token)
    assert lease_host_refusal(lease, "") == "host_token_required"
    presented = verify_host_token(rig.file_token(), rig.site.keys).host_id
    assert lease_host_refusal(lease, presented) == ""
    elsewhere, _token = rig.site.broker.issue_lease(
        "session-sess-9", "inference-token", "inference", session_id="sess-9", host_id="hostd-2"
    )
    assert lease_host_refusal(elsewhere, presented) == "rail.host_mismatch"


def _everything_inspectable(rig: RelayRig, caplog: Any) -> str:
    """Logs at DEBUG, every podman argument (a container's environment is
    one), what podman was given on stdin, ``nginx.conf`` and two ``repr``."""
    conf = (rig.config.session_dir / "sess-1" / "nginx.conf").read_text()
    parts = [record.getMessage() for record in caplog.records]
    parts += [" ".join(call) for call in rig.podman.calls]
    parts += [*rig.podman.stdin, conf, repr(rig.agent.tracked)]
    parts.append(repr(rig.agent._sandboxes._relay))
    return "\n".join(parts)


def _three_tokens(rig: RelayRig) -> list[str]:
    """A start, a renewal podman fails while quoting its input, a renewal."""
    rig.running()
    seen = [rig.file_token()]
    rig.podman.failing = {"kill"}
    rig.step(REFRESH_SECONDS)
    seen.append(rig.file_token())
    rig.podman.failing = set()
    rig.step(5)
    return [*seen, rig.file_token()]


def test_the_host_token_is_in_no_argument_environment_secret_or_log(rig, caplog):
    with caplog.at_level(logging.DEBUG):
        seen = _three_tokens(rig)
    assert len(set(seen)) == 3
    sink = _everything_inspectable(rig, caplog)
    # The signature: the payload's first characters are the same for all.
    assert list(filter(sink.__contains__, (t.split(".")[3][:24] for t in seen))) == []
    assert TOKEN_HEADER not in sink
    assert "did not take the signal" in caplog.text  # the failure was logged


def test_the_token_is_renewed_well_before_it_expires_without_a_restart(rig):
    rig.running()
    first = rig.file_token()
    _steps(rig, int(REFRESH_SECONDS // 5) - 1)
    assert (rig.signals(), rig.file_token()) == ([], first)
    rig.step(5)
    second = rig.file_token()
    assert _claims(second)["nonce"] != _claims(first)["nonce"]
    assert rig.signals() == [("kill", "--signal", "HUP", SIDECAR)]
    assert verify_host_token(second, rig.site.keys).host_id == HOST
    assert 3 * REFRESH_SECONDS <= MAX_TOKEN_SECONDS  # two renewals may fail
    assert list(rig.token_file.parent.iterdir()) == [rig.token_file]


def test_a_renewal_does_not_touch_the_worker_or_its_secret(rig):
    rig.running()
    runs, removed = len(rig.podman.ran("run")), len(rig.podman.ran("rm"))
    _steps(rig, int(3 * REFRESH_SECONDS // 5))
    assert len(rig.signals()) == 3
    assert (len(rig.podman.ran("run")), len(rig.podman.ran("rm"))) == (runs, removed)
    assert len(rig.podman.stdin) == 1  # the lease token, once
    assert "worker-sess-1" in rig.podman.containers


def test_a_renewal_that_failed_is_tried_again_at_the_next_poll(rig):
    rig.running()
    rig.podman.failing = {"kill"}
    rig.step(REFRESH_SECONDS)
    assert len(rig.signals()) == 1
    rig.step(5)
    assert len(rig.signals()) == 2
    rig.podman.failing = set()
    rig.step(5)
    rig.step(5)
    assert len(rig.signals()) == 3  # renewed: the next one is a period away


def test_the_token_is_renewed_while_the_server_is_away(rig):
    rig.running()
    first = rig.file_token()
    rig.wire.down = True
    rig.step(REFRESH_SECONDS)
    rig.step(1)  # backing off from the server; the host goes on
    assert rig.file_token() != first and len(rig.signals()) == 1


def test_a_restarted_agent_renews_at_once(rig):
    rig.running()
    first = rig.file_token()
    rig.new_agent()
    rig.step(1)
    assert rig.file_token() != first
    assert rig.signals() == [("kill", "--signal", "HUP", SIDECAR)]


def test_a_stopped_sandbox_leaves_no_token_behind(rig):
    assignment_id = rig.running()
    rig.site.work.request_stop("sess-1", "owner")
    rig.step(5)
    assert rig.state(assignment_id) == "ended"
    assert not (rig.config.session_dir / "sess-1").exists()
    rig.step(REFRESH_SECONDS)
    assert rig.signals() == []


def test_a_token_that_cannot_be_written_fails_the_start_by_name(rig, monkeypatch):
    rig.step()
    relay = rig.agent._sandboxes._relay
    monkeypatch.setattr(relay, "_sign", lambda: 'x";\nproxy_pass http://elsewhere;#')
    item = rig.site.work.offer(HOST, sandbox(), WORKER)
    rig.step(5)
    assert rig.end(item.assignment_id) == "host: provision_failed: host_token"
    assert not (rig.config.session_dir / "sess-1").exists()


@pytest.mark.parametrize(
    "answer",
    ["", "not-a-token", 'umrs-host.v1.a.b";\nreturn 200;#', "umrs-host.v1.a.b c", None],
)
def test_only_the_shape_of_a_host_token_reaches_the_configuration(tmp_path, answer):
    with pytest.raises(RelayRefused):
        RelayToken(lambda: answer).write(tmp_path / "host")
    assert not (tmp_path / "host").exists()


def test_refresh_reports_what_podman_cannot_do(rig):
    rig.running()

    def broken(*args: str, input_text: str | None = None) -> Any:
        raise subprocess.TimeoutExpired(args, 30)

    boxes = Sandboxes(
        HOST,
        podman=broken,
        session_root=rig.config.session_dir,
        relay=RelayToken(rig.api.relay_token),
    )
    assert boxes.refresh("sess-1") is False
    assert boxes.refresh("sess-0") is False  # no such sandbox: nothing is written
    assert not (rig.config.session_dir / "sess-0").exists()
    assert Sandboxes(HOST, podman=broken).refresh("sess-1") is True  # no relay, no token
    assert IMAGES  # the rig's list is the host's own
