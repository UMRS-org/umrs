"""``umrs-hostd`` defends its host (ADR-098 D-3, SH-H3c).

What a server answer may make the agent run, how the agent reaches the server
and how it keeps its key. A compromised server is played by rewriting the
real claim answer on its way to the agent. Before this slice no agent
existed, so every test fails on the old code.
"""

from __future__ import annotations

import http.client
import json
import os
import ssl
from pathlib import Path
from typing import Any

import pytest
from tests.test_hostd_agent import IMAGES, Rig
from tests.test_hosts_api import HOST
from tests.test_hosts_work import WORKER, sandbox
from umrs.hosts.agent import cli
from umrs.hosts.agent.client import (
    MAX_ANSWER_BYTES,
    Answer,
    HttpTransport,
    Unreachable,
    tls_context,
)
from umrs.hosts.agent.config import (
    ConfigError,
    ca_bundle,
    check_api_prefix,
    check_server_url,
    create_private_key,
    load_config,
    load_private_key,
)
from umrs.hosts.agent.guard import OfferRefused, read_sandbox
from umrs.hosts.inline import EdgeUplink
from umrs.hosts.work import sandbox_document

pytest.importorskip("cryptography")
pytest.importorskip("fastapi")

FLAG = "UMRS_HOST_AGENT_API_ENABLED"
OTHER_IMAGE = "registry.example/other@sha256:" + "b" * 64


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")


@pytest.fixture()
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


# ── a server answer cannot widen what the host runs ─────────────────────────


def _set(part: str, name: str, value: Any) -> Any:
    def change(assignment: dict[str, Any]) -> None:
        target = assignment[part] if part else assignment
        target[name] = value

    return change


ATTACKS = [
    # extra podman flags, wherever a server might put them
    (_set("worker", "podman_args", ["--privileged"]), "worker_field_unknown"),
    (_set("worker", "privileged", True), "worker_field_unknown"),
    (_set("sandbox", "podman_args", ["--cap-add", "ALL"]), "sandbox_field_unknown"),
    (_set("", "run_args", ["--privileged"]), "assignment_field_unknown"),
    # a flag where the image goes: podman would read it as an option
    (_set("worker", "image", "--privileged"), "image_not_allowed"),
    (_set("worker", "image", "--volume=/:/host"), "image_not_allowed"),
    # an image this host's list does not name
    (_set("worker", "image", OTHER_IMAGE), "image_not_allowed"),
    (_set("sandbox", "nginx_image", OTHER_IMAGE), "sidecar_image_not_allowed"),
    (_set("sandbox", "squid_image", OTHER_IMAGE), "sidecar_image_not_allowed"),
    # a host path mount
    (_set("worker", "volumes", ["/:/host"]), "worker_field_unknown"),
    (_set("sandbox", "mounts", ["/etc:/etc"]), "sandbox_field_unknown"),
    # values the launch code writes into podman arguments, paths and configs
    (_set("sandbox", "session_id", "x,type=env,target=LEAK"), "session_id_invalid"),
    (_set("sandbox", "session_id", "../../etc"), "session_id_invalid"),
    (_set("sandbox", "session_id", "-v=/:/host"), "session_id_invalid"),
    (_set("sandbox", "subnet", "0.0.0.0/0"), "subnet_invalid"),
    (_set("sandbox", "subnet", "172.18.52.0/24 --privileged"), "subnet_invalid"),
    (_set("sandbox", "worker_memory", "16g --privileged"), "worker_memory_invalid"),
    (_set("sandbox", "worker_cpus", "8 -v /:/host"), "worker_cpus_invalid"),
    (_set("sandbox", "worker_uid", 0), "worker_uid_invalid"),
    (_set("sandbox", "worker_uid", "0,mode=0444"), "worker_uid_invalid"),
    (_set("sandbox", "infer_host", "x;} server { listen 9"), "infer_host_invalid"),
    (_set("sandbox", "internal_ca_path", "/etc/../../x;"), "internal_ca_path_invalid"),
    (_set("sandbox", "rail_upstream", "host:1; proxy_pass http://x"), "rail_upstream_invalid"),
    (
        _set("sandbox", "web_allow_domains", ["a\nhttp_access allow all"]),
        "web_allow_domains_invalid",
    ),
    (_set("sandbox", "umrs_host", "x\nhttp_access allow all"), "umrs_host_invalid"),
    (_set("worker", "rail_path", "/ { return 200; } location /x"), "rail_path_invalid"),
    # the worker's own environment cannot replace the runtime's way out
    (_set("worker", "env", [["HTTPS_PROXY", "http://elsewhere:1"]]), "env_reserved"),
    (_set("worker", "env", [["no_proxy", "*"]]), "env_reserved"),
    (_set("worker", "env", [["A=B --privileged", "x"]]), "env_invalid"),
    (_set("worker", "command", "sh -c id"), "command_invalid"),
    (_set("", "role", "database"), "role_not_served"),
    # a session's document renamed to the MCP role: its fields are not MCP's
    (_set("", "role", "mcp"), "assignment_field_unknown"),
    (_set("", "session_id", "sess-9"), "session_mismatch"),
]


@pytest.mark.parametrize(
    "attack,name", ATTACKS, ids=[name + str(i) for i, (_, name) in enumerate(ATTACKS)]
)
def test_a_server_answer_outside_the_launch_code_is_refused_by_name(rig, caplog, attack, name):
    def forged(answer: Answer) -> Answer:
        body = json.loads(answer.body)
        attack(body["assignment"])
        return Answer(200, body=json.dumps(body).encode())

    rig.step()
    item = rig.site.work.offer(HOST, sandbox(), WORKER)
    rig.wire.forged["claim"] = forged
    rig.step(5)
    assert (
        rig.podman.calls
        == [("ps", "-a", "--filter", f"label=io.umrs.hostd.host={HOST}", "--format", "json")] * 3
    )
    assert f"refused by this host: {name}" in caplog.text
    assert rig.end(item.assignment_id) == f"host: refused: {name}"
    assert not rig.agent.tracked and not any(rig.config.session_dir.glob("*"))


def test_an_assignment_replayed_for_a_running_session_is_refused(rig):
    assignment_id = rig.running()
    held = next(body for body in rig.wire.answers if b'"lease"' in body)
    rig.wire.forged["claim"] = lambda _answer: Answer(200, body=held)
    runs = len(rig.podman.ran("run"))
    rig.step(5)
    assert len(rig.podman.ran("run")) == runs
    assert list(rig.agent.tracked) == [assignment_id] and rig.state(assignment_id) == "running"


def test_a_stop_order_cannot_name_a_path_or_a_flag(rig):
    rig.running()

    def forged(answer: Answer) -> Answer:
        stops = [{"assignment_id": "asg-" + "1" * 32, "session_id": "../../home", "reason": ""}]
        return Answer(200, body=json.dumps({"assignment": None, "stops": stops}).encode())

    rig.wire.forged["claim"] = forged
    calls = len(rig.podman.calls)
    rig.step(5)
    assert [call[0] for call in rig.podman.calls[calls:]] == ["ps"]


def test_every_field_of_the_sandbox_config_has_a_rule(rig):
    document = sandbox_document(sandbox())
    assert read_sandbox(dict(document), IMAGES) == sandbox()
    for name in document:
        with pytest.raises(OfferRefused):
            read_sandbox({**document, name: object()}, IMAGES)


def test_the_reserved_environment_is_what_the_launch_code_sets():
    from umrs.hosts.agent.guard import RESERVED_ENV

    assert {"HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"} < RESERVED_ENV and len(RESERVED_ENV) == 5


def test_a_default_image_is_checked_like_a_sent_one():
    document = sandbox_document(sandbox())
    del document["nginx_image"]
    with pytest.raises(OfferRefused, match="sidecar_image_not_allowed"):
        read_sandbox(document, frozenset({WORKER.image}))


# ── reaching the server ─────────────────────────────────────────────────────


def test_the_agent_sends_its_token_in_the_header_the_server_reads():
    from umrs.hosts.agent.client import TOKEN_HEADER
    from umrs.hosts.identity import HOST_TOKEN_HEADER

    assert TOKEN_HEADER == HOST_TOKEN_HEADER


@pytest.mark.parametrize(
    "url,code",
    [
        ("http://umrs.example", "server_url_not_https"),
        ("http://10.0.0.5:8000", "server_url_not_https"),
        ("http://localhost.example", "server_url_not_https"),
        ("ftp://umrs.example", "server_url_invalid"),
        ("https://user:pw@umrs.example", "server_url_invalid"),
        ("https://umrs.example/?next=x", "server_url_invalid"),
        ("umrs.example", "server_url_invalid"),
    ],
)
def test_the_server_url_is_https_unless_loopback(url, code):
    with pytest.raises(ConfigError) as refused:
        check_server_url(url)
    assert refused.value.code == code


@pytest.mark.parametrize(
    "url",
    ["https://umrs.example", "http://127.0.0.1:8000", "http://localhost:8000", "http://[::1]:8000"],
)
def test_https_and_loopback_urls_pass(url):
    assert check_server_url(url + "/") == url


@pytest.mark.parametrize(
    "url, prefix, code",
    [
        ("https://umrs.example", "/api", "api_prefix_invalid"),
        ("https://umrs.example", "/umrs", "api_prefix_not_local"),
        ("http://127.0.0.1:8000", "/gw", "server_url_not_https"),
        ("https://umrs.example/a b", "/gw", "server_url_invalid"),
        ("https://umrs.example/a;b", "/gw", "server_url_invalid"),
        ("https://umrs.example/$host", "/gw", "server_url_invalid"),
        ("https://[::1]:8443", "/gw", "server_url_invalid"),
    ],
)
def test_an_edge_a_sidecar_cannot_use_is_refused(url, prefix, code):
    with pytest.raises(ConfigError) as refused:
        check_api_prefix(url, prefix)
    assert refused.value.code == code


def test_the_edge_of_a_site_below_a_path(tmp_path):
    path = _config_file(tmp_path, tmp_path / "k")
    path.write_text(path.read_text().replace("umrs.example", "umrs.example:8443/site-a/"))
    config = load_config(path)
    assert config.api_prefix == "/gw"
    assert config.uplink == EdgeUplink("umrs.example:8443", "/site-a")


def test_a_ca_file_that_cannot_be_read_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="ca_file_missing"):
        ca_bundle(str(tmp_path / "absent.pem"))


def test_tls_verification_is_always_on_and_has_no_switch(tmp_path):
    for context in (tls_context(), HttpTransport("https://umrs.example").context):
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert HttpTransport("http://127.0.0.1:8000").context is None
    for switch in ("tls_verify", "verify", "insecure", "ca_verify"):
        path = tmp_path / f"{switch}.yaml"
        path.write_text(
            f"server_url: https://umrs.example\nsite: site-a\nhost_id: hostd-1\n"
            f"key_file: {tmp_path}/k\n{switch}: false\n"
        )
        with pytest.raises(ConfigError, match=f"config_unknown_setting: unknown setting: {switch}"):
            load_config(path)


class FakeResponse:
    def __init__(self, status: int, body: bytes = b"{}", **headers: str) -> None:
        self.status = status
        self._body = body
        self._headers = headers
        self.read_sizes: list[int] = []

    def getheader(self, name: str) -> str | None:
        return self._headers.get(name.replace("-", "_"))

    def read(self, size: int) -> bytes:
        self.read_sizes.append(size)
        return self._body[:size]


class FakeConnection:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.requests: list[tuple[str, str]] = []
        self.closed = False

    def request(self, method: str, path: str, **_sent: Any) -> None:
        self.requests.append((method, path))
        if isinstance(self.response, Exception):
            raise self.response

    def getresponse(self) -> Any:
        return self.response

    def close(self) -> None:
        self.closed = True


def _transport(response: Any) -> tuple[HttpTransport, FakeConnection]:
    connection = FakeConnection(response)
    return HttpTransport("https://umrs.example/base", connect=lambda: connection), connection


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_not_followed(status):
    transport, connection = _transport(FakeResponse(status, location="https://elsewhere.example/x"))
    with pytest.raises(Unreachable, match="redirect_refused"):
        transport.request("POST", "/umrs/hosts/claim", {"x-umrs-host-token": "t"}, b"{}")
    assert connection.requests == [("POST", "/base/umrs/hosts/claim")] and connection.closed


def test_an_answer_larger_than_the_cap_is_refused_before_or_while_reading():
    declared = FakeResponse(200, b"", content_length=str(MAX_ANSWER_BYTES + 1))
    transport, _ = _transport(declared)
    with pytest.raises(Unreachable, match="answer_too_large"):
        transport.request("POST", "/x", {}, b"{}")
    assert declared.read_sizes == []
    endless = FakeResponse(200, b"x" * (2 * MAX_ANSWER_BYTES))
    transport, _ = _transport(endless)
    with pytest.raises(Unreachable, match="answer_too_large"):
        transport.request("POST", "/x", {}, b"{}")
    assert endless.read_sizes == [MAX_ANSWER_BYTES + 1]
    transport, _ = _transport(FakeResponse(200, b"x" * MAX_ANSWER_BYTES))
    assert len(transport.request("POST", "/x", {}, b"{}").body) == MAX_ANSWER_BYTES


@pytest.mark.parametrize(
    "failure",
    [
        ConnectionRefusedError("refused"),
        TimeoutError("timed out"),
        ssl.SSLCertVerificationError("certificate verify failed"),
        http.client.RemoteDisconnected("closed"),
    ],
)
def test_a_network_failure_is_unreachable_and_names_only_its_class(failure):
    transport, connection = _transport(failure)
    with pytest.raises(Unreachable) as refused:
        transport.request("POST", "/x", {"x-umrs-host-token": "t"}, b"{}")
    assert str(refused.value) == f"network:{type(failure).__name__}" and connection.closed


def test_an_answer_that_is_not_a_json_object_is_no_answer(rig):
    rig.wire.forged["heartbeat"] = lambda _a: Answer(200, body=b"[1, 2]")
    rig.step()
    rig.wire.forged["heartbeat"] = lambda _a: Answer(200, body=b"<html>")
    rig.step(1)
    assert rig.wire.routes() == ["enroll", "heartbeat", "heartbeat"]
    assert rig.site.registry.get(HOST).state == "active"


# ── the key file and the enrollment token ───────────────────────────────────


def _config_file(tmp_path: Path, key: Path) -> Path:
    path = tmp_path / "hostd.yaml"
    path.write_text(
        f"server_url: https://umrs.example\nsite: site-a\nhost_id: hostd-1\nkey_file: {key}\n"
        f"allowed_images:\n  - {WORKER.image}\n"
    )
    return path


def test_the_key_file_must_be_0600(tmp_path, capsys):
    key = tmp_path / "host.key"
    create_private_key(key)
    assert load_private_key(key) is not None
    for mode in (0o640, 0o604, 0o644, 0o400, 0o700):
        key.chmod(mode)
        with pytest.raises(ConfigError) as refused:
            load_private_key(key)
        assert refused.value.code == "key_file_mode"
    assert cli.main(["run", "--config", str(_config_file(tmp_path, key))]) == 2
    assert "umrs-hostd: key_file_mode:" in capsys.readouterr().err


def test_the_key_file_must_be_owned_by_the_running_user(tmp_path, monkeypatch):
    key = tmp_path / "host.key"
    create_private_key(key)
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(key).st_uid + 1)
    with pytest.raises(ConfigError) as refused:
        load_private_key(key)
    assert refused.value.code == "key_file_owner"


def test_a_missing_linked_or_broken_key_file_is_refused_without_its_content(tmp_path):
    key = tmp_path / "host.key"
    with pytest.raises(ConfigError, match="key_file_missing"):
        load_private_key(key)
    create_private_key(key)
    link = tmp_path / "link.key"
    link.symlink_to(key)
    with pytest.raises(ConfigError, match="key_file_unreadable"):
        load_private_key(link)
    body = key.read_text().splitlines()[1]
    key.write_text("-----BEGIN NOTHING-----\n" + body + "\n")
    with pytest.raises(ConfigError, match="key_file_invalid") as refused:
        load_private_key(key)
    assert body not in str(refused.value)


def test_an_existing_key_is_never_replaced(tmp_path):
    key = tmp_path / "host.key"
    create_private_key(key)
    before = key.read_bytes()
    with pytest.raises(ConfigError, match="key_file_unwritable"):
        create_private_key(key)
    assert key.read_bytes() == before


def test_the_enrollment_token_comes_from_a_file_or_stdin_never_argv(tmp_path, capsys):
    import io

    token = cli.ENROLL_TOKEN_PREFIX + "x" * 20
    source = tmp_path / "token"
    source.write_text(token + "\n")
    assert cli.read_enrollment_token(str(source)) == token
    assert cli.read_enrollment_token("-", io.StringIO(token + "\n")) == token
    with pytest.raises(ConfigError, match="enroll_token_invalid") as refused:
        cli.read_enrollment_token("-", io.StringIO("not-a-token-value"))
    assert "not-a-token-value" not in str(refused.value)
    config = str(_config_file(tmp_path, tmp_path / "k"))
    for argv in (
        ["enroll", "--config", config, "--token", token],
        ["enroll", "--config", config, token],
    ):
        with pytest.raises(SystemExit):
            cli.main(argv)
    assert "--token-file" in capsys.readouterr().err


def test_a_token_issued_for_another_host_does_not_enroll_this_one(rig, tmp_path):
    from dataclasses import replace

    from umrs.hosts.enroll import issue_enrollment

    source = tmp_path / "token"
    source.write_text(issue_enrollment(rig.site.keys, "hostd-7").token)
    other = replace(rig.config, key_file=tmp_path / "other.key")
    with pytest.raises(ConfigError, match="enrolled_as_another_host"):
        cli.enroll(other, str(source), transport=rig.wire)
