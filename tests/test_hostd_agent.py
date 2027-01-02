"""The host agent ``umrs-hostd`` (ADR-098 D-3, SH-H3c).

The agent runs here against the real ``/umrs/hosts`` routes, in process
(:class:`Wire`), and a fake podman (:class:`FakePodman`): no network, no
container. Before this slice no agent existed, so every test fails on the old
code. Keys and tokens are generated per run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from tests.test_hosts_api import HOST, VENUE
from tests.test_hosts_work import WORKER, WorkSite, sandbox
from umrs.hosts.agent import cli
from umrs.hosts.agent.client import Answer, HostApi, Unreachable
from umrs.hosts.agent.config import AgentConfig, load_private_key
from umrs.hosts.agent.guard import OfferRefused
from umrs.hosts.agent.loop import EXIT_REMOVED, SKEW_RETRY_SECONDS, Agent
from umrs.hosts.agent.sandbox import (
    LABEL_ASSIGNMENT,
    LABEL_HOST,
    LABEL_SESSION,
    Sandboxes,
)
from umrs.hosts.enroll import issue_enrollment
from umrs.hosts.identity import HOST_TOKEN_HEADER, unb64url
from umrs.hosts.inline import worker_run_args
from umrs.hosts.mcp_launch import McpInstanceConfig
from umrs.hosts.runtime import SandboxConfig

pytest.importorskip("cryptography")
pytest.importorskip("fastapi")

FLAG = "UMRS_HOST_AGENT_API_ENABLED"
IMAGES = frozenset(
    {
        WORKER.image,
        SandboxConfig.__dataclass_fields__["nginx_image"].default,
        SandboxConfig.__dataclass_fields__["squid_image"].default,
    }
)
GHOST = "asg-" + "0" * 32
_OK = ("", 0)


class FakePodman:
    """The podman CLI as the launch code calls it; records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.stdin: list[str] = []
        self.containers: dict[str, dict[str, Any]] = {}
        self.secrets: dict[str, str] = {}
        self.failing: set[str] = set()

    def __call__(self, *args: str, input_text: str | None = None) -> Any:
        self.calls.append(args)
        if input_text is not None:
            self.stdin.append(input_text)
        verb = " ".join(args[:2]) if args[0] in ("secret", "pod") else args[0]
        handler = getattr(self, "_" + verb.replace(" ", "_"), None)
        failed = verb in self.failing
        out, code = ("", 1) if failed else (handler(args, input_text) if handler else _OK)
        # The worst podman: its error text quotes what it was given.
        return subprocess.CompletedProcess(args, code, out, f"boom {input_text}" if code else "")

    def _run(self, args: tuple[str, ...], _stdin: Any) -> tuple[str, int]:
        if "--name" not in args:
            return _OK
        name = args[args.index("--name") + 1]
        pairs = [args[i + 1] for i, arg in enumerate(args) if arg == "--label"]
        labels = dict(pair.split("=", 1) for pair in pairs)
        self.containers[name] = {"Labels": labels, "State": "running", "ExitCode": 0}
        return _OK

    def _rm(self, args: tuple[str, ...], _stdin: Any) -> tuple[str, int]:
        self.containers.pop(args[-1], None)
        return _OK

    def _ps(self, args: tuple[str, ...], _stdin: Any) -> tuple[str, int]:
        key, _, value = args[args.index("--filter") + 1].removeprefix("label=").partition("=")
        rows = [c for c in self.containers.values() if c["Labels"].get(key) == value]
        return json.dumps(rows), 0

    def _secret_create(self, args: tuple[str, ...], stdin: Any) -> tuple[str, int]:
        self.secrets[args[2]] = stdin
        return _OK

    def _secret_rm(self, args: tuple[str, ...], _stdin: Any) -> tuple[str, int]:
        self.secrets.pop(args[-1], None)
        return _OK

    def _pod_inspect(self, _args: Any, _stdin: Any) -> tuple[str, int]:
        return "infra-1\n", 0

    def _inspect(self, _args: Any, _stdin: Any) -> tuple[str, int]:
        networks = {"egress-net": {"IPAddress": "10.89.0.5"}}
        return json.dumps([{"NetworkSettings": {"Networks": networks}}]), 0

    def _info(self, _args: Any, _stdin: Any) -> tuple[str, int]:
        return "[memory pids cpu]", 0

    def ran(self, verb: str) -> list[tuple[str, ...]]:
        return [call for call in self.calls if call[0] == verb]


class FakeMcpRole:
    def __init__(self, failure: Exception | None = None) -> None:
        self.failure = failure
        self.launched: list[dict[str, Any]] = []
        self.torn_down: list[str] = []

    def launch(self, document: dict[str, Any]) -> str:
        self.launched.append(document)
        if self.failure is not None:
            raise self.failure
        return "127.0.0.1:18000"

    def teardown(self, document: dict[str, Any]) -> None:
        self.torn_down.append(document["mcp"]["instance_id"])


class Wire:
    """The agent's transport: the real routes, in process. ``down`` is a
    server that cannot be reached; ``forged`` replaces or rewrites the next
    answer of a route, as a compromised server would. ``/gw/hosts/`` is
    mapped to ``/umrs/hosts/`` as the edge does."""

    def __init__(self, site: WorkSite) -> None:
        self.site = site
        self.down: bool | set[str] = False
        self.sent: list[tuple[str, dict[str, str], bytes]] = []
        self.answers: list[bytes] = []
        self.forged: dict[str, Any] = {}

    def routes(self) -> list[str]:
        return [route for route, _headers, _body in self.sent]

    def request(self, method: str, path: str, headers: dict[str, str], body: bytes) -> Answer:
        route = path.rsplit("/", 1)[1]
        assert path in (f"/gw/hosts/{route}", f"/umrs/hosts/{route}")
        self.sent.append((route, dict(headers), body))
        if self.down is True or (self.down and route in self.down):
            raise Unreachable("network:ConnectionRefusedError")
        r = self.site.http.request(method, f"/umrs/hosts/{route}", content=body, headers=headers)
        answer = Answer(
            r.status_code,
            r.headers.get("x-platform-error-code", ""),
            r.headers.get("date", ""),
            r.content,
        )
        forge = self.forged.pop(route, None)
        answer = forge(answer) if forge else answer
        self.answers.append(answer.body)
        return answer


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Rig:
    """One site, one enrolled agent host, its agent and its fake podman."""

    def __init__(self, tmp_path: Path, **settings: Any) -> None:
        self.tmp = tmp_path
        self.site = WorkSite()
        self.wire = Wire(self.site)
        self.podman = FakePodman()
        self.clock = Clock()
        self.restarts = 0
        self.config = AgentConfig(
            server_url="https://umrs.example",
            site=VENUE,
            host_id=HOST,
            key_file=tmp_path / "host.key",
            allowed_images=IMAGES,
            session_dir=tmp_path / "sessions",
            capacity={"cpus": 8, "memory_gb": 32, "max_sessions": 4},
            **settings,
        )
        self.enrollment = issue_enrollment(self.site.keys, HOST).token
        token_file = tmp_path / "enroll.token"
        token_file.write_text(self.enrollment + "\n")
        cli.enroll(self.config, str(token_file), transport=self.wire)
        token_file.unlink()
        self.agent = self.new_agent()

    def new_agent(self, wall: Any = None, mcp_role: Any = None) -> Agent:
        """A started agent process: nothing in memory from an earlier one.

        Its wall clock is some seconds on: a restart takes time, and the
        ticks of a test send several heartbeats within one real second."""
        self.restarts += 1
        later = self.restarts * 8
        wall = wall or (lambda: time.time() + later)
        api = HostApi(
            site=VENUE,
            host_id=HOST,
            private_key=load_private_key(self.config.key_file),
            transport=self.wire,
            wall=wall,
        )
        boxes = Sandboxes(HOST, podman=self.podman, session_root=self.config.session_dir)
        self.agent = Agent(
            self.config,
            api,
            boxes,
            mcp_role=mcp_role,
            clock=self.clock,
            rng=lambda: 1.0,
        )
        return self.agent

    def step(self, seconds: float = 0.0) -> None:
        self.clock.now += seconds
        self.agent.tick()

    def running(self, session_id: str = "sess-1") -> str:
        """Offer a sandbox and let the agent start it; the assignment id."""
        if self.site.registry.get(HOST) is None:
            self.step()  # the first heartbeat registers the host
        item = self.site.work.offer(HOST, sandbox(session_id), WORKER)
        self.step(5)
        assert self.state(item.assignment_id) == "running"
        return item.assignment_id

    def state(self, assignment_id: str) -> str:
        return self.site.work.get(assignment_id).state

    def end(self, assignment_id: str) -> str:
        return self.site.work.get(assignment_id).end_reason

    def lease_tokens(self) -> list[str]:
        """The lease token of every claim answer that held an assignment."""
        held = [json.loads(body).get("assignment") for body in self.wire.answers]
        return [a["lease"]["token"] for a in held if isinstance(a, dict)]


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")


@pytest.fixture()
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


# ── enroll, heartbeat, claim, start, report ─────────────────────────────────


def test_enroll_makes_a_private_key_file_and_the_first_tick_registers_the_host(rig):
    assert stat.S_IMODE(rig.config.key_file.stat().st_mode) == 0o600
    assert rig.site.registry.get(HOST) is None
    rig.step()
    host = rig.site.registry.get(HOST)
    assert (host.state, host.launch_mode) == ("active", "agent")
    assert host.capacity["max_sessions"] == 4
    assert rig.wire.routes()[:3] == ["enroll", "heartbeat", "claim"]


def test_an_enrollment_token_is_used_once(rig, tmp_path):
    again = tmp_path / "again.token"
    again.write_text(rig.enrollment)
    with pytest.raises(Exception, match="enroll.token_used") as refused:
        cli.enroll(rig.config, str(again), transport=rig.wire)
    assert rig.enrollment not in str(refused.value)


def test_a_claimed_sandbox_is_started_by_the_inline_launch_code_and_reported(rig):
    assignment_id = rig.running()
    labels = {LABEL_HOST: HOST, LABEL_ASSIGNMENT: assignment_id, LABEL_SESSION: "sess-1"}
    assert rig.podman.containers["worker-sess-1"]["Labels"] == labels
    (argv,) = [call for call in rig.podman.ran("run") if "worker-sess-1" in call]
    plain = tuple(a for a in argv if a != "--label" and not a.startswith("io.umrs.hostd."))
    assert (
        plain
        == worker_run_args(sandbox(), WORKER, controllers=frozenset({"memory", "pids", "cpu"})).argv
    )
    assert (
        "network",
        "create",
        "--internal",
        "--subnet",
        "172.18.52.0/24",
        "sess-sess-1",
    ) in rig.podman.calls


def test_running_sandboxes_are_reported_at_least_once_per_heartbeat_period(rig):
    rig.running()
    before = rig.wire.routes().count("report")
    for _ in range(6):
        rig.step(5)
    assert rig.wire.routes().count("report") - before == 2  # 30 s, one every 15 s


def _mcp_claim(rig: Rig) -> Any:
    rig.step()
    rig.site.registry.register(HOST, launch_mode="agent", roles=("session", "mcp"))
    cfg = McpInstanceConfig(
        instance_id="job-mcp-1",
        attempt_id="attempt-1",
        server_name="docs",
        image=WORKER.image,
    )
    return rig.site.work.offer_mcp(HOST, cfg, job_id=cfg.instance_id)


def test_an_mcp_claim_is_dispatched_to_the_mcp_role(rig):
    role = FakeMcpRole()
    rig.new_agent(mcp_role=role)
    offered = _mcp_claim(rig)

    rig.step(5)

    assert len(role.launched) == 1
    assert role.launched[0]["assignment_id"] == offered.assignment_id
    assert role.launched[0]["role"] == "mcp"
    assert role.launched[0]["mcp"]["instance_id"] == "job-mcp-1"
    assert rig.state(offered.assignment_id) == "running"
    assert not any(call[0] == "run" for call in rig.podman.calls)


def test_an_mcp_launch_failure_is_reported_and_not_retried_as_a_session(rig):
    role = FakeMcpRole(OfferRefused("image_not_allowed"))
    rig.new_agent(mcp_role=role)
    offered = _mcp_claim(rig)

    rig.step(5)

    assert rig.state(offered.assignment_id) == "ended"
    assert rig.end(offered.assignment_id) == "host: refused: image_not_allowed"
    assert len(role.launched) == 1
    assert not any(call[0] == "run" for call in rig.podman.calls)


def test_an_mcp_runtime_failure_is_reported_and_not_retried_as_a_session(rig):
    role = FakeMcpRole(RuntimeError("runtime unavailable"))
    rig.new_agent(mcp_role=role)
    offered = _mcp_claim(rig)

    rig.step(5)

    assert rig.state(offered.assignment_id) == "ended"
    assert rig.end(offered.assignment_id) == "host: mcp_launch_failed: RuntimeError"
    assert len(role.launched) == 1
    assert not any(call[0] == "run" for call in rig.podman.calls)


def test_an_mcp_stop_is_torn_down_through_the_mcp_role(rig):
    role = FakeMcpRole()
    rig.new_agent(mcp_role=role)
    offered = _mcp_claim(rig)
    rig.step(5)
    assert rig.site.work.request_stop("job-mcp-1", "test stop") is not None

    rig.step(5)

    assert role.torn_down == ["job-mcp-1"]
    assert offered.assignment_id not in rig.agent.tracked
    assert not any(call[0] == "run" for call in rig.podman.calls)


# ── no secret leaves the hand-over ──────────────────────────────────────────


def _files_under(root: Path) -> str:
    return "\n".join(p.read_text(errors="replace") for p in root.rglob("*") if p.is_file())


def _host_tokens(rig: Rig) -> list[str]:
    return [h[HOST_TOKEN_HEADER] for _r, h, _b in rig.wire.sent if HOST_TOKEN_HEADER in h]


def _leaks(secrets: list[str], sinks: tuple[str, ...]) -> list[str]:
    """Secrets, or the first 16 characters of one, found in a sink."""
    return [s[:16] for s in secrets for sink in sinks if s[:16] in sink]


def _busy_time(rig: Rig) -> None:
    """A start, a start podman refuses while quoting its input, a start that
    fails later, and a server that goes away."""
    rig.running()
    for session, subnet, failing in (("sess-2", 53, "secret create"), ("sess-3", 54, "pod create")):
        rig.podman.failing = {failing}
        rig.site.work.offer(HOST, sandbox(session, subnet=f"172.18.{subnet}.0/24"), WORKER)
        rig.step(5)
    rig.wire.down = True
    rig.step(30)


def test_no_secret_in_argv_logs_errors_repr_or_files(rig, caplog):
    key_line = rig.config.key_file.read_text().splitlines()[1]
    rig.config.key_file.unlink()  # every other file may be read below
    with caplog.at_level(logging.DEBUG):
        _busy_time(rig)
    leases = rig.lease_tokens()
    logged = "\n".join(record.getMessage() for record in caplog.records)
    argv = "\n".join(" ".join(call) for call in rig.podman.calls)
    sinks = (logged, argv, _files_under(rig.tmp), repr(rig.agent.tracked), repr(rig.agent._api))
    assert len(leases) == 3 and "provision_failed" in logged
    assert _leaks([*leases, rig.enrollment, key_line, *_host_tokens(rig)], sinks) == []
    # The one hand-over: the podman secret, written through stdin.
    assert rig.podman.stdin == leases and rig.podman.secrets == {"sess-sess-1-token": leases[0]}


def test_an_offer_does_not_show_its_token(rig):
    rig.running()
    from umrs.hosts.agent.guard import read_offer

    held = next(json.loads(b)["assignment"] for b in rig.wire.answers if b"lease" in b)
    assert held["lease"]["token"] not in repr(read_offer(held, IMAGES))


# ── one fresh token per call ────────────────────────────────────────────────


def _payload(token: str) -> dict[str, Any]:
    return json.loads(unb64url(token.split(".")[2]))


def _signed_for(route: str, token: str, body: bytes) -> bool:
    payload = _payload(token)
    return (payload["use"], payload["body"]) == (route, hashlib.sha256(body).hexdigest())


def _work_calls(rig: Rig) -> list[tuple[str, str, bytes]]:
    return [(r, h[HOST_TOKEN_HEADER], b) for r, h, b in rig.wire.sent if r != "enroll"]


def _outage(rig: Rig) -> None:
    rig.wire.down = True
    for _ in range(4):
        rig.step(60)  # retries of the same heartbeat
    rig.wire.down = False
    rig.step(60)


def test_every_call_has_its_own_token_for_its_route_and_body_also_a_retry(rig):
    rig.running()
    _outage(rig)
    calls = _work_calls(rig)
    assert len(calls) > 8
    assert {route for route, _token, _body in calls} == {"heartbeat", "claim", "report"}
    assert all(_signed_for(*call) for call in calls)
    tokens = _host_tokens(rig)
    nonces = {_payload(token)["nonce"] for token in tokens}
    assert len(set(tokens)) == len(tokens) == len(nonces)


# ── stop orders ─────────────────────────────────────────────────────────────


def test_a_stop_order_in_a_claim_answer_stops_the_sandbox_then_confirms(rig):
    assignment_id = rig.running()
    rig.site.work.request_stop("sess-1", "owner")
    rig.step(5)  # a claim is due, no report yet
    assert "worker-sess-1" not in rig.podman.containers and not rig.podman.secrets
    assert (rig.state(assignment_id), rig.end(assignment_id)) == ("ended", "stopped: owner")
    assert rig.wire.routes()[-2:] == ["claim", "ack-stop"]
    assert not rig.agent.tracked


def test_a_draining_host_learns_of_a_stop_from_its_report(rig):
    assignment_id = rig.running()
    rig.site.registry.drain(HOST, "maintenance")
    rig.site.work.request_stop("sess-1", "owner")
    rig.step(15)
    assert rig.wire.routes()[-3:] == ["claim", "report", "ack-stop"]
    assert (rig.state(assignment_id), rig.end(assignment_id)) == ("ended", "stopped: owner")
    assert "worker-sess-1" not in rig.podman.containers


def test_a_sandbox_that_cannot_be_torn_down_is_not_confirmed_until_it_is(rig):
    assignment_id = rig.running()
    rig.site.work.request_stop("sess-1", "owner")
    rig.podman.failing.add("rm")
    rig.step(5)
    assert rig.state(assignment_id) == "stopping" and "ack-stop" not in rig.wire.routes()
    rig.podman.failing.clear()
    rig.step(5)
    assert rig.state(assignment_id) == "ended"


def test_a_worker_that_exits_ends_its_assignment_with_the_reason(rig):
    assignment_id = rig.running()
    rig.podman.containers["worker-sess-1"].update(State="exited", ExitCode=3)
    rig.step(5)
    assert rig.end(assignment_id) == "host: exited(code=3)"
    assert not rig.podman.containers and not rig.agent.tracked


def test_a_start_that_fails_is_reported_and_leaves_nothing(rig):
    rig.step()
    rig.podman.failing.add("pod create")
    item = rig.site.work.offer(HOST, sandbox(), WORKER)
    rig.step(5)
    assert rig.end(item.assignment_id) == "host: provision_failed: egress-pod"
    assert not rig.podman.containers and not rig.podman.secrets


# ── a server that is away ───────────────────────────────────────────────────


def _run_for(rig: Rig, seconds: float) -> int:
    """Run the agent's own loop on the fake clock; how often it slept."""
    stop = threading.Event()
    until = rig.clock.now + seconds
    sleeps = 0

    def wait(pause: float) -> None:
        nonlocal sleeps
        sleeps += 1
        rig.clock.now += pause
        if rig.clock.now >= until:
            stop.set()

    rig.agent.run(stop, wait)
    return sleeps


def test_an_unreachable_server_is_retried_with_backoff_and_sandboxes_keep_running(rig, monkeypatch):
    assignment_id = rig.running()
    monkeypatch.setattr(rig.agent, "shutdown", lambda: None)
    rig.wire.down = True
    sent, removals = len(rig.wire.sent), len(rig.podman.ran("rm"))
    sleeps = _run_for(rig, 600)
    tries = len(rig.wire.sent) - sent
    assert 10 <= tries <= 16  # 1, 2, 4 … 60 s: not one per tick
    assert sleeps <= 600 / 0.2 and sleeps < 400  # and never a busy loop
    assert "worker-sess-1" in rig.podman.containers
    assert len(rig.podman.ran("rm")) == removals
    rig.site.work.request_stop("sess-1", "owner")
    rig.wire.down = False
    _run_for(rig, 120)
    assert (rig.state(assignment_id), rig.end(assignment_id)) == ("ended", "stopped: owner")


def test_a_report_that_could_not_be_sent_is_sent_when_the_server_is_back(rig):
    rig.step()
    rig.wire.down = {"report"}
    item = rig.site.work.offer(HOST, sandbox(), WORKER)
    rig.step(5)
    assert rig.state(item.assignment_id) == "claimed"
    assert "worker-sess-1" in rig.podman.containers
    rig.wire.down = False
    rig.step(60)
    assert rig.state(item.assignment_id) == "running"


def test_an_end_that_could_not_be_reported_is_reported_later(rig):
    assignment_id = rig.running()
    rig.podman.containers["worker-sess-1"]["State"] = "exited"
    rig.wire.down = {"report"}
    rig.step(5)
    assert rig.state(assignment_id) == "running" and not rig.podman.containers
    rig.wire.down = False
    rig.step(60)
    assert rig.end(assignment_id) == "host: exited(code=0)"


# ── the agent's own restart ─────────────────────────────────────────────────


def test_a_restarted_agent_finds_its_sandboxes_by_label_and_goes_on_reporting(rig):
    assignment_id = rig.running()
    rig.new_agent()
    assert not rig.agent.tracked
    rig.step(40)
    assert list(rig.agent.tracked) == [assignment_id]
    assert rig.wire.routes()[-1] == "report" and rig.state(assignment_id) == "running"
    assert "worker-sess-1" in rig.podman.containers
    rig.site.work.request_stop("sess-1", "owner")
    rig.step(15)
    assert rig.end(assignment_id) == "stopped: owner"


def test_a_restarted_agent_ends_a_sandbox_the_server_no_longer_knows(rig):
    assignment_id = rig.running()
    labels = {LABEL_HOST: HOST, LABEL_ASSIGNMENT: GHOST, LABEL_SESSION: "old"}
    rig.podman.containers["worker-old"] = {"Labels": labels, "State": "running", "ExitCode": 0}
    rig.podman.secrets["sess-old-token"] = "x"
    rig.new_agent()
    rig.step(40)
    assert list(rig.podman.containers) == ["worker-sess-1"]
    assert list(rig.agent.tracked) == [assignment_id] and "sess-old-token" not in rig.podman.secrets


def test_a_restarted_agent_ends_what_the_server_ended_meanwhile(rig):
    assignment_id = rig.running()
    rig.site.work.lose_host(HOST, "host_lost: host is down")
    rig.new_agent()
    rig.step(40)
    assert not rig.podman.containers and not rig.agent.tracked
    assert rig.end(assignment_id) == "host_lost: host is down"
    assert "ack-stop" not in rig.wire.routes()


def test_containers_of_another_host_or_without_labels_are_left_alone(rig):
    other = {LABEL_HOST: "hostd-9", LABEL_ASSIGNMENT: GHOST, LABEL_SESSION: "theirs"}
    rig.podman.containers["worker-theirs"] = {"Labels": other, "State": "running"}
    rig.podman.containers["database"] = {"Labels": {}, "State": "running"}
    rig.step()
    rig.step(40)
    assert set(rig.podman.containers) == {"worker-theirs", "database"}
    assert not rig.podman.ran("rm")


# ── draining, removed, told to end ──────────────────────────────────────────


def test_a_draining_host_claims_nothing_new_and_its_work_goes_on(rig):
    assignment_id = rig.running()
    waiting = rig.site.work.offer(HOST, sandbox("sess-2", subnet="172.18.53.0/24"), WORKER)
    rig.site.registry.drain(HOST, "maintenance")
    rig.step(5)  # the claim is refused 409 host_draining
    assert rig.agent.draining and rig.state(waiting.assignment_id) == "offered"
    claims = rig.wire.routes().count("claim")
    for _ in range(4):
        rig.step(5)
    assert rig.wire.routes().count("claim") == claims
    assert rig.state(assignment_id) == "running" and "worker-sess-1" in rig.podman.containers
    rig.site.registry.undrain(HOST)
    rig.step(30)  # the heartbeat says the drain is over
    assert not rig.agent.draining and rig.state(waiting.assignment_id) == "running"


@pytest.mark.parametrize("how", ["not_registered", "host_unenrolled"])
def test_a_host_the_server_no_longer_knows_stops_everything_and_exits_non_zero(rig, how):
    rig.running()
    if how == "not_registered":
        rig.wire.forged["claim"] = lambda _a: Answer(404, "hosts.not_registered")
    else:
        rig.site.keys.unenroll(HOST)
    assert _run_for(rig, 60) < 60
    assert rig.agent.removed and rig.agent.run(threading.Event()) == EXIT_REMOVED
    assert not rig.podman.containers and not rig.podman.secrets
    sent = len(rig.wire.sent)
    rig.step(600)
    assert len(rig.wire.sent) == sent


def test_a_removed_host_tears_down_its_mcp_instances(rig):
    role = FakeMcpRole()
    rig.new_agent(mcp_role=role)
    offered = _mcp_claim(rig)
    rig.step(5)
    rig.wire.forged["claim"] = lambda _a: Answer(404, "hosts.not_registered")

    assert _run_for(rig, 60) < 60

    assert role.torn_down == ["job-mcp-1"]
    assert offered.assignment_id not in rig.agent.tracked
    assert rig.agent.removed
    assert not any(call[0] == "run" for call in rig.podman.calls)


@pytest.mark.parametrize("stop_them", [False, True])
def test_told_to_end_it_claims_no_more_reports_and_stops_sandboxes_only_if_configured(
    tmp_path, stop_them
):
    rig = Rig(tmp_path, stop_sandboxes_on_exit=stop_them)
    assignment_id = rig.running()
    rig.site.work.offer(HOST, sandbox("sess-2", subnet="172.18.53.0/24"), WORKER)
    stop = threading.Event()
    stop.set()  # what SIGTERM does
    sent = len(rig.wire.sent)
    assert rig.agent.run(stop) == 0
    assert rig.wire.routes()[sent:] == ["report"]
    assert ("worker-sess-1" in rig.podman.containers) is not stop_them
    expected = ("ended", "host: agent_shutdown") if stop_them else ("running", "")
    assert (rig.state(assignment_id), rig.end(assignment_id)) == expected


def test_told_to_end_while_the_server_is_away_it_still_stops_what_it_must(tmp_path):
    rig = Rig(tmp_path, stop_sandboxes_on_exit=True)
    rig.running()
    rig.site.work.offer(HOST, sandbox("sess-2", subnet="172.18.53.0/24"), WORKER)
    rig.step(5)
    assert len(rig.podman.containers) == 2
    rig.wire.down = True
    stop = threading.Event()
    stop.set()
    sent = len(rig.wire.sent)
    assert rig.agent.run(stop) == 0
    assert not rig.podman.containers and not rig.podman.secrets
    assert len(rig.wire.sent) == sent + 1  # one try, no waiting on a dead server


def test_sigterm_sets_the_stop_event():
    import os
    import signal

    stop = threading.Event()
    old = [signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)]
    try:
        cli._on_signals(stop)
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.wait(5)
    finally:
        signal.signal(signal.SIGTERM, old[0])
        signal.signal(signal.SIGINT, old[1])


# ── a clock that is off ─────────────────────────────────────────────────────


@pytest.mark.parametrize("off,name", [(-1000, "host_token_expired"), (1000, "host_token_invalid")])
def test_a_wrong_clock_is_reported_clearly_and_retried_slowly(rig, caplog, off, name):
    rig.new_agent(wall=lambda: time.time() + off)
    with caplog.at_level(logging.ERROR):
        rig.step()
    assert name in caplog.text and "Check this host's clock" in caplog.text
    sent = len(rig.wire.sent)
    rig.step(SKEW_RETRY_SECONDS - 1)
    assert len(rig.wire.sent) == sent
    rig.step(1)
    assert len(rig.wire.sent) == sent + 1


def test_the_skew_is_named_when_the_answer_carries_a_date(rig, caplog):
    from email.utils import formatdate

    def dated(answer: Answer) -> Answer:
        return Answer(401, "hosts.host_token_expired", formatdate(time.time() + 500, usegmt=True))

    rig.wire.forged["heartbeat"] = dated
    with caplog.at_level(logging.ERROR):
        rig.step()
    assert re.search(r"the server's clock is \+49[0-9] s from this host's", caplog.text)


def test_intervals_the_server_answers_cannot_make_the_agent_spin(rig):
    def hurried(answer: Answer) -> Answer:
        body = {**json.loads(answer.body), "poll_seconds": 0, "heartbeat_seconds": -1}
        return Answer(200, body=json.dumps(body).encode())

    rig.wire.forged = {"claim": hurried, "heartbeat": hurried}
    rig.step()
    sent = len(rig.wire.sent)
    assert _run_for(rig, 10) <= 60
    assert len(rig.wire.sent) - sent <= 14  # a claim a second, a heartbeat per 5 s
