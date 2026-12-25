"""The agent against the three gaps of the host routes (ADR-098 D-3).

A claim answer that was lost is handed out again; the agent claims only when
it owes no first report, so that hand-out never replaces the token of a
sandbox that runs; a claim answer's ``live`` lets it end what the server no
longer holds and report what it no longer has; and a heartbeat refused as
replayed after a fast restart is tried again. Each test fails on the code
before this change (named in its text).
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any

import pytest
from tests.test_hostd_agent import Rig
from tests.test_hosts_api import HOST
from tests.test_hosts_work import WORKER, sandbox
from umrs.hosts.agent.client import Answer, Unreachable

pytest.importorskip("cryptography")
pytest.importorskip("fastapi")

FLAG = "UMRS_HOST_AGENT_API_ENABLED"
OTHER_IMAGE = "registry.example/other@sha256:" + "b" * 64


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")


@pytest.fixture()
def rig(tmp_path) -> Rig:
    return Rig(tmp_path)


def _lost(seen: list[Answer]) -> Any:
    """The server answered; the answer never reached the host."""

    def drop(answer: Answer) -> Answer:
        seen.append(answer)
        raise Unreachable("network:TimeoutError")

    return drop


def _steps(rig: Rig, times: int, seconds: float) -> None:
    for _ in range(times):
        rig.step(seconds)


def _token_in(answer: Answer) -> str:
    return json.loads(answer.body)["assignment"]["lease"]["token"]


def _valid(rig: Rig, token: str) -> bool:
    lease = rig.site.broker.lease_by_plaintext_token(token)
    return lease is not None and bool(lease.is_valid)


# ── a lost claim answer ─────────────────────────────────────────────────────


def test_a_lost_claim_answer_is_handed_out_again_and_the_sandbox_starts(rig):
    """Before: the second claim answered nothing and the assignment ended
    ``start_timeout``."""
    rig.step()
    item = rig.site.work.offer(HOST, sandbox(), WORKER)
    lost: list[Answer] = []
    rig.wire.forged["claim"] = _lost(lost)
    rig.step(5)
    assert (rig.state(item.assignment_id), rig.agent.tracked) == ("claimed", {})
    assert rig.podman.ran("run") == []

    rig.step(5)  # after the backoff, the next claim
    assert rig.state(item.assignment_id) == "running"
    (given,) = rig.podman.stdin  # the one token the sandbox was given
    assert (_valid(rig, given), _valid(rig, _token_in(lost[0]))) == (True, False)
    assert len(rig.site.broker.list_leases()) == 1
    assert len(rig.site.work.live_on_host(HOST)) == 1


def test_the_agent_does_not_claim_while_a_first_report_is_owed(rig):
    """Before: it claimed in every round. With a server that hands a claimed
    assignment out again, that replaced the token of the running sandbox."""
    rig.step()
    item = rig.site.work.offer(HOST, sandbox(), WORKER)
    rig.wire.down = {"report"}
    rig.step(5)
    assert rig.state(item.assignment_id) == "claimed"
    assert "worker-sess-1" in rig.podman.containers
    claims = rig.wire.routes().count("claim")
    _steps(rig, 4, 60)
    assert rig.wire.routes().count("claim") == claims
    (given,) = rig.podman.stdin
    assert _valid(rig, given)

    rig.wire.down = False
    rig.step(60)
    assert (rig.state(item.assignment_id), _valid(rig, given)) == ("running", True)
    assert len(rig.podman.stdin) == 1  # started once
    rig.step(5)
    assert rig.wire.routes().count("claim") == claims + 1  # and claims again


def test_a_refused_assignment_is_not_fetched_again_before_it_is_reported(rig):
    rig.step()
    item = rig.site.work.offer(HOST, sandbox(), replace(WORKER, image=OTHER_IMAGE))
    rig.wire.down = {"report"}
    rig.step(5)
    claims = rig.wire.routes().count("claim")
    rig.step(60)
    assert rig.wire.routes().count("claim") == claims
    rig.wire.down = False
    rig.step(60)
    assert rig.end(item.assignment_id) == "host: refused: image_not_allowed"


# ── what the server holds ───────────────────────────────────────────────────


def test_an_assignment_the_host_has_no_sandbox_for_is_reported_ended(rig, caplog):
    """Before: it stayed ``running`` on the server while the host heartbeat."""
    assignment_id = rig.running()
    rig.podman.containers.clear()  # the host was rebooted: no container, no label
    rig.new_agent()
    with caplog.at_level(logging.WARNING):
        rig.step(5)
    assert (rig.state(assignment_id), rig.end(assignment_id)) == (
        "ended",
        "host: sandbox_missing",
    )
    assert "held by the server, no sandbox here" in caplog.text
    assert not rig.agent.tracked


def test_a_sandbox_the_server_no_longer_holds_is_torn_down_at_the_next_claim(rig):
    """Before: only at its next report, up to half a heartbeat period later."""
    assignment_id = rig.running()
    row = rig.site.work._backend._rows[assignment_id]
    row.state, row.end_reason = "ended", "report_timeout"
    reports = rig.wire.routes().count("report")
    rig.step(5)  # a claim is due, no report
    assert rig.wire.routes().count("report") == reports
    assert "worker-sess-1" not in rig.podman.containers and not rig.podman.secrets
    assert not rig.agent.tracked and "ack-stop" not in rig.wire.routes()


@pytest.mark.parametrize("live", [None, "all", ["not-an-id"], [7], {"asg": 1}])
def test_an_answer_without_a_readable_list_concludes_nothing(rig, live):
    assignment_id = rig.running()

    def forged(answer: Answer) -> Answer:
        body = json.loads(answer.body)
        body.pop("live")
        if live is not None:
            body["live"] = live
        return Answer(200, "", answer.date, json.dumps(body).encode())

    rig.wire.forged["claim"] = forged
    rig.step(5)
    assert "worker-sess-1" in rig.podman.containers
    assert rig.state(assignment_id) == "running" and len(rig.agent.tracked) == 1


def test_the_one_just_handed_out_and_a_stop_order_are_not_taken_for_missing(rig):
    first = rig.running("sess-1")
    rig.site.work.request_stop("sess-1", "owner")
    second = rig.site.work.offer(HOST, sandbox("sess-2", subnet="172.18.53.0/24"), WORKER)
    rig.step(5)
    assert rig.end(first) == "stopped: owner"
    assert rig.state(second.assignment_id) == "running"


# ── a heartbeat within the second of the last one ───────────────────────────


def test_a_fast_restart_is_refused_one_heartbeat_and_tries_again(rig, caplog):
    """The server takes a heartbeat token only when it is newer, by its
    second, than the last one spent. The rule stays; the agent's retry was
    not tested."""
    assignment_id = rig.running()
    last = rig.agent._api._last_beat
    now = [float(last)]
    rig.new_agent(wall=lambda: now[0])  # restarted within that second
    with caplog.at_level(logging.WARNING):
        rig.step()
    assert rig.wire.routes()[-1] == "heartbeat"
    assert "http_401:hosts.host_token_replayed" in caplog.text
    assert (rig.agent.removed, list(rig.podman.containers)) == (False, ["worker-sess-1"])

    sent = len(rig.wire.sent)
    rig.step(0.5)  # backing off: nothing is sent
    assert len(rig.wire.sent) == sent
    now[0] = last + 1.0
    rig.step(1)
    assert (rig.wire.routes()[sent], rig.wire.routes()[-1]) == ("heartbeat", "report")
    assert rig.site.registry.get(HOST).state == "active"
    assert (rig.state(assignment_id), len(rig.agent.tracked)) == ("running", 1)
