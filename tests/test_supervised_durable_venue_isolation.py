"""Process-level proof that a held supervised venue cannot block its peer."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import queue
import time

import pytest
from tests.venue_lane_process_support import ClaimLaneEntrypoint
from umrs.config.venues import Venue
from umrs.server.venue_lane_supervisor import VenueLaneSupervisor


def _venues() -> dict[str, Venue]:
    return {name: Venue(name, f"{name}.yaml", name, f"/{name}") for name in ("site-a", "site-b")}


def _wait_for_new_event(events, event: str, venue: str, seen: list[dict], timeout=10.0):
    """Match only events received after this wait starts, never buffered history."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"timed out waiting for {venue} {event}; events={seen!r}")
        with contextlib.suppress(queue.Empty):
            item = events.get(timeout=min(0.1, remaining))
            seen.append(item)
            if item["event"] == event and item["venue"] == venue:
                return item


def _assert_lane_environment(event, venues: dict[str, Venue]) -> None:
    venue = event["venue"]
    assert event["env_venue"] == venue
    assert event["site_config"] == venues[venue].site_file
    assert event["venues_file"] is None
    assert event["disable_runtime"] is None


def _assert_reaped(health) -> None:
    assert all(not lane.alive and lane.exit_code == 0 for lane in health.values())
    child_pids = {lane.pid for lane in health.values()}
    assert not any(child.pid in child_pids for child in mp.active_children())


def _assert_no_claimed(seen, venue: str | None = None) -> None:
    assert not any(
        item["event"] == "claimed" and (venue is None or item["venue"] == venue) for item in seen
    )


def _assert_held_peer_claim(events, claim_gates, venues, seen) -> None:
    blocked = _wait_for_new_event(events, "claim-entered", "site-a", seen)
    _assert_lane_environment(blocked, venues)
    assert not claim_gates["site-a"].is_set()
    _assert_no_claimed(seen)

    # No site-b claimed event can exist before this gate opens. The wait also
    # ignores prior history, so an early buffered event cannot pass.
    claim_gates["site-b"].set()
    peer = _wait_for_new_event(events, "claimed", "site-b", seen)
    assert peer["claim_gate_open"], "a pre-release buffered claim satisfied the proof"
    _assert_lane_environment(peer, venues)
    assert peer["pid"] != blocked["pid"]
    assert os.getpid() not in {blocked["pid"], peer["pid"]}
    assert not claim_gates["site-a"].is_set()
    _assert_no_claimed(seen, "site-a")

    claim_gates["site-a"].set()
    released = _wait_for_new_event(events, "claimed", "site-a", seen)
    assert released["claim_gate_open"], "site-a claimed before its release"
    _assert_lane_environment(released, venues)


def test_peer_claims_only_after_blocked_lane_is_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer's first claim is gated on observing site-a's held claim."""
    monkeypatch.setenv("UMRS_DISABLE_DURABLE_RUNTIME", "1")
    monkeypatch.setenv("UMRS_VENUES_FILE", "inherited-venues.yaml")
    context = mp.get_context("spawn")
    events = context.Queue()
    claim_gates = {name: context.Event() for name in ("site-a", "site-b")}
    venues = _venues()
    supervisor = VenueLaneSupervisor(
        venues,
        ClaimLaneEntrypoint(events, claim_gates),
        startup_timeout=15.0,
        shutdown_timeout=5.0,
    )
    seen: list[dict] = []

    try:
        health = supervisor.start()
        assert all(lane.healthy for lane in health.values())
        _assert_held_peer_claim(events, claim_gates, venues, seen)
        supervisor.shutdown()
        _assert_reaped(supervisor.health())
    finally:
        # Failure paths unblock synchronous claims before termination and join.
        for gate in claim_gates.values():
            gate.set()
        try:
            supervisor.shutdown()
        finally:
            events.close()
            events.join_thread()
