"""D-47.1: venue scheduler lanes are isolated, supervised child processes."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import signal
import threading
import time
import uuid
from pathlib import Path

import pytest
from umrs.config import venues as venue_config
from umrs.config.venues import Venue
from umrs.server import venue_lane_supervisor as supervisor_module
from umrs.server.venue_lane_supervisor import VenueLaneSupervisor


class _LaneEntrypoint:
    """Picklable test lane factory; each child constructs its own lane."""

    def __init__(
        self, events, *, blocked: str = "", fail: str = "", ignore_sigterm: bool = False
    ) -> None:
        self.events = events
        self.blocked = blocked
        self.fail = fail
        self.ignore_sigterm = ignore_sigterm

    def __call__(self) -> None:
        if self.ignore_sigterm:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        venue = os.environ["UMRS_VENUE"]
        lane = _TestLane(venue, self.events)
        self.events.put(
            {
                "kind": "started",
                "venue": venue,
                "pid": os.getpid(),
                "site_file": os.environ["UMRS_SITE_CONFIG"],
                "venues_file": os.environ.get("UMRS_VENUES_FILE"),
                "lane_id": lane.instance_id,
            }
        )
        if self.fail == venue:
            raise RuntimeError(f"startup boom in {venue}")
        lane.claim(blocked=self.blocked == venue)


class _TestLane:
    def __init__(self, venue: str, events) -> None:
        self.venue = venue
        self.events = events
        self.instance_id = uuid.uuid4().hex

    def claim(self, *, blocked: bool) -> None:
        self.events.put(
            {
                "kind": "claim_blocked" if blocked else "claimed",
                "venue": self.venue,
                "pid": os.getpid(),
            }
        )
        # Keep the lane alive after either a blocked or successful claim.
        threading.Event().wait()


def _do_not_run() -> None:
    raise AssertionError("invalid configurations must not start a lane")


def _blocked_before_announcement(venue, site_file, entrypoint, connection) -> None:
    """A bootstrap that ignores termination and never reaches its lane."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    threading.Event().wait()


@pytest.fixture
def two_venues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in ("site-a", "site-b"):
        (tmp_path / f"{name}.yaml").write_text(f"name: {name}\n", encoding="utf-8")
    path = tmp_path / "venues.yaml"
    path.write_text(
        "version: 1\n"
        "venues:\n"
        "  site-a: {site_file: site-a.yaml}\n"
        "  site-b: {site_file: site-b.yaml}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(venue_config.VENUES_FILE_ENV, str(path))
    venue_config.read_venues.cache_clear()
    try:
        yield venue_config.read_venues(str(path))
    finally:
        venue_config.read_venues.cache_clear()


def _collect(events, count: int, timeout: float = 10.0) -> list[dict]:
    found = []
    deadline = time.monotonic() + timeout
    while len(found) < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            found.append(events.get(timeout=remaining))
        except queue.Empty:
            break
    return found


def _by_venue(events: list[dict], kind: str) -> dict[str, dict]:
    return {event["venue"]: event for event in events if event["kind"] == kind}


def _wait_until_failed(supervisor: VenueLaneSupervisor, venue: str) -> None:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        health = supervisor.health()[venue]
        if health.error and not health.alive and health.exit_code:
            return
        time.sleep(0.01)
    pytest.fail(f"{venue} did not report its child failure: {supervisor.health()}")


def _assert_rejoined(health) -> None:
    for lane in health.values():
        assert not lane.alive
        assert lane.exit_code is not None
        with pytest.raises(ProcessLookupError):
            os.kill(lane.pid, 0)


def test_two_venue_map_runs_independent_scheduler_lanes(two_venues) -> None:
    context = mp.get_context("spawn")
    events = context.Queue()
    supervisor = VenueLaneSupervisor(
        two_venues,
        _LaneEntrypoint(events, blocked="site-a"),
        startup_timeout=5.0,
        shutdown_timeout=2.0,
    )
    try:
        started_health = supervisor.start()
        assert set(started_health) == {"site-a", "site-b"}
        events_seen = _collect(events, 4)
        _assert_independent_lanes(events_seen, two_venues)
        _assert_blocked_lane_does_not_block_sibling(events_seen)
        assert supervisor.health()["site-b"].healthy
    finally:
        supervisor.shutdown()
    _assert_rejoined(supervisor.health())


def _assert_independent_lanes(events_seen: list[dict], two_venues) -> dict:
    started = _by_venue(events_seen, "started")
    assert set(started) == {"site-a", "site-b"}
    assert started["site-a"]["pid"] != started["site-b"]["pid"]
    assert started["site-a"]["lane_id"] != started["site-b"]["lane_id"]
    for name, event in started.items():
        assert event["site_file"] == two_venues[name].site_file
        assert event["venues_file"] is None
    return started


def _assert_blocked_lane_does_not_block_sibling(events_seen: list[dict]) -> None:
    claims = _by_venue(events_seen, "claimed")
    blocked = _by_venue(events_seen, "claim_blocked")
    assert set(claims) == {"site-b"}, events_seen
    assert set(blocked) == {"site-a"}, events_seen


def test_child_startup_failure_is_reported_and_isolated(two_venues) -> None:
    events = mp.get_context("spawn").Queue()
    supervisor = VenueLaneSupervisor(
        two_venues,
        _LaneEntrypoint(events, fail="site-a"),
        startup_timeout=5.0,
        shutdown_timeout=2.0,
    )
    try:
        supervisor.start()
        _wait_until_failed(supervisor, "site-a")
        failed = supervisor.health()["site-a"]
        assert failed.state == "failed"
        assert "startup boom in site-a" in failed.error
        assert failed.exit_code != 0

        events_seen = _collect(events, 3)
        assert set(_by_venue(events_seen, "claimed")) == {"site-b"}
        assert supervisor.health()["site-b"].healthy
    finally:
        supervisor.shutdown()
    _assert_rejoined(supervisor.health())


def test_invalid_or_empty_lane_configuration_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        VenueLaneSupervisor({}, _do_not_run)
    with pytest.raises(ValueError, match="does not match"):
        VenueLaneSupervisor({"site-a": Venue("site-b", "site-b.yaml", "Site B")}, _do_not_run)
    with pytest.raises(ValueError, match="site_file"):
        VenueLaneSupervisor({"site-a": Venue("site-a", "", "Site A")}, _do_not_run)
    with pytest.raises(ValueError, match="invalid venue"):
        VenueLaneSupervisor({"not a venue": Venue("not a venue", "site.yaml", "Site")}, _do_not_run)


def test_clean_shutdown_terminates_and_joins_every_child(two_venues) -> None:
    events = mp.get_context("spawn").Queue()
    supervisor = VenueLaneSupervisor(
        two_venues,
        _LaneEntrypoint(events),
        startup_timeout=5.0,
        shutdown_timeout=2.0,
    )
    try:
        supervisor.start()
        assert len(_collect(events, 4)) == 4
        assert all(lane.healthy for lane in supervisor.health().values())
        supervisor.shutdown()
        health = supervisor.health()
        assert all(lane.state == "stopped" for lane in health.values())
        _assert_rejoined(health)
        supervisor.shutdown()  # Shutdown is idempotent and cannot resurrect a lane.
    finally:
        supervisor.shutdown()


def test_startup_timeout_kills_and_reaps_a_child(two_venues, monkeypatch) -> None:
    monkeypatch.setattr(supervisor_module, "_child_main", _blocked_before_announcement)
    supervisor = VenueLaneSupervisor(
        two_venues,
        _do_not_run,
        startup_timeout=0.1,
        shutdown_timeout=0.1,
    )
    try:
        health = supervisor.start()
        assert all(lane.state == "failed" for lane in health.values())
        assert all("timed out" in lane.error for lane in health.values())
        # A very early timeout may terminate the bootstrap before its handler
        # is installed; either way it must be reaped before start() returns.
        assert all(lane.exit_code is not None for lane in health.values())
        _assert_rejoined(health)
    finally:
        supervisor.shutdown()


def test_pipe_setup_failure_isolated_from_the_next_venue(two_venues, monkeypatch) -> None:
    events = mp.get_context("spawn").Queue()
    supervisor = VenueLaneSupervisor(two_venues, _LaneEntrypoint(events), startup_timeout=5.0)
    real_pipe = supervisor._context.Pipe
    calls = 0

    def fail_first_pipe(*, duplex):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("pipe setup failed")
        return real_pipe(duplex=duplex)

    monkeypatch.setattr(supervisor._context, "Pipe", fail_first_pipe)
    try:
        health = supervisor.start()
        assert health["site-a"].state == "failed"
        assert "pipe setup failed" in health["site-a"].error
        assert health["site-b"].healthy
        assert _by_venue(_collect(events, 2), "claimed")["site-b"]
    finally:
        supervisor.shutdown()


def test_shutdown_kills_sigterm_resistant_children(two_venues) -> None:
    events = mp.get_context("spawn").Queue()
    supervisor = VenueLaneSupervisor(
        two_venues,
        _LaneEntrypoint(events, ignore_sigterm=True),
        startup_timeout=5.0,
        shutdown_timeout=0.1,
    )
    try:
        supervisor.start()
        assert len(_collect(events, 4)) == 4
        supervisor.shutdown()
        health = supervisor.health()
        assert all(lane.exit_code == -signal.SIGKILL for lane in health.values())
        _assert_rejoined(health)
    finally:
        supervisor.shutdown()
