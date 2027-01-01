"""Process-isolated scheduler lanes for the versioned venues map (D-47.1).

The supervisor owns no scheduler itself.  It starts one spawned process per
venue, injects that venue's name and site file, and calls the supplied lane
entrypoint.  Spawning (rather than forking) keeps site configuration, scheduler
singletons, and janitor state from being inherited from the parent or shared
between lanes.  The production launcher is deliberately not wired up here.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from umrs.config import venues as venue_config
from umrs.config.venues import VENUES_FILE_ENV, Venue

LaneEntrypoint = Callable[[], None]


@dataclass(frozen=True)
class LaneHealth:
    """A non-blocking snapshot of one child lane."""

    venue: str
    pid: int | None
    state: str
    alive: bool
    exit_code: int | None
    error: str | None = None

    @property
    def healthy(self) -> bool:
        return self.state == "running" and self.alive and self.error is None


@dataclass
class _Lane:
    venue: str
    site_file: str
    process: Any = None
    connection: Any = None
    announced: bool = False
    stop_requested: bool = False
    error: str | None = None


def _child_main(
    venue: str,
    site_file: str,
    entrypoint: LaneEntrypoint,
    connection: Any,
) -> None:
    """Set one lane's environment before constructing any of its runtime."""
    try:
        os.environ["UMRS_VENUE"] = venue
        os.environ["UMRS_SITE_CONFIG"] = site_file
        # A child must not rediscover or start its sibling venues.
        os.environ.pop(VENUES_FILE_ENV, None)
        connection.send(("running", None))
        entrypoint()
    except Exception as exc:
        try:
            connection.send(("failed", f"{type(exc).__name__}: {exc}"))
        except (EOFError, OSError):
            # Preserve the lane exception when the parent has already gone.
            pass
        raise
    finally:
        connection.close()


def _validate_venues(venues: Mapping[str, Venue]) -> tuple[tuple[str, str], ...]:
    if not isinstance(venues, Mapping) or not venues:
        raise ValueError("at least one venue lane is required")
    specs: list[tuple[str, str]] = []
    for key, venue in venues.items():
        _validate_venue(key, venue)
        specs.append((key, venue.site_file))
    return tuple(specs)


def _validate_venue(key: str, venue: Venue) -> None:
    if not isinstance(venue, Venue) or key != venue.name:
        raise ValueError(f"lane {key!r} does not match its Venue")
    if not isinstance(key, str) or not venue_config._NAME.fullmatch(key):
        raise ValueError(f"invalid venue lane name: {key!r}")
    if not isinstance(venue.site_file, str) or not venue.site_file.strip():
        raise ValueError(f"lane {key!r} needs a site_file")


def _drain(lane: _Lane) -> None:
    """Apply all pending child notifications without waiting on a sibling."""
    connection = lane.connection
    if connection is None:
        return
    try:
        while connection.poll():
            try:
                kind, detail = connection.recv()
            except EOFError:
                return
            if kind == "running":
                lane.announced = True
            elif kind == "failed":
                lane.error = detail
    except (OSError, ValueError) as exc:
        lane.error = f"health channel failed: {exc}"


def _snapshot(lane: _Lane) -> LaneHealth:
    process = lane.process
    alive = process is not None and process.is_alive()
    if process is not None and not alive:
        # A failure can be queued just after the startup handshake; once the
        # child has exited, drain its final diagnostic before taking the snapshot.
        _drain(lane)
    pid = process.pid if process is not None else None
    exit_code = process.exitcode if process is not None else None
    state = _lane_state(lane, alive=alive, exit_code=exit_code)
    return LaneHealth(lane.venue, pid, state, alive, exit_code, lane.error)


def _lane_state(lane: _Lane, *, alive: bool, exit_code: int | None) -> str:
    if lane.error is not None:
        return "failed"
    if alive:
        return "running" if lane.announced else "starting"
    if lane.stop_requested:
        return "stopped"
    if lane.process is None:
        return "failed"
    if exit_code is None:
        return "starting"
    return "stopped" if exit_code == 0 else "failed"


class VenueLaneSupervisor:
    """Own one injectable lane process for every entry in a venues map."""

    def __init__(
        self,
        venues: Mapping[str, Venue],
        lane_entrypoint: LaneEntrypoint,
        *,
        startup_timeout: float = 10.0,
        shutdown_timeout: float = 5.0,
    ) -> None:
        if not callable(lane_entrypoint):
            raise TypeError("lane_entrypoint must be callable")
        if startup_timeout <= 0 or shutdown_timeout <= 0:
            raise ValueError("lane timeouts must be positive")
        self._specs = _validate_venues(venues)
        self._entrypoint = lane_entrypoint
        self._startup_timeout = startup_timeout
        self._shutdown_timeout = shutdown_timeout
        self._context = mp.get_context("spawn")
        self._lanes: dict[str, _Lane] = {}
        self._started = False

    def start(self) -> dict[str, LaneHealth]:
        """Start every lane; one spawn or startup failure does not stop others."""
        if self._started:
            raise RuntimeError("venue lanes have already been started")
        self._started = True
        for venue, site_file in self._specs:
            lane = self._spawn(venue, site_file)
            self._lanes[venue] = lane
        self._await_startup()
        return self.health()

    def health(self) -> dict[str, LaneHealth]:
        """Return current child state and the latest child exception, if any."""
        for lane in self._lanes.values():
            _drain(lane)
        return {name: _snapshot(lane) for name, lane in self._lanes.items()}

    def shutdown(self, timeout: float | None = None) -> None:
        """Terminate all lanes, kill stragglers, and join every child."""
        grace = self._shutdown_timeout if timeout is None else timeout
        if grace <= 0:
            raise ValueError("shutdown timeout must be positive")
        self.health()
        lanes = list(self._lanes.values())
        self._request_stop(lanes)
        self._join_until(lanes, time.monotonic() + grace)
        self._kill_and_reap(lanes, grace)
        self._close_connections(lanes)
        orphaned = [name for name, lane in self._lanes.items() if self._is_alive(lane)]
        if orphaned:
            raise TimeoutError(f"venue lanes did not exit: {', '.join(orphaned)}")

    def _request_stop(self, lanes: list[_Lane]) -> None:
        for lane in lanes:
            lane.stop_requested = True
            self._signal(lane, force=False)

    def _kill_and_reap(self, lanes: list[_Lane], grace: float) -> None:
        for lane in lanes:
            if self._is_alive(lane):
                self._signal(lane, force=True)
        self._join_until(lanes, time.monotonic() + grace)

    @staticmethod
    def _close_connections(lanes: list[_Lane]) -> None:
        for lane in lanes:
            if lane.connection is not None:
                VenueLaneSupervisor._close_handle(lane.connection)
                lane.connection = None

    def _spawn(self, venue: str, site_file: str) -> _Lane:
        parent = child = process = None
        try:
            parent, child = self._context.Pipe(duplex=False)
            process = self._context.Process(
                target=_child_main,
                args=(venue, site_file, self._entrypoint, child),
                name=f"umrs-venue-{venue}",
            )
            process.start()
        except Exception as exc:  # noqa: BLE001 - isolate every spawn failure
            self._close_handle(parent)
            self._close_handle(child)
            if process is not None:
                self._reap_failed_spawn(process)
            return _Lane(
                venue,
                site_file,
                process=process
                if process is not None and process.pid is not None
                else None,
                error=f"process startup failed: {type(exc).__name__}: {exc}",
            )
        child.close()
        return _Lane(venue, site_file, process=process, connection=parent)

    @staticmethod
    def _close_handle(handle: Any) -> None:
        if handle is not None:
            try:
                handle.close()
            except (OSError, ValueError):
                pass

    @staticmethod
    def _reap_failed_spawn(process: Any) -> None:
        if process.pid is None:
            return
        try:
            if process.is_alive():
                process.kill()
            process.join(timeout=1.0)
        except (OSError, ValueError, AssertionError):
            # The original spawn exception is the useful health diagnostic.
            pass

    def _await_startup(self) -> None:
        for lane in self._lanes.values():
            if lane.process is None or lane.connection is None:
                continue
            deadline = time.monotonic() + self._startup_timeout
            remaining = max(0.0, deadline - time.monotonic())
            if lane.connection.poll(remaining):
                _drain(lane)
            self._check_startup(lane, deadline)

    def _check_startup(self, lane: _Lane, deadline: float) -> None:
        if lane.announced or lane.error is not None:
            return
        process = lane.process
        if not process.is_alive():
            lane.error = f"lane exited during startup (exit code {process.exitcode})"
        elif time.monotonic() >= deadline:
            lane.error = "lane startup timed out"
            self._signal(lane, force=False)
            self._join_until([lane], time.monotonic() + self._shutdown_timeout)
            self._kill_and_reap([lane], self._shutdown_timeout)
            self._close_handle(lane.connection)
            lane.connection = None

    @staticmethod
    def _signal(lane: _Lane, *, force: bool) -> None:
        process = lane.process
        if process is None:
            return
        try:
            if process.is_alive():
                process.kill() if force else process.terminate()
        except ProcessLookupError:
            pass
        except OSError as exc:
            lane.error = f"could not stop lane: {exc}"

    @staticmethod
    def _join_until(lanes: list[_Lane], deadline: float) -> None:
        for lane in lanes:
            if lane.process is not None:
                try:
                    lane.process.join(max(0.0, deadline - time.monotonic()))
                except (OSError, ValueError, AssertionError) as exc:
                    lane.error = f"could not join lane: {exc}"

    @staticmethod
    def _is_alive(lane: _Lane) -> bool:
        return lane.process is not None and lane.process.is_alive()


__all__ = ["LaneEntrypoint", "LaneHealth", "VenueLaneSupervisor"]
