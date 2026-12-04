"""Bounded serving windows (ADR-122 amendment, 2026-12-04).

A site that bills per GPU hour caps how long a non-admin's endpoint
serves. Four flat ``scheduler`` keys turn it on; all
default to 0 = off, so other sites are unchanged:

* ``serve_default_sec``: the window when the request names none;
* ``serve_max_sec``: the ceiling (0 = no window at all);
* ``serve_load_margin_sec``: Slurm walltime beyond the ceiling, for loading;
* ``serve_min_sec``: a shorter request is raised to this.

A capped endpoint is a *hard-deadline* row: its clock starts at its first
READY (queue and load time are not the user's window), the janitor never
renews it, and ``POST /umrs/endpoints/{job_id}/extend`` moves its deadline
up to the ceiling and no further. Its Slurm job asks for ``ceiling + load
margin`` (never more than the site's ``time_limit``) and no ``--time-min``.
Admins are not capped.

A window the caller names (``serve_sec``, ``r4 endpoint up --for``) is
honoured on every site (2026-12-04, maintainer: option 1): on a site
without ``serve_max_sec``, and for an admin on a capped site, it becomes a
hard-deadline row whose ceiling is the site's Slurm ``time_limit`` (30 days
when the site sets none). A request that names no window keeps the site's
behaviour: capped sites give the default window, other sites the old TTL.

Run-started endpoints (per-step endpoint policy, 2026-12-05) always get a
finite window (:func:`run_endpoint_serve`): the step's ``serve`` or the
trigger's ``--serve-for``, else ``run_endpoint_default_sec``, else
``serve_default_sec``, else :data:`RUN_ENDPOINT_FALLBACK_SEC`, clamped to
:func:`run_endpoint_ceiling_sec`. Their Slurm walltime is the window plus
``run_endpoint_extend_headroom_sec`` (:func:`cap_run_window`), never the
site ceiling, so an extend cannot pass the job's walltime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any

SERVE_SEC_KEY = "serve_sec"
SERVE_CEILING_SEC_KEY = "serve_ceiling_sec"
SERVE_CEILING_AT_KEY = "serve_ceiling_at"
HARD_DEADLINE_KEY = "hard_deadline"

#: ``ProvisionRequest.ttl_sec``'s default: a client that sent it said nothing.
DEFAULT_TTL_SEC = 3600


class ServeWindowTooLong(ValueError):
    """The requested window is above the site's ceiling."""

    def __init__(self, window_sec: int, ceiling_sec: int) -> None:
        self.window_sec = window_sec
        self.ceiling_sec = ceiling_sec
        super().__init__(
            f"serving window {window_sec} s is above this site's ceiling of "
            f"{ceiling_sec} s; ask for at most {ceiling_sec} s (--for), and "
            "extend later with 'r4 endpoint extend' up to the same ceiling"
        )


class ServeExtendRefused(ValueError):
    """An extend this row cannot take (the route answers 409)."""


@dataclass(frozen=True)
class ServeWindow:
    """The window one capped provision gets."""

    serve_sec: int
    ceiling_sec: int
    load_margin_sec: int

    @property
    def time_limit_sec(self) -> int:
        """The Slurm walltime the job asks for (the site limit still caps it)."""
        return self.ceiling_sec + self.load_margin_sec

    def metadata(self) -> dict[str, Any]:
        return {
            SERVE_SEC_KEY: self.serve_sec,
            SERVE_CEILING_SEC_KEY: self.ceiling_sec,
            HARD_DEADLINE_KEY: True,
        }


def _sec(sched: Any, name: str) -> int:
    try:
        return max(0, int(getattr(sched, name, 0) or 0))
    except (TypeError, ValueError):
        return 0


def requested_window(serve_sec: int | None, ttl_sec: int, default_sec: int) -> int:
    """``serve_sec``, else a ``ttl_sec`` the caller chose, else the default.

    ``ttl_sec`` 0 ("never expire") and 3600 (the field default) say nothing
    about a window, so both take the site default.
    """
    if serve_sec is not None:
        return int(serve_sec)
    if ttl_sec not in (0, DEFAULT_TTL_SEC):
        return int(ttl_sec)
    return default_sec


def serve_ceiling_sec(sched: Any) -> int:
    """The site's serving ceiling in seconds; 0 = the site caps nothing."""
    return _sec(sched, "serve_max_sec")


def resolve_window(
    sched: Any, *, serve_sec: int | None, ttl_sec: int, is_admin: bool
) -> ServeWindow | None:
    """The window of a provision, or None when none applies (an admin or a
    site without ``serve_max_sec``, and the request names no window).
    Raises :class:`ServeWindowTooLong`.

    A site that sets the ceiling but leaves ``serve_default_sec`` at 0 gets
    the ceiling as its default (not a window that ends at READY), and a
    ``serve_min_sec`` above the ceiling raises a window to the ceiling only.
    """
    ceiling = serve_ceiling_sec(sched)
    if is_admin or ceiling <= 0:
        return _chosen_window(sched, serve_sec)
    default = min(_sec(sched, "serve_default_sec") or ceiling, ceiling)
    window = requested_window(serve_sec, ttl_sec, default)
    if window > ceiling:
        raise ServeWindowTooLong(window, ceiling)
    return ServeWindow(
        serve_sec=max(window, min(_sec(sched, "serve_min_sec"), ceiling)),
        ceiling_sec=ceiling,
        load_margin_sec=_sec(sched, "serve_load_margin_sec"),
    )


#: Ceiling of a caller-named window on a site whose Slurm ``time_limit`` is
#: unlimited or unset: the request field's own bound (30 days).
CHOSEN_WINDOW_FALLBACK_SEC = 30 * 24 * 3600


def _site_time_limit_sec(sched: Any) -> int:
    """The site's Slurm ``time_limit`` in seconds, else the 30-day fallback."""
    from .endpoint_relay import parse_slurm_duration  # it imports the registry

    site_sec = parse_slurm_duration(str(getattr(sched, "time_limit", "") or ""))
    return int(site_sec) if site_sec else CHOSEN_WINDOW_FALLBACK_SEC


def _chosen_window(sched: Any, serve_sec: int | None) -> ServeWindow | None:
    """A window the caller named where the site caps nothing (or for an
    admin): bounded by the site's walltime only, no load margin."""
    if serve_sec is None:
        return None
    ceiling = _site_time_limit_sec(sched)
    if int(serve_sec) > ceiling:
        raise ServeWindowTooLong(int(serve_sec), ceiling)
    return ServeWindow(serve_sec=int(serve_sec), ceiling_sec=ceiling, load_margin_sec=0)


# ── run-started endpoints (per-step endpoint policy) ──────────────────────

#: The window of a run-started endpoint when neither the step, the trigger
#: nor the site names one: never "no expiry" (an ensure used to ask for
#: ``ttl_sec=0``, which lived until the job's walltime).
RUN_ENDPOINT_FALLBACK_SEC = 4 * 3600

#: ``scheduler.run_endpoint_extend_headroom_sec`` when the site sets none.
RUN_ENDPOINT_HEADROOM_DEFAULT_SEC = 3600


def run_endpoint_ceiling_sec(sched: Any) -> int:
    """The longest window a run-started endpoint gets here: the site's
    serving ceiling (else its Slurm ``time_limit``, else 30 days), lowered
    to ``scheduler.run_endpoint_max_sec`` when the site sets one."""
    ceiling = serve_ceiling_sec(sched) or _site_time_limit_sec(sched)
    run_max = _sec(sched, "run_endpoint_max_sec")
    return min(ceiling, run_max) if run_max else ceiling


def run_endpoint_default_sec(sched: Any) -> int:
    """The window a run-started endpoint gets when nothing names one."""
    return (
        _sec(sched, "run_endpoint_default_sec")
        or _sec(sched, "serve_default_sec")
        or RUN_ENDPOINT_FALLBACK_SEC
    )


def run_endpoint_serve(serve_sec: int | None, sched: Any) -> tuple[int, str]:
    """``(window, note)`` of a run-started endpoint: *serve_sec* (the step's
    ``serve`` or the trigger's override), else the site default, clamped to
    :func:`run_endpoint_ceiling_sec` with a note (authors cannot know a
    site's ceiling; an explicit ``--serve-for`` above it is refused at
    trigger instead)."""
    wanted = int(serve_sec) if serve_sec else run_endpoint_default_sec(sched)
    ceiling = run_endpoint_ceiling_sec(sched)
    if wanted <= ceiling:
        return wanted, ""
    return ceiling, f"serve clamped to {ceiling}s (site ceiling)"


def cap_run_window(window: ServeWindow | None, sched: Any) -> ServeWindow | None:
    """A run-started endpoint's window with its ceiling (so its Slurm
    walltime and its extend limit) at ``serve + headroom``, never above the
    site's own ceiling."""
    if window is None:
        return None
    name = "run_endpoint_extend_headroom_sec"
    room = (
        _sec(sched, name) if hasattr(sched, name) else RUN_ENDPOINT_HEADROOM_DEFAULT_SEC
    )
    return replace(window, ceiling_sec=min(window.ceiling_sec, window.serve_sec + room))


def _hms(total_sec: int) -> str:
    hours, rest = divmod(int(total_sec), 3600)
    return f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"


def slurm_time_values(sched: Any, time_limit_sec: int | None) -> tuple[str, str]:
    """``(--time, --time-min)`` values of one submit ("" = not sent).

    A hard-deadline job asks for ``time_limit_sec`` capped by the site's
    ``time_limit``, and never for ``--time-min`` (a shortened start would eat
    the paid window). Any other job keeps the site's two values.
    """
    from .endpoint_relay import parse_slurm_duration  # it imports the registry

    site_time = str(getattr(sched, "time_limit", "") or "")
    if not time_limit_sec:
        return site_time, str(getattr(sched, "time_min", "") or "")
    site_sec = parse_slurm_duration(site_time)
    total = int(time_limit_sec)
    return _hms(total if site_sec is None else min(site_sec, total)), ""


def slurm_time_args(sched: Any, time_limit_sec: int | None) -> list[str]:
    """``--time`` / ``--time-min`` arguments (see :func:`slurm_time_values`)."""
    time_value, time_min = slurm_time_values(sched, time_limit_sec)
    pairs = (("--time=", time_value), ("--time-min=", time_min))
    return [f"{flag}{value}" for flag, value in pairs if value]


def is_hard_deadline(endpoint: Any) -> bool:
    return (getattr(endpoint, "metadata", None) or {}).get(HARD_DEADLINE_KEY) is True


def _utc_now() -> datetime:
    """Naive UTC, as the registry keeps its timestamps."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(moment: datetime) -> str:
    return moment.isoformat() + "Z"


def _naive(raw: Any) -> datetime | None:
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return value.replace(tzinfo=None) - (value.utcoffset() or timedelta(0))


def start_clock(endpoint: Any, ready_at: datetime) -> bool:
    """Start a hard-deadline row's window at its first READY; True if it did."""
    metadata = endpoint.metadata or {}
    if not is_hard_deadline(endpoint) or SERVE_CEILING_AT_KEY in metadata:
        return False
    serve_sec = int(metadata.get(SERVE_SEC_KEY) or 0)
    ceiling_sec = int(metadata.get(SERVE_CEILING_SEC_KEY) or serve_sec)
    endpoint.expires_at = ready_at + timedelta(seconds=serve_sec)
    metadata[SERVE_CEILING_AT_KEY] = _iso(ready_at + timedelta(seconds=ceiling_sec))
    endpoint.metadata = metadata
    return True


def ceiling_at(endpoint: Any) -> datetime | None:
    return _naive((endpoint.metadata or {}).get(SERVE_CEILING_AT_KEY))


def window_fields(endpoint: Any, now: datetime | None = None) -> dict[str, Any]:
    """``hard_deadline``, ``serve_sec``, ``serve_remaining_sec``,
    ``serve_ceiling_at`` of a row.

    ``serve_sec`` is a hard-deadline row's whole window: until its clock
    starts (first READY) ``serve_remaining_sec`` is None, and the window is
    what it will have left."""
    hard = is_hard_deadline(endpoint)
    metadata = endpoint.metadata or {}
    expires_at = getattr(endpoint, "expires_at", None)
    remaining = None
    if hard and expires_at is not None:
        delta = expires_at - (now or _utc_now())
        remaining = max(0, int(delta.total_seconds()))
    serve_sec = metadata.get(SERVE_SEC_KEY) if hard else None
    return {
        "hard_deadline": hard,
        "serve_sec": int(serve_sec) if serve_sec else None,
        "serve_remaining_sec": remaining,
        "serve_ceiling_at": metadata.get(SERVE_CEILING_AT_KEY) if hard else None,
    }


#: Statuses whose window an extend may move (a usable endpoint).
_EXTENDABLE_STATUSES = frozenset({"ready", "degraded"})


def _status_value(endpoint: Any) -> str:
    status = getattr(endpoint, "status", None)
    return str(getattr(status, "value", status) or "")


def _extend_ceiling(endpoint: Any, now: datetime) -> datetime:
    """The ceiling an extend of this row may reach; refused (409) when the
    row has no window, has not started it, no longer serves (not READY or
    DEGRADED, or its deadline has passed: an extend never revives a row
    the janitor is about to reap) or is already at its ceiling."""
    job_id = endpoint.job_id
    if not is_hard_deadline(endpoint):
        raise ServeExtendRefused(f"endpoint {job_id} has no serving window to extend")
    ceiling = ceiling_at(endpoint)
    if ceiling is None or endpoint.expires_at is None:
        raise ServeExtendRefused(
            f"endpoint {job_id} is not serving yet; its window starts when it is ready"
        )
    if (
        _status_value(endpoint) not in _EXTENDABLE_STATUSES
        or endpoint.expires_at <= now
    ):
        raise ServeExtendRefused(
            f"endpoint {job_id} is no longer serving; start a new endpoint"
        )
    if endpoint.expires_at >= ceiling:
        raise ServeExtendRefused(
            f"endpoint {job_id} is already at its ceiling "
            f"({_iso(ceiling)}); start a new endpoint to serve longer"
        )
    return ceiling


def extended_deadline(
    endpoint: Any, add_sec: int, now: datetime | None = None
) -> datetime:
    """The new ``expires_at`` of an extend; :class:`ServeExtendRefused` if none.

    ``add_sec`` is compared with the room left before any timedelta is
    built, so a huge value clamps to the ceiling instead of overflowing.
    """
    ceiling = _extend_ceiling(endpoint, now or _utc_now())
    if int(add_sec) >= (ceiling - endpoint.expires_at).total_seconds():
        return ceiling
    return endpoint.expires_at + timedelta(seconds=int(add_sec))
