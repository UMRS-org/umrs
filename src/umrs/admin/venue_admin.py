"""Whether an ``admin`` credential counts at this venue.

A credential proves who the caller is. What the caller may do at a venue is
the role in that venue's own user record. ``UMRS_VENUE_ADMIN`` selects:

- ``off`` (default): the credential's role is used alone;
- ``report``: nothing changes; each admin use whose record does not hold the
  role is logged, and so is one that does, so an empty report means "no admin
  call was made", never "the check did not run";
- ``enforce``: the credential must say admin AND the record must be an enabled
  admin. The record alone never adds the role, so nobody gains rights.

The gateway has the same switch, ``GATEWAY_VENUE_ADMIN``; it decides first for
traffic that passes through it.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

from .account_cascade import read_record, warn_unreadable

logger = logging.getLogger(__name__)

VENUE_ADMIN_ENV = "UMRS_VENUE_ADMIN"
MODES = ("off", "report", "enforce")

ADMIN = "admin"
USER = "user"
ABSENT = "absent"
DISABLED = "disabled"
UNKNOWN = "unknown"

_LOG_WINDOW_SEC = 60.0
_LOG_MAX_KEYS = 4096
_logged_at: dict[tuple[str, str, str], float] = {}
_log_lock = threading.Lock()

#: How long an open session's admin role is trusted before the record is read
#: again (the gateway's standing cache has the same window).
SESSION_RECHECK_SEC = 30.0
_session_checked: dict[str, tuple[float, bool]] = {}


class VenueAdminModeError(ValueError):
    """``UMRS_VENUE_ADMIN`` is misspelt. The server refuses to start on it."""


def venue_admin_mode() -> str:
    """The configured mode. A misspelt one raises: it must never mean off."""
    mode = os.environ.get(VENUE_ADMIN_ENV, "").strip().lower() or "off"
    if mode not in MODES:
        raise VenueAdminModeError(f"{VENUE_ADMIN_ENV} must be one of {', '.join(MODES)}")
    return mode


def role_of(record: object | None) -> str:
    """A user record's standing here: admin, user, disabled or absent."""
    if record is None:
        return ABSENT
    if getattr(record, "disabled", False):
        return DISABLED
    return ADMIN if getattr(record, "role", "") == "admin" else USER


def venue_standing(identity: object) -> tuple[str, str]:
    """``role_of`` the caller's own record (``unknown`` when unreadable) and
    that record's username ("" without one). The two names differ when the
    record was found by ``oidc_subject``."""
    name = str(identity or "").strip()
    if not name:
        return ABSENT, ""
    try:
        record = read_record(name)
    except Exception as exc:  # noqa: BLE001 — unreadable is neither yes nor no
        warn_unreadable(logger, exc, "role of %s unreadable", name)
        return UNKNOWN, ""
    return role_of(record), str(getattr(record, "username", "") or "")


def venue_role(identity: object) -> str:
    """``role_of`` the caller's own record; ``unknown`` when unreadable."""
    return venue_standing(identity)[0]


def _first_in_window(key: tuple[str, str, str]) -> bool:
    now = time.monotonic()
    with _log_lock:
        if now - _logged_at.get(key, float("-inf")) < _LOG_WINDOW_SEC:
            return False
        if len(_logged_at) >= _LOG_MAX_KEYS:
            _logged_at.clear()
        _logged_at[key] = now
        return True


def _log_use(mode: str, identity: str, surface: str, role: str) -> None:
    if not _first_in_window((identity, surface, role)):
        return
    level = logging.INFO if role == ADMIN else logging.WARNING
    logger.log(
        level, "venue_admin mode=%s user=%r surface=%s record=%s", mode, identity, surface, role
    )


def checked_role(identity: object, surface: str) -> str:
    """The record's role for an admin credential, logged; ``admin`` when off
    (no record is read then)."""
    mode = venue_admin_mode()
    if mode == "off":
        return ADMIN
    role = venue_role(identity)
    _log_use(mode, str(identity or "").strip(), surface, role)
    return role


def venue_admin_allowed(identity: object, surface: str) -> bool:
    """Whether an admin credential of ``identity`` counts at this venue."""
    return checked_role(identity, surface) == ADMIN or venue_admin_mode() != "enforce"


def session_is_admin(entry: Any) -> bool:
    """Whether an open ZMQ session acts as admin now: its grants say so and
    its user still holds the role here. The grants were fixed when it opened;
    the record is read again after ``SESSION_RECHECK_SEC``."""
    if not entry.grants.is_admin:
        return False
    if venue_admin_mode() == "off":
        return True
    user, now = entry.user_id, time.monotonic()
    checked_at, allowed = _session_checked.get(user, (float("-inf"), False))
    if now - checked_at >= SESSION_RECHECK_SEC:
        allowed = venue_admin_allowed(user, "zmq_session")
        if len(_session_checked) >= _LOG_MAX_KEYS:
            _session_checked.clear()
        _session_checked[user] = (now, allowed)
    return allowed


__all__ = [
    "VENUE_ADMIN_ENV",
    "VenueAdminModeError",
    "checked_role",
    "role_of",
    "session_is_admin",
    "venue_admin_allowed",
    "venue_admin_mode",
    "venue_role",
    "venue_standing",
]
