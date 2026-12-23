"""The login that R4 stores on this computer, read as plain files.

R4 is not imported and not needed. ``r4 login`` keeps its token in one place,
``tokens.json``. The row of a UMRS deployment in ``sources.json`` names that
login (``login_profile``), and ``config.json`` records where it was made. A
login counts only for the deployment it was made for. A missing, unreadable
or malformed file means that there is no token.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_DEFAULT_PORTS = {"http": 80, "https": 443}
_EXPIRY_MARGIN_SEC = 60


def _r4_dir() -> Path:
    explicit = os.environ.get("R4_CONFIG_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    return (Path(xdg) if xdg else Path.home() / ".config") / "r4"


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _read(name: str) -> dict:
    """One JSON file of R4; empty when it cannot be used."""
    try:
        return _dict(json.loads((_r4_dir() / name).read_text(encoding="utf-8")))
    except (OSError, ValueError, RuntimeError):
        return {}


def _deployment(url: Any) -> tuple[str, str, int | None, str] | None:
    """Scheme, host, port and path of an address; None when it has none."""
    try:
        parts = urlsplit(url.strip() if isinstance(url, str) else "")
        port = parts.port or _DEFAULT_PORTS.get(parts.scheme)
    except ValueError:
        return None
    host = (parts.hostname or "").rstrip(".")
    if parts.scheme not in _DEFAULT_PORTS or not host:
        return None
    host = "127.0.0.1" if host == "localhost" else host
    return parts.scheme, host, port, parts.path.rstrip("/")


def _same_deployment(a: Any, b: Any) -> bool:
    key = _deployment(a)
    return key is not None and key == _deployment(b)


def _logins_for(url: str, rows: Any) -> dict[str, str]:
    """Row name to login name, for the UMRS rows of the deployment *url*."""
    return {
        str(row.get("name")): row["login_profile"]
        for row in map(_dict, rows if isinstance(rows, list) else [])
        if row.get("kind") == "platform"
        and isinstance(row.get("login_profile"), str)
        and _same_deployment(row.get("url"), url)
    }


def _row_login(url: str, profile_name: str | None) -> str | None:
    """The login that the row for *url* names.

    With several rows for one deployment: the one named like the connection
    profile, else the one in use, else the only login they name. Two logins
    without such a choice give none, not a guess between two users.
    """
    data = _read("sources.json")
    logins = _logins_for(url, data.get("sources"))
    for name in (profile_name, data.get("active"), data.get("active_platform")):
        if isinstance(name, str) and name in logins:
            return logins[name]
    return next(iter(logins.values())) if len(set(logins.values())) == 1 else None


def _token_gateway(token: str) -> Any:
    """The ``gateway_url`` claim of a JWT (not verified), else None."""
    try:
        part = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError, RecursionError):
        return None
    return _dict(claims).get("gateway_url")


def _made_for(login: str, token: str) -> Any:
    """The address a login was made for, in the order R4 itself uses."""
    record = _dict(_dict(_read("config.json").get("profiles")).get(login))
    return (
        record.get("login_gateway_url")
        or _token_gateway(token)
        or record.get("gateway_url")
    )


def _unexpired_token(login: str) -> str | None:
    entry = _dict(_read("tokens.json").get(login))
    token, ends = entry.get("access_token"), entry.get("expires_at")
    if not isinstance(token, str) or not re.fullmatch(r"[\x21-\x7e]+", token):
        return None
    if ends is None:
        return token
    if not isinstance(ends, (int, float)):
        return None
    return token if time.time() <= ends - _EXPIRY_MARGIN_SEC else None


def _token_made_for(url: str, login: str | None) -> str | None:
    token = _unexpired_token(login) if login else None
    return token if token and _same_deployment(_made_for(login, token), url) else None


def r4_login_token(
    url: str | None, profile_name: str | None = None, *, same_name: bool = False
) -> str | None:
    """The unexpired token of the R4 login made for the deployment *url*.

    With *same_name*, a login stored under the name of the connection profile
    counts too when no row names one. It must be made for *url* as well; a
    connection without an address sends it nowhere and uses it only to find
    its saved session.
    """
    own_name = (profile_name or "default") if same_name else None
    if url:
        return _token_made_for(url, _row_login(url, profile_name) or own_name)
    return _unexpired_token(own_name) if own_name else None


def r4_row_with_key() -> str | None:
    """The name of the active row of ``sources.json`` when a key is on it.

    Only shown by ``umrs info``; no request uses that key, so it stays here.
    """
    data = _read("sources.json")
    rows, active = data.get("sources"), data.get("active")
    for row in map(_dict, rows if isinstance(rows, list) else []):
        if row.get("name") == active and isinstance(row.get("api_key"), str):
            return str(active) if row["api_key"] else None
    return None
