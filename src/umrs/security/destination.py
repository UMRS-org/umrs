"""Whether a caller-named URL may be called from the server (2026-12-23).

A workflow can pin where a built-in step sends its request (``api_base``,
``whisper_url``). The server runs on the front's host network, so an unchecked
pin is a relay into the site network. A pinned destination passes when every
address it resolves to is global unicast, or when the operator listed its host
name or network in the given allowlist.

This is a check, not a pinned connection: the step resolves the name again
when it connects. Listing internal model hosts by network keeps that honest;
a public name is trusted to stay public for the length of one step.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterable
from urllib.parse import urlsplit

from .provider_url import _is_global_unicast


def parse_allowlist(raw: str | None) -> tuple[str, ...]:
    """Comma-separated host names and CIDR networks, lower-cased."""
    return tuple(
        entry.strip().lower() for entry in (raw or "").split(",") if entry.strip()
    )


def _in_listed_network(address: str, allow: Iterable[str]) -> bool:
    try:
        addr = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    for entry in allow:
        try:
            if addr in ipaddress.ip_network(entry, strict=False):
                return True
        except ValueError:
            continue
    return False


def _resolve(hostname: str) -> list[str]:
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]) for info in infos})


def _address_refusal(hostname: str, allowed: tuple[str, ...]) -> str | None:
    try:
        addresses = _resolve(hostname)
    except OSError:
        return f"{hostname} does not resolve"
    for address in addresses:
        if not (_is_global_unicast(address) or _in_listed_network(address, allowed)):
            return f"{hostname} is not a public address ({address})"
    return None


def destination_refusal(url: str, allow: Iterable[str] = ()) -> str | None:
    """Why *url* may not be called, or None when it may."""
    allowed = tuple(allow)
    parts = urlsplit((url or "").strip())
    hostname = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme not in ("http", "https") or not hostname:
        return "not an http(s) URL with a host"
    if hostname in allowed:
        return None
    return _address_refusal(hostname, allowed)
