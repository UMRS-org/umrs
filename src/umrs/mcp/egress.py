"""Where an MCP proxy call may connect (2026-12-23).

The registration check in ``api/mcp.py`` looked only at IP literals, once.
A host name was never resolved, so ``localhost`` or any public name pointing
at 10.x passed, and a 303 answer moved the call anywhere. The server runs on
the front's host network, so that was a relay into the site network for any
project member.

The address check now runs where the connection is made: ``checked_session``
resolves through ``CheckedResolver``, which refuses a blocked address, and the
socket connects to exactly the addresses it approved (no second lookup to
race).

``MCP_URL_ALLOWLIST`` names networks and hosts, not ports, so it counts only
for a global server (no project), which only an administrator can register.
A project's own server gets a public address or is refused (2026-12-26).
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import socket
from typing import Any

import aiohttp
from aiohttp.abc import AbstractResolver

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def _allowlist() -> list[str]:
    raw = os.getenv("MCP_URL_ALLOWLIST", "")
    return [entry.strip() for entry in raw.split(",") if entry.strip()]


def host_allowlisted(hostname: str) -> bool:
    """True when the site named this host (not a network) in the allowlist."""
    return hostname.lower() in {entry.lower() for entry in _allowlist()}


def _address_allowlisted(addr: IPAddress) -> bool:
    for entry in _allowlist():
        try:
            if addr in ipaddress.ip_network(entry, strict=False):
                return True
        except ValueError:
            continue
    return False


def address_refusal(text: str, *, is_global: bool = False) -> str | None:
    """Why this address may not be called, or None when it may.

    The allowlist is read for a global server only (``is_global``).

    Only global unicast passes: loopback, RFC 1918, link-local and metadata,
    CGNAT, 0.0.0.0, multicast and reserved ranges are refused, and an
    IPv4-mapped IPv6 address is judged as its IPv4 address.
    """
    try:
        addr: IPAddress = ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return f"not an IP address: {text}"
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    if is_global and _address_allowlisted(addr):
        return None
    if addr.is_global and not addr.is_multicast:
        return None
    return f"{addr} is not a public address"


async def resolve_refusal(hostname: str, *, is_global: bool = False) -> str | None:
    """Why this host name may not be called, or None (also when it does not resolve)."""
    if is_global and host_allowlisted(hostname):
        return None
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            hostname, None, type=socket.SOCK_STREAM
        )
    except OSError:
        return None  # an unknown name connects nowhere; the call reports it
    for info in infos:
        refusal = address_refusal(str(info[4][0]), is_global=is_global)
        if refusal:
            return f"{hostname} resolves to a blocked address ({refusal})"
    return None


class CheckedResolver(AbstractResolver):
    """Resolve, then refuse any answer ``address_refusal`` refuses."""

    def __init__(self, *, is_global: bool = False) -> None:
        self._is_global = is_global
        self._inner = aiohttp.ThreadedResolver()

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[Any]:
        infos = await self._inner.resolve(host, port, family)
        if self._is_global and host_allowlisted(host):
            return infos
        for info in infos:
            refusal = address_refusal(str(info["host"]), is_global=self._is_global)
            if refusal:
                raise OSError(f"MCP egress refused: {host} ({refusal})")
        return infos

    async def close(self) -> None:
        await self._inner.close()


def checked_session(
    timeout: aiohttp.ClientTimeout, *, is_global: bool = False
) -> aiohttp.ClientSession:
    """A session whose every connection passes ``CheckedResolver``."""
    connector = aiohttp.TCPConnector(resolver=CheckedResolver(is_global=is_global))
    return aiohttp.ClientSession(timeout=timeout, connector=connector)
