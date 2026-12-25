"""Where an MCP proxy call may connect (2026-12-23).

The registration check in ``api/mcp.py`` looked only at IP literals, once.
A host name was never resolved, so ``localhost`` or any public name pointing
at 10.x passed, and a 303 answer moved the call anywhere. The server runs on
the front's host network, so that was a relay into the site network for any
project member.

The address check now runs where the connection is made: ``checked_session``
resolves through ``CheckedResolver``, which refuses a blocked address, and the
socket connects to exactly the addresses it approved (no second lookup to
race). aiohttp asks no resolver for an address written in the URL, so the
address is judged once more when the socket is made.

``MCP_URL_ALLOWLIST`` names networks and hosts, not ports, so it counts only
for a server that an administrator registered (``project_scope.allowlist_counts``).
Any other server gets a public address or is refused (2026-12-26).
"""

from __future__ import annotations

import asyncio
import errno
import ipaddress
import os
import socket
from typing import Any

import aiohttp
import yarl
from aiohttp.abc import AbstractResolver

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def _allowlist() -> list[str]:
    raw = os.getenv("MCP_URL_ALLOWLIST", "")
    return [entry.strip() for entry in raw.split(",") if entry.strip()]


def connect_host(url: str) -> str:
    """The host aiohttp connects to for ``url``; ValueError when it takes no such URL.

    aiohttp reads a URL with yarl, which turns other Unicode digits and letters
    into ASCII. ``urlparse`` does not, so it can name another host (2026-12-26).
    """
    return yarl.URL(url).raw_host or ""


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


def address_refusal(text: str, *, use_allowlist: bool = False) -> str | None:
    """Why this address may not be called, or None when it may.

    The allowlist is read only when ``use_allowlist`` says it counts.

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
    if use_allowlist and _address_allowlisted(addr):
        return None
    if addr.is_global and not addr.is_multicast:
        return None
    return f"{addr} is not a public address"


async def resolve_refusal(hostname: str, *, use_allowlist: bool = False) -> str | None:
    """Why this host name may not be called, or None (also when it does not resolve)."""
    if use_allowlist and host_allowlisted(hostname):
        return None
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            hostname, None, type=socket.SOCK_STREAM
        )
    except OSError:
        return None  # an unknown name connects nowhere; the call reports it
    for info in infos:
        refusal = address_refusal(str(info[4][0]), use_allowlist=use_allowlist)
        if refusal:
            return f"{hostname} resolves to a blocked address ({refusal})"
    return None


class CheckedResolver(AbstractResolver):
    """Resolve, then refuse any answer ``address_refusal`` refuses."""

    def __init__(self, *, use_allowlist: bool = False) -> None:
        self._use_allowlist = use_allowlist
        self._named: set[str] = set()  # addresses of an allowlisted host name
        self._inner = aiohttp.ThreadedResolver()

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[Any]:
        infos = await self._inner.resolve(host, port, family)
        if self._use_allowlist and host_allowlisted(host):
            self._named.update(str(info["host"]) for info in infos)
            return infos
        for info in infos:
            refusal = address_refusal(str(info["host"]), use_allowlist=self._use_allowlist)
            if refusal:
                raise OSError(
                    errno.EACCES, f"MCP egress refused: {host} ({refusal})"
                )
        return infos

    def open_socket(self, addr_info: aiohttp.AddrInfoType) -> socket.socket:
        """The socket for one address, refused like a resolved one."""
        family, kind, proto, _, address = addr_info
        host = str(address[0])
        if host not in self._named:
            refusal = address_refusal(host, use_allowlist=self._use_allowlist)
            if refusal:
                raise OSError(errno.EACCES, f"MCP egress refused: {refusal}")
        return socket.socket(family=family, type=kind, proto=proto)

    async def close(self) -> None:
        await self._inner.close()


def checked_session(
    timeout: aiohttp.ClientTimeout, *, use_allowlist: bool = False
) -> aiohttp.ClientSession:
    """A session whose every connection passes ``CheckedResolver``."""
    resolver = CheckedResolver(use_allowlist=use_allowlist)
    connector = aiohttp.TCPConnector(
        resolver=resolver, socket_factory=resolver.open_socket
    )
    return aiohttp.ClientSession(timeout=timeout, connector=connector)
