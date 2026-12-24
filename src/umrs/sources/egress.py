"""The transfer worker's only way out: a session bound to one listed host.

:class:`GuardedSession` is the requests-compatible session an adapter
(``umrs.sources.webdav``) is built with in the server lane (ADR-131 D-5):

* It speaks ``https`` to exactly the ``host:port`` it was made for; any other
  URL is refused before a name is resolved.
* A name must resolve to global unicast addresses only (one internal answer
  among public ones refuses it), and the connection goes to the address that
  was checked, so a second DNS answer cannot move it. TLS still names, and
  verifies, the host.
* The site's exact-host entry is the exception that pierces its own
  ``denied_networks`` (the caller checked the entry; ``site_sources``). An
  internal address is reached only when the entry IS that address: a private
  IP literal is allowed, a name that resolves to one is not.
* Loopback, link-local, multicast, reserved and cloud-metadata addresses are
  refused in every case.
* Read-only methods; a redirect is returned as it is, never followed (the
  adapter fails on it).

The credential lives in this object alone: it is added to the request here,
and no error raised here carries a header or a body.
"""

from __future__ import annotations

import base64
import http.client
import ipaddress
import time
from typing import Any
from urllib.parse import urlsplit

from umrs.knowledge.egress_fetch import (
    _METADATA_ADDRESSES,
    EgressRefused,
    _addresses_for,
    _open_connection,
    address_refusal,
)
from umrs.orchestrator.site_sources import DEFAULT_PORT, host_port_key

READ_METHODS = frozenset({"GET", "HEAD", "PROPFIND"})
DEFAULT_TIMEOUT = 30.0
#: One body may take this long, plus a second per MiB it declares: a remote
#: that sends a byte now and then never trips the socket timeout.
BODY_SECONDS = 600.0
_MIB = 1 << 20
_PRIVATE = tuple(
    ipaddress.ip_network(net)
    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)


def authorization(credential: dict[str, str] | None) -> str | None:
    """The ``Authorization`` value of an unsealed credential, or None."""
    if not credential:
        return None
    if credential.get("token"):
        return f"Bearer {credential['token']}"
    pair = f"{credential.get('username', '')}:{credential.get('password', '')}"
    return "Basic " + base64.b64encode(pair.encode()).decode()


def _private_literal(host: str) -> bool:
    """*host* is itself an RFC 1918 or ULA address, and no metadata one."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if str(address) in _METADATA_ADDRESSES:
        return False
    return any(address in net for net in _PRIVATE if net.version == address.version)


def checked_address(host: str, port: int) -> str:
    """The address to connect to for *host*, or :class:`EgressRefused`."""
    addresses = _addresses_for(host, port)
    for address in addresses:
        reason = address_refusal(address)
        if reason and not _private_literal(host):
            raise EgressRefused(f"{host!r} resolves to a {reason}")
    return addresses[0]


class _Body:
    """A response body with a time limit over all its reads."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self._until = time.monotonic() + BODY_SECONDS + (response.length or 0) / _MIB

    def read(self, size: int) -> bytes:
        """What one receive gives, at most *size* bytes; ``b""`` at the end."""
        if time.monotonic() > self._until:
            raise TimeoutError("the source sends too slowly")
        return self._response.read1(size)

    def close(self) -> None:
        self._response.close()


class GuardedResponse:
    """What the adapter reads of an ``http.client`` response."""

    def __init__(self, response: Any, connection: Any) -> None:
        self.raw = _Body(response)
        self.status_code = int(response.status)
        self.headers = dict(response.getheaders())
        self._connection = connection

    def close(self) -> None:
        self.raw.close()
        self._connection.close()


class GuardedSession:
    """Requests-compatible, read-only, one host (module doc)."""

    def __init__(self, host_key: str, credential: dict[str, str] | None = None) -> None:
        self._host_key = host_key
        self._authorization = authorization(credential)

    def _target(self, method: str, url: str) -> tuple[str, int, str]:
        if method not in READ_METHODS:
            raise EgressRefused(f"method {method!r} is not a read")
        parts = urlsplit(url)
        host, port = parts.hostname or "", parts.port or DEFAULT_PORT
        if parts.scheme != "https" or host_port_key(host, port) != self._host_key:
            raise EgressRefused("the request leaves the source's own host")
        path = parts.path or "/"
        return host, port, f"{path}?{parts.query}" if parts.query else path

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        **_ignored: Any,
    ) -> GuardedResponse:
        """One request; ``allow_redirects`` and ``stream`` are always what
        this session does (never, always), so both are accepted and ignored."""
        host, port, path = self._target(method, url)
        connection = _open_connection(
            "https", host, port, checked_address(host, port), timeout
        )
        sent = {"Accept-Encoding": "identity", "Connection": "close", **(headers or {})}
        if self._authorization:
            sent["Authorization"] = self._authorization
        try:
            connection.request(method, path, body=data, headers=sent)
            return GuardedResponse(connection.getresponse(), connection)
        except (OSError, http.client.HTTPException):
            connection.close()
            raise


__all__ = ["EgressRefused", "GuardedSession", "authorization", "checked_address"]
