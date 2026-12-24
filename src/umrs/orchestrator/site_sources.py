"""``sources``: the external data sources this site's server may reach.

The server lane of an external data source lets the site's transfer worker
fetch from a remote host with a stored credential. A site opts in by naming
the source kinds it allows and, for each kind, the exact hosts::

    sources:
      kinds:
        webdav:
          hosts:
            - files.site-a.example          # port 443
            - files.site-b.example:8443     # this port only

Rules:

* Without the block the server lane is off (:data:`None`); a source can then
  only be a client-lane one, fetched by the researcher's own machine.
* An entry is one exact host: a lower-case name or an IP literal, optionally
  with a port (443 when omitted). No wildcard, no suffix, no scheme, no
  path, no user name, no network wider than one address (``/32``, ``/128``).
* A source matches an entry only when its host and port are the entry's, as
  written: nothing is resolved, tidied or widened here.
* A block that cannot be read as this refuses to load (``ValueError``); it is
  never read as "allow nothing" or "allow everything".

Listing a host here is the site's own decision to let the server reach it,
including a host on an internal network; every other host stays refused.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

#: The source kinds an adapter exists for (``umrs.sources``).
SOURCE_KINDS = ("webdav",)
DEFAULT_PORT = 443

_WHERE = "site.yaml sources"
_LABEL = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
_NAME_RE = re.compile(rf"^({_LABEL}\.)*{_LABEL}$")
_NEVER_IN_AN_ENTRY = frozenset("*/@\\?#%")
_ONE_ADDRESS = ("/32", "/128")


def _ip_text(host: str) -> str | None:
    """The canonical text of an IP literal, else None."""
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return None


def _is_name(host: str) -> bool:
    """A lower-case DNS name whose last label is not a number (``127.1``
    and ``0x7f.1`` are addresses to some resolvers, not names)."""
    if len(host) > 253 or not _NAME_RE.fullmatch(host):
        return False
    return host.rsplit(".", 1)[-1][:1].isalpha()


def host_port_key(host: str, port: int | None) -> str | None:
    """``host:port`` as entries are stored and compared, else None.

    *host* is taken as written: an upper-case letter, a trailing dot or any
    character outside a name or an IP literal gives None, so a spelling that
    only looks like a listed host never equals it."""
    number = DEFAULT_PORT if port is None else port
    if not 0 < number < 65536:
        return None
    address = _ip_text(host)
    if address is not None:
        shown = f"[{address}]" if ":" in address else address
        return f"{shown}:{number}"
    return f"{host}:{number}" if _is_name(host) else None


def _strip_one_address(text: str) -> str:
    """``10.0.0.5/32`` is the host ``10.0.0.5``; no other ``/`` is read."""
    for suffix in _ONE_ADDRESS:
        if text.endswith(suffix) and _ip_text(text[: -len(suffix)].strip("[]")):
            return text[: -len(suffix)]
    return text


def _host_and_port(text: str) -> tuple[str, int | None]:
    """The host and port an entry names (``("", None)`` when unreadable)."""
    if _ip_text(text) is not None:  # a bare IPv6 literal has colons, no port
        return text, None
    try:
        parts = urlsplit("//" + text)
        return parts.hostname or "", parts.port
    except ValueError:
        return "", None


def _entry_key(raw: Any, where: str) -> str:
    """One ``hosts`` entry as its ``host:port`` key (``ValueError`` if not one)."""
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        raise ValueError(f"{where} entries must be non-empty host strings")
    text = _strip_one_address(raw)
    if _NEVER_IN_AN_ENTRY & set(text) or text != text.lower():
        raise ValueError(
            f"{where} entry {raw!r} is not one exact lower-case host "
            "(no wildcard, scheme, path, user name or network)"
        )
    key = host_port_key(*_host_and_port(text))
    if key is None:
        raise ValueError(f"{where} entry {raw!r} is not a host or host:port")
    return key


def _kind_hosts(kind: str, raw: Any) -> tuple[str, ...]:
    where = f"{_WHERE}.kinds.{kind}"
    if not isinstance(raw, dict) or set(raw) != {"hosts"}:
        raise ValueError(f"{where} must be a mapping with exactly the key 'hosts'")
    hosts = raw["hosts"]
    if not isinstance(hosts, list) or not hosts:
        raise ValueError(f"{where}.hosts must be a non-empty list")
    keys = tuple(_entry_key(entry, f"{where}.hosts") for entry in hosts)
    if len(set(keys)) != len(keys):
        raise ValueError(f"{where}.hosts must not repeat a host")
    return keys


@dataclass(frozen=True)
class SourcesPolicy:
    """The parsed ``sources`` block: kind -> the ``host:port`` keys it may reach."""

    kinds: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def allows_kind(self, kind: str) -> bool:
        return kind in self.kinds

    def allows(self, kind: str, host_key: str) -> bool:
        """True when *host_key* (:func:`host_port_key`) is exactly one of
        *kind*'s entries."""
        return bool(host_key) and host_key in self.kinds.get(kind, ())


def _kinds_mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"kinds"}:
        raise ValueError(f"{_WHERE} must be a mapping with exactly the key 'kinds'")
    kinds = value["kinds"]
    if not isinstance(kinds, dict) or not kinds:
        raise ValueError(f"{_WHERE}.kinds must be a non-empty mapping")
    return kinds


def parse_sources(value: Any) -> SourcesPolicy | None:
    """Parse the top-level ``sources`` block; None when the site has none."""
    if value is None:
        return None
    kinds = _kinds_mapping(value)
    unknown = sorted(str(kind) for kind in kinds if kind not in SOURCE_KINDS)
    if unknown:
        raise ValueError(
            f"{_WHERE}.kinds has unknown kind(s) {unknown}; known: {list(SOURCE_KINDS)}"
        )
    return SourcesPolicy({kind: _kind_hosts(kind, raw) for kind, raw in kinds.items()})


__all__ = [
    "DEFAULT_PORT",
    "SOURCE_KINDS",
    "SourcesPolicy",
    "host_port_key",
    "parse_sources",
]
