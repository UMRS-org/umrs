"""``data_transfer.client_endpoint``: the store address the site's clients use.

A download capability (ADR-128 D-2) is a store URL signed for a host. That
host is this setting and nothing else: no request header, request body or
registry row can name it. A site writes it once::

    data_transfer:
      modes_allowed: [relay, direct]
      client_endpoint: https://store.site-a.example

Rules:

* One origin, written exactly as it is signed: ``https://`` + a lower-case
  host + an optional ``:port``. No path (not even ``/``), query, fragment or
  user name.
* The host is a fully qualified lower-case ASCII name, or a public IP
  literal. Upper case, a non-ASCII name and its ``xn--`` form are refused: a
  look-alike of the real host must not pass a reading of the file.
* An IP literal that is not globally routable (private, loopback,
  link-local, unspecified) is refused, as are ``localhost`` names and a
  name whose last label is a number (an address to some resolvers).
* Nothing is resolved here: a name that resolves to an internal address is
  the site's own statement that its clients reach the store there.
* A value that cannot be read as this refuses to load (``ValueError``); it
  is never tidied into something that can.

Without the setting a site that allows ``direct`` still starts; the
capability route answers 409 ``files.direct_not_configured`` and clients use
the relay.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlsplit

_WHERE = "site.yaml data_transfer.client_endpoint"
_SCHEME = "https://"
_LABEL = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
_NAME_RE = re.compile(rf"^({_LABEL}\.)+{_LABEL}$")
_NUMBER_RE = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$")
_NEVER = frozenset("/@\\?#% \t\r\n")
_LOCAL_SUFFIXES = (".localhost", ".local", ".localdomain")


def _refuse(value: Any, why: str) -> ValueError:
    return ValueError(f"{_WHERE} {value!r} {why}")


def _check_text(value: Any) -> str:
    """The value as written, after the checks that need no parsing."""
    if not isinstance(value, str) or not value:
        raise _refuse(value, "must be one https origin, as text")
    if not value.isascii():
        raise _refuse(value, "must be ASCII (an international name is refused)")
    if value != value.lower():
        raise _refuse(value, "must be lower case")
    if not value.startswith(_SCHEME):
        raise _refuse(value, "must start with https://")
    return value


def _check_authority(value: str) -> str:
    """The ``host[:port]`` after the scheme: nothing else may follow it."""
    authority = value[len(_SCHEME) :]
    if "@" in authority:
        raise _refuse(value, "must not carry a user name")
    if _NEVER & set(authority):
        raise _refuse(
            value, "must be a host and an optional port only: no path or query"
        )
    return authority


def _split(value: str, authority: str) -> tuple[str, int | None]:
    try:
        parts = urlsplit(value)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        raise _refuse(value, "is not a host and an optional port") from None
    if port is not None and not 1 <= port <= 65535:
        raise _refuse(value, "has a port outside 1-65535")
    literal = f"[{host}]" if ":" in host else host
    if authority != (literal if port is None else f"{literal}:{port}"):
        raise _refuse(value, "is not a host and an optional port, as signed")
    return host, port


def _check_address(value: str, host: str) -> bool:
    """Whether *host* is an IP literal; a non-public one is refused."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if not address.is_global:
        raise _refuse(value, "names an address that is not public")
    return True


def _check_name(value: str, host: str) -> None:
    if host == "localhost" or host.endswith(_LOCAL_SUFFIXES):
        raise _refuse(value, "names this machine, not the site's store")
    if any(label.startswith("xn--") for label in host.split(".")):
        raise _refuse(value, "must be ASCII (an international name is refused)")
    last = host.rsplit(".", 1)[-1]
    if len(host) > 253 or not _NAME_RE.fullmatch(host) or _NUMBER_RE.fullmatch(last):
        raise _refuse(value, "must name a fully qualified lower-case host")


def parse_client_endpoint(value: Any) -> str | None:
    """The origin clients use for the site's store, or ``None`` when unset.

    Raises:
        ValueError: the value is not one ``https`` origin as the module
            documentation describes it. The message names the setting.
    """
    if value is None:
        return None
    text = _check_text(value)
    host, _port = _split(text, _check_authority(text))
    if not _check_address(text, host):
        _check_name(text, host)
    return text


__all__ = ["parse_client_endpoint"]
