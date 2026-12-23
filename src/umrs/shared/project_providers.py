"""A project's own list of allowed provider hosts (migration 0164).

A ``sensitive`` project may use a public provider when the provider's exact
host is on the list the project's owner (or an admin) keeps. The class stays
``sensitive``; every other public provider stays refused, and so does every
other use of the class (external literature search reads only the class).

Every server gate asks ONE function, :func:`project_allows_host`:

* lease creation (``api/infer_leases._refuse_class``),
* the inference proxy's sandbox and workstation checks and its site-model
  relay (``infer_proxy/app.py``),
* the registry route (``shared/endpoint_locality.row_admitted``).

Rules, the same as for the site-wide institutional list:

* An entry is one exact host: lowercase ASCII labels (an internationalised
  name is written in its ``xn--`` form) or an IP literal. No wildcard, no
  suffix match, no userinfo, no scheme other than http(s).
* An entry names a provider on the public network: a name has at least two
  labels (``localhost`` and other single-label names are refused) and an IP
  literal is a global address. An internal address would otherwise open
  whatever later listens there.
* **A port is not part of an entry.** ``host:8443`` and
  ``https://host:8443/v1`` are stored as ``host``, and an entry covers every
  port of that host. The answer of the change names the stored host.
* The destination is compared as it will be dialled, without tidying: a
  mixed-case spelling, a trailing dot, an IP for the same name, or a name
  that only looks alike never matches.
* A list that cannot be read allows nothing.
"""

from __future__ import annotations

import ipaddress
import logging
from typing import Any

from umrs.security.provider_url import (
    FORBIDDEN_HOST_EXACT,
    FORBIDDEN_HOST_SUFFIXES,
    _is_global_unicast,
)
from umrs.shared.project_data_class import (
    _allowlist_entry_host,
    _canonical_host,
    _rejection_reason,
    _split_http_url,
)

logger = logging.getLogger(__name__)

#: Entries one project may hold (a list is a short, reviewed statement).
MAX_PROVIDER_HOSTS = 32

# Characters two URL parsers may read differently; never part of a host.
_NEVER_IN_A_URL = frozenset("\\\x7f")

_SELECT_HOSTS = (
    "SELECT host FROM project_allowed_providers WHERE project_id = %s ORDER BY host"
)


class ProviderEntryError(ValueError):
    """*entry* is not one exact host; ``reason`` says why in a few words."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ProviderListUnreadable(Exception):
    """The project's list could not be read (no pool, no table, a failure)."""


def provider_entry_host(entry: Any) -> str:
    """The host a list entry names, in its stored form.

    Raises :class:`ProviderEntryError` for a wildcard, userinfo, a query or
    fragment, a scheme other than http(s), and anything that is not one
    public host name or global IP literal. A port and a path are dropped
    (module rules).
    """
    text = str(entry or "").strip()
    if not text:
        raise ProviderEntryError("is empty")
    if "*" in text:
        raise ProviderEntryError("is a wildcard")
    host = _allowlist_entry_host(text)
    if not host:
        raise ProviderEntryError(_rejection_reason(text))
    if not _is_public_host(host):
        raise ProviderEntryError("is not a host on the public network")
    return host


def _is_public_host(host: str) -> bool:
    """A global IP literal, or a public-looking name."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return _is_public_name(host)
    # ``is_global`` also excludes shared address space (100.64.0.0/10).
    return "%" not in host and address.is_global and _is_global_unicast(host)


def _is_public_name(host: str) -> bool:
    """Two labels or more, the last one starting with a letter (``0x7f.0.0.1``
    and ``127.1`` are numbers to some resolvers, not names), and not one of
    the infrastructure names a provider URL may never use."""
    if host in FORBIDDEN_HOST_EXACT or host.endswith(FORBIDDEN_HOST_SUFFIXES):
        return False
    return "." in host and host.rsplit(".", 1)[1][:1].isalpha()


def _is_stored_form(host: str) -> bool:
    """True when *host* is what :func:`provider_entry_host` would store."""
    try:
        return provider_entry_host(host) == host
    except ProviderEntryError:
        return False


def _parsed_target(target: Any) -> Any:
    """``urlsplit`` of *target*, or ``None`` when it is not a plain http(s)
    URL or ``host[:port]`` that every URL parser reads alike."""
    text = str(target or "")
    if not text or any(char <= " " or char in _NEVER_IN_A_URL for char in text):
        return None
    return _split_http_url(text)


def destination_host(target: Any) -> str:
    """The host a request to *target* is sent to, or ``""``.

    *target* is an http(s) URL or a bare ``host[:port]``. The host must
    already be written in the stored form: a spelling that needs lowercasing,
    a trailing dot dropped or an IP rewritten is ``""`` (never a match), and
    so are userinfo, another scheme, an unparseable port, and any text with
    white space, a control character or a backslash (URL parsers disagree on
    those).
    """
    parts = _parsed_target(target)
    host = _canonical_host(parts.hostname or "") if parts is not None else ""
    if not host:
        return ""
    port = "" if parts.port is None else f":{parts.port}"
    return host if parts.netloc in (host + port, f"[{host}]{port}") else ""


def source_destination(source: Any) -> str:
    """Where the proxy sends a sealed source's requests, or ``""``.

    The request URL is built from the row's ``base_url``; the pinned address,
    the TLS server name and the ``Host`` header come from ``allow_host``.
    The two must name the same host, else there is no single destination and
    nothing matches.
    """
    pinned = destination_host(getattr(source, "allow_host", ""))
    base_url = str(getattr(source, "base_url", "") or "")
    if not pinned or not base_url:
        return ""
    return pinned if destination_host(base_url) == pinned else ""


def allowed_provider_hosts(pool: Any, project: str) -> frozenset[str]:
    """The project's list, read now (no cache: a removal takes effect at once).

    A stored row that the API would not have written (an internal name or
    address, a wildcard: a row inserted by hand) is left out. Raises
    :class:`ProviderListUnreadable` when the list cannot be read.
    """
    if pool is None or not project:
        raise ProviderListUnreadable("no database pool or no project")
    try:
        conn = pool.getconn()
        try:
            cur = conn.cursor()
            cur.execute(_SELECT_HOSTS, (project,))
            hosts = [str(row[0]) for row in cur.fetchall()]
            return frozenset(host for host in hosts if _is_stored_form(host))
        finally:
            pool.putconn(conn)
    except Exception as exc:
        raise ProviderListUnreadable(str(exc)) from exc


def project_allows_host(pool: Any, project: Any, target: Any) -> bool:
    """May this project's data go to this host?

    True only when *target*'s host (:func:`destination_host`) is on
    *project*'s own list. False for another project's entry, an empty
    project, a destination that is not one plain host, and a list that
    cannot be read. Never raises.
    """
    project_id = str(project or "")
    host = destination_host(target)
    if not project_id or not host:
        return False
    try:
        return host in allowed_provider_hosts(pool, project_id)
    except ProviderListUnreadable:
        logger.warning(
            "provider list unreadable for project %s: refusing", project_id, exc_info=True
        )
        return False


__all__ = [
    "MAX_PROVIDER_HOSTS",
    "ProviderEntryError",
    "ProviderListUnreadable",
    "allowed_provider_hosts",
    "destination_host",
    "project_allows_host",
    "provider_entry_host",
    "source_destination",
]
