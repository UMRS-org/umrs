"""ADR-062 locality of an endpoint-registry row (DEC-063, gap D-63).

One definition of "this registry row is a public passthrough" and of the
class gate over it, shared by every seam that hands a project a registry
row: the gated resolver (``umrs.orchestrator.registry_route``) used by the
server consumers, and umrs-infer's site source (``infer_proxy/site_models``
re-exports :func:`is_public_row`).

A row is PUBLIC when its metadata says ``locality: public`` or names a
public provider kind (ADR-062 D-51). A sensitive project reaches such a row
only when the row's own host (where a consumer dials it) is on the project's
provider list (``umrs.shared.project_providers``, migration 0164);
self-deployed rows (the site's own models) are its own route. The
rule is identical on the hosted fleet and on a self-hosted UMRS
(stand-alone, own HPC): it reads only the row and the project's
``data_class``.
"""

from __future__ import annotations

import ipaddress
import logging
import re
from typing import Any

from umrs.shared.project_data_class import (
    PUBLIC_PROVIDER_KINDS,
    data_class_for_project,
    is_institutional_url,
    url_host,
)
from umrs.shared.project_providers import project_allows_host

logger = logging.getLogger(__name__)

#: The refusal reason every class-gated seam names (umrs-infer answers it too).
SOURCE_CLASS_REFUSED = "source_class_refused"


def is_public_row(endpoint: Any) -> bool:
    """True when the registry row passes requests through to a public provider."""
    metadata = getattr(endpoint, "metadata", None) or {}
    # Labels are compared trimmed and lowercased (2026-12-24): ``Public`` or
    # ``OpenAI`` must not read as "not public".
    locality = str(metadata.get("locality") or "").strip().lower()
    kind = str(metadata.get("provider_kind") or "").strip().lower()
    return locality == "public" or kind in PUBLIC_PROVIDER_KINDS


def row_destination(endpoint: Any) -> str:
    """The URL a consumer dials for the row (``""`` when the row has none)."""
    host = str(getattr(endpoint, "host", "") or "")
    try:
        return f"http://{host}:{int(endpoint.port)}" if host else ""
    except (AttributeError, TypeError, ValueError):
        return ""


def row_admitted(
    endpoint: Any, data_class: str, *, project_id: str = "", pool: Any = None
) -> bool:
    """ADR-062: a sensitive project is refused every public row, except one
    whose own host is on the project's provider list (migration 0164; read
    now, and an unreadable list or an unnamed project admits nothing)."""
    if data_class != "sensitive" or not is_public_row(endpoint):
        return True
    if not project_id:
        return False
    pool = pool if pool is not None else _default_pool()
    return project_allows_host(pool, project_id, row_destination(endpoint))


def _is_site_address(host: str) -> bool:
    """An IP literal that cannot be a public provider: loopback, private
    (RFC 1918, unique local) or link-local."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    # An IPv4-mapped IPv6 literal is judged as the IPv4 address it reaches.
    address = getattr(address, "ipv4_mapped", None) or address
    return address.is_loopback or address.is_private or address.is_link_local


# A bare number is an address to the socket layer (``134744072`` is 8.8.8.8),
# never a service name.
_NUMERIC_HOST = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$")


def _is_service_name(host: str) -> bool:
    """``localhost`` or a single-label name: a compose or cluster service
    name, which has no public DNS answer."""
    return "." not in host and ":" not in host and not _NUMERIC_HOST.match(host)


def url_locality(url: str) -> str:
    """``"local"`` or ``"public"`` for a backend URL that is not a registry row.

    Local: a loopback, private or link-local address, ``localhost``, a
    single-label name (a compose or cluster service name; it has no public
    DNS answer) and a host on the site's institutional allowlist
    (``UMRS_INSTITUTIONAL_PROVIDER_HOSTS``). Everything else is public,
    including a URL whose host cannot be read (userinfo, another scheme, a
    query or fragment): the gate fails closed on the URL, and no name is
    resolved in DNS.
    """
    text = str(url or "").strip()
    # A base URL carries no query or fragment, and no backslash or blank:
    # these are the shapes on which two URL parsers disagree about the host.
    if any(mark in text for mark in "?#\\ \t\r\n"):
        return "public"
    host = url_host(text)
    if not host:
        return "public"
    if _is_service_name(host) or _is_site_address(host) or is_institutional_url(url):
        return "local"
    return "public"


def _default_pool() -> Any:
    """The process's shared Postgres pool, or None when none is configured."""
    try:
        from umrs.shared.pg import resolve_satellite_pool

        return resolve_satellite_pool("auto", None, "endpoint locality")
    except Exception:  # the caller treats a missing pool as unreadable
        logger.warning("endpoint locality: no Postgres pool", exc_info=True)
        return None


def project_data_class(project_id: str, pool: Any = None) -> str:
    """The project's ``data_class``; ``""`` on a front with no database
    configured (it has no projects). Raises ``DataClassUnreadable`` when a
    configured database gives no answer."""
    from umrs.shared.pg import pg_configured_from_env

    pool = pool if pool is not None else _default_pool()
    if pool is None and not pg_configured_from_env():
        return ""
    return data_class_for_project(pool, project_id)


__all__ = [
    "SOURCE_CLASS_REFUSED",
    "is_public_row",
    "project_data_class",
    "row_admitted",
    "row_destination",
    "url_locality",
]
