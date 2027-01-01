"""
MCP Server Registry REST API.

Provides:
- GET  /umrs/mcp/servers       - List registered MCP servers
- POST /umrs/mcp/servers       - Register an MCP server
- GET  /umrs/mcp/servers/{id}  - Get server by ID or name
- DELETE /umrs/mcp/servers/{id} - Unregister a server
- GET  /umrs/mcp/tools         - List all tools across servers
- GET  /umrs/mcp/tools/lookup  - Find server for a tool
- POST /umrs/mcp/tools/call    - Invoke a tool on appropriate server
- GET  /umrs/mcp/health        - MCP subsystem health
- GET  /umrs/mcp/instances     - The caller's project's front-end instances
- DELETE /umrs/mcp/instances/{id} - Stop one of them (cancels its job)
- POST /umrs/mcp/instances/{id}/restart - Restart one of them atomically
"""

from __future__ import annotations

import asyncio
import functools
import ipaddress
import json
import logging
import os
import re
import urllib.parse
import uuid
from typing import Any, NoReturn

import aiohttp
from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from ..mcp import credential_seal as mcp_credentials
from ..mcp import egress as mcp_egress
from ..mcp import instances as mcp_instances
from ..mcp.project_scope import ADMINISTRATOR, allowlist_counts, is_global
from ..mcp.store import (
    MCPServerNotFoundError,
    MCPServerOwnershipError,
    MCPServerStore,
)
from .typed_errors import PlatformError, raise_typed

# =============================================================================
# URL Validation / SSRF Protection
# =============================================================================

# Blocked hostnames (cloud metadata endpoints)
_BLOCKED_HOSTNAMES = {
    "metadata.google.internal",
    "metadata.gce.internal",
}


_PRIVATE_RULE = (
    "UMRS calls a private address only when MCP_URL_ALLOWLIST names it and an "
    "administrator registered the server."
)
#: Ends every refusal of a non-public address. r4 prints the first 400
#: characters of a refusal; `r4 mcp hatch connect` gets this one.
_PRIVATE_HELP = (
    f"{_PRIVATE_RULE} Ask an administrator to register it (for a Hatch package "
    "too), or ask the operator to set it up on the front end (placement: "
    "frontend, with a URL that is not private)"
)


def _call_help(server: Any) -> str:
    """Ends the refusal of a call. A project's row goes before a global server,
    so the text says how to get past one that no administrator registered. It
    names the id: for an administrator the name means the global row."""
    if allowlist_counts(server):
        return _PRIVATE_HELP
    return (
        "this server is a project's own and goes before a global one. Delete it "
        f"(r4 mcp unregister {server.server_id}), or ask an administrator to "
        f"register it again for the project. {_PRIVATE_RULE}"
    )


def _call_error_text(server: Any, error: Exception) -> str:
    """The error of a call; a refused host name gets the same help."""
    text = str(error)
    return f"{text}; {_call_help(server)}" if "MCP egress refused" in text else text


def _check_blocked_ip(
    hostname: str, use_allowlist: bool, private_help: str = _PRIVATE_HELP
) -> None:
    """Raise 422 when the hostname parses as an IP that is not a public address.

    A host name is judged where it resolves: at registration by
    ``_refuse_blocked_resolution`` and at every call by ``mcp_egress``."""
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return
    refusal = mcp_egress.address_refusal(hostname, use_allowlist=use_allowlist)
    if refusal:
        raise_typed(
            PlatformError.mcp(
                "unprocessable",
                f"MCP server URL resolves to a blocked network: {refusal}; "
                f"{private_help}",
            )
        )


async def _refuse_blocked_resolution(url: str, use_allowlist: bool = False) -> None:
    """Registration: a name that resolves to a non-public address is refused."""
    hostname = mcp_egress.connect_host(url)
    refusal = await mcp_egress.resolve_refusal(hostname, use_allowlist=use_allowlist)
    if refusal:
        raise_typed(
            PlatformError.mcp(
                "unprocessable",
                f"MCP server URL is blocked: {refusal}; {_PRIVATE_HELP}",
            )
        )


def _validate_mcp_url(
    url: str, use_allowlist: bool = False, private_help: str = _PRIVATE_HELP
) -> None:
    """
    Validate MCP server URL to prevent SSRF attacks.

    Blocks:
    - Private/internal IP ranges (RFC 1918, link-local, loopback), except what
      MCP_URL_ALLOWLIST names for a server an administrator registered
    - Cloud metadata endpoints (169.254.169.254, metadata.google.internal)
    - Non-HTTP(S) schemes
    - URLs without a hostname

    Raises HTTPException(422) on validation failure.
    """
    try:
        parsed = urllib.parse.urlparse(url)
        hostname = mcp_egress.connect_host(url)
    except Exception:  # noqa: BLE001 — proxy/route degradation is named in the response
        raise_typed(PlatformError.mcp("unprocessable", f"Invalid URL format: {url}"))

    if parsed.scheme not in ("http", "https"):
        raise_typed(
            PlatformError.mcp(
                "unprocessable",
                f"MCP server URL must use http or https scheme, got: {parsed.scheme!r}",
            )
        )

    if not hostname:
        raise_typed(
            PlatformError.mcp("unprocessable", "MCP server URL must include a hostname")
        )

    if hostname.lower() in _BLOCKED_HOSTNAMES:
        raise_typed(
            PlatformError.mcp(
                "unprocessable",
                f"MCP server URL hostname is blocked (metadata endpoint): {hostname}",
            )
        )

    _check_blocked_ip(hostname, use_allowlist, private_help)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/mcp", tags=["mcp"])


# =============================================================================
# Module-level store (set by HTTP sidecar on startup)
# =============================================================================

_store: MCPServerStore | None = None


def set_mcp_store(store: MCPServerStore) -> None:
    """Set the MCP server store (called during HTTP sidecar init)."""
    global _store
    _store = store


def _get_store() -> MCPServerStore:
    """Get the active MCP store or 503."""
    if _store is None:
        raise_typed(PlatformError.mcp("unavailable", "MCP server store not available"))
    return _store


# =============================================================================
# Request / Response Models
# =============================================================================


class ServerRegistrationRequest(BaseModel):
    """Request to register an MCP server."""

    name: str = Field(..., description="Server identifier")
    url: str = Field(..., description="Server HTTP endpoint URL")
    version: str = Field(default="0.1.0", description="Server version")
    transport: str = Field(default="http", description="Transport protocol")
    description: str = Field(default="", description="Server description")
    auth_type: str = Field(
        default="none", description="Auth type: none, api_key, oauth"
    )
    auth_config: dict[str, Any] = Field(
        default_factory=dict, description="Auth configuration"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Custom metadata"
    )
    tools: list[dict[str, Any]] = Field(
        default_factory=list, description="Tool definitions"
    )
    project_id: str | None = Field(default=None, description="Owning project ID")
    placement: str = Field(
        default="local",
        description="D-19/D-49 run placement: local | frontend | cpu:<host> | trusted:<host> (site-declared hosts only)",
    )
    trust_class: str = Field(
        default="local-safe",
        description="ADR-061 trust class: local-safe | front-end | trusted-host-only",
    )


class ServerResponse(BaseModel):
    """MCP server in API responses."""

    server_id: str
    name: str
    url: str
    version: str
    transport: str
    status: str
    description: str
    auth_type: str
    auth_config: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    registered_by: str | None = None
    project_id: str | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None


class ToolResponse(BaseModel):
    """MCP tool in API responses."""

    name: str
    description: str
    inputSchema: dict[str, Any] = Field(default_factory=dict)
    server: str | None = None


class ToolCallRequest(BaseModel):
    """Request to invoke an MCP tool."""

    tool: str = Field(..., description="Tool name to invoke")
    server: str | None = Field(
        None,
        description=(
            "Server that provides the tool (optional). Tool names collide "
            "across servers; mcp.<server>.<tool> names one of them."
        ),
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="Tool arguments"
    )
    metadata: dict[str, Any] = Field(default_factory=dict, alias="_meta")


class ToolCallResponse(BaseModel):
    """Response from tool invocation."""

    content: list[dict[str, Any]]
    isError: bool = False
    server: str | None = None


# Configuration for tool proxying
_MCP_PROXY_TIMEOUT = int(os.getenv("MCP_PROXY_TIMEOUT_SEC", "30"))
_MCP_MAX_RETRIES = int(os.getenv("MCP_MAX_RETRIES", "3"))


# =============================================================================
# Server Routes
# =============================================================================


def _caller_scope(request):
    """Caller scope (strict default); mvp anonymous stays legacy-permissive."""
    from umrs.api._scope_identity import request_caller_scope

    return request_caller_scope(request)


def _server_visible(srv, project_id: str, unrestricted: bool) -> bool:
    """Read visibility (audit B9): global (unscoped) servers for everyone,
    project-bound servers only for that project; admins/anonymous bypass."""
    if unrestricted:
        return True
    bound = (getattr(srv, "project_id", None) or "").strip()
    return bound == "" or bound == project_id


@router.get("/servers", response_model=list[ServerResponse])
async def list_servers(
    request: Request,
    project_id: str | None = Query(None, description="Filter by project"),
    status_filter: str | None = Query(
        None, alias="status", description="Filter by status"
    ),
) -> list[ServerResponse]:
    """List registered MCP servers, scoped to the caller's project."""
    scope = _caller_scope(request)
    unrestricted = scope.is_admin or scope.anonymous
    store = _get_store()
    servers = store.list_servers(project_id=project_id, status_filter=status_filter)
    return [
        _server_to_response(s)
        for s in servers
        if _server_visible(s, scope.project_id, unrestricted)
    ]


def _refuse_trusted_host_publish_by_non_admin(
    req: ServerRegistrationRequest, scope
) -> None:
    """D-24: trusted-host-only is the site-infrastructure class — admins only."""
    if (req.trust_class or "").strip() == "trusted-host-only" and not scope.is_admin:
        raise_typed(
            PlatformError.mcp(
                "trust_class_denied",
                "trusted-host-only is the site-infrastructure class "
                "(D-24): only admins may publish trusted-host servers.",
            )
        )


def _enforce_registration_scope(
    request: Request, req: ServerRegistrationRequest
) -> ServerRegistrationRequest:
    """Mutation scoping (audit B9 write-path): verified non-admin callers may
    only register servers for their own project; an empty project_id claims
    the caller project rather than the global namespace. Admins and the
    legacy mvp-anonymous path keep full freedom.

    D-24 who-may-publish policy: `trusted-host-only` is the site-
    infrastructure class — admin-only to publish. `local-safe` and
    `front-end` stay project-scoped (any verified caller, own project).
    """
    scope = _caller_scope(request)
    _refuse_trusted_host_publish_by_non_admin(req, scope)
    if scope.is_admin or scope.anonymous:
        return req
    requested = (req.project_id or "").strip()
    if requested and requested != scope.project_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "scope_denied",
                "message": (
                    f"Cannot register MCP servers for project "
                    f"{requested!r}; your project is {scope.project_id!r}."
                ),
            },
        )
    if not requested:
        return req.model_copy(update={"project_id": scope.project_id})
    return req


def _owner_guarded(request: Request) -> bool:
    """Non-admin callers may update only a server row their project owns.

    Names are unique per project (migration 0140), so a project's
    registration writes its own row and never another project's or the
    global one (2026-11-23 hunt #26: the registry-wide upsert let any project
    take them over). The guard stays as a second check on the upsert.
    """
    scope = _caller_scope(request)
    return not (scope.is_admin or scope.anonymous)


def _caller_project(request: Request) -> str | None:
    """The project a by-name lookup resolves for; None for unrestricted callers.

    Names are unique per project (migration 0140): a project caller's name
    reads its own row, else the global one.
    """
    scope = _caller_scope(request)
    return None if scope.is_admin or scope.anonymous else scope.project_id


def _server_by_id_or_name(store, request: Request, server_id_or_name: str):
    if server_id_or_name.startswith("mcp-"):
        return store.get_server(server_id_or_name)
    return store.get_server_by_name(
        server_id_or_name, project_id=_caller_project(request)
    )


def _refuse_credential(name: str, exc: mcp_credentials.MCPCredentialError) -> NoReturn:
    """Named refusal when a server's credential cannot be sealed or opened."""
    logger.warning("MCP server %s: credential refused (%s)", name, exc.reason)
    if exc.reason == mcp_credentials.KEY_UNAVAILABLE:
        raise_typed(
            PlatformError.mcp(
                "sealing_unavailable",
                f"MCP server {name!r}: this UMRS server has no key for stored "
                f"credentials ({mcp_credentials.KEY_HELP}).",
            ),
            cause=exc,
        )
    remedy = "Register the server again with its credential."
    if exc.reason == mcp_credentials.KEY_CHANGED:
        remedy = (
            f"An operator can set {mcp_credentials.KEY_ENV} back to the value that "
            "sealed it (the JWT_SECRET of that time, if the variable was not set). "
            "Otherwise register the server again with its credential."
        )
    raise_typed(
        PlatformError.mcp(
            "credential_unreadable",
            f"MCP server {name!r}: the stored credential cannot be opened "
            f"({exc.reason}). {remedy}",
        ),
        cause=exc,
    )


def _store_register(
    store,
    req: ServerRegistrationRequest,
    owner_guard: bool,
    registered_by: str | None = None,
):
    """Write the registration; typed 400 / 403 / 503 for refused writes."""
    from umrs.shared.venue_placement import PlacementError

    try:
        return store.register_server(
            name=req.name,
            url=req.url,
            version=req.version,
            transport=req.transport,
            description=req.description,
            auth_type=req.auth_type,
            auth_config=req.auth_config,
            metadata=req.metadata,
            tools=req.tools,
            registered_by=registered_by,
            project_id=req.project_id,
            placement=req.placement,
            trust_class=req.trust_class,
            owner_guard=owner_guard,
        )
    except PlacementError as exc:
        # D-19/D-49: undeclared host / bad class map → typed 400 with reason
        raise_typed(PlatformError.mcp("bad_request", str(exc)), cause=exc)
    except mcp_credentials.MCPCredentialError as exc:
        _refuse_credential(req.name, exc)
    except MCPServerOwnershipError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "scope_denied",
                "message": (
                    f"MCP server {req.name!r} is bound to another owner; "
                    "global servers are admin-only."
                ),
            },
        ) from exc


def _record_registration_audit(server, req: ServerRegistrationRequest) -> None:
    """Audit + resource registry emission for a completed registration."""
    from .audit_events import emit_audit
    from .governance import record_resource_created

    emit_audit(
        "mcp.registered",
        project_id=req.project_id or "",
        details={"name": req.name, "url": req.url, "server_id": server.server_id},
    )
    record_resource_created(
        "mcp_servers",
        server.server_id,
        "",
        project_id=req.project_id or "",
        metadata={"name": req.name, "url": req.url},
    )


def _placement_kind(value: Any) -> str:
    """Reduce placement to a closed class; never expose its host or address."""
    if value in ("local", "frontend"):
        return value
    if isinstance(value, str):
        for kind in ("cluster", "cpu", "trusted"):
            if value.startswith(f"{kind}:"):
                return kind
    return "other"


def _record_admission_shadow(request: Request, server) -> None:
    """Best-effort W4a observation; no review, verdict or admission callback."""
    try:
        from umrs.audit.security_events import emit_security

        caller = _caller_scope(request)
        project = (caller.project_id or "").strip()
        emit_security(
            "admission.mcp_registered",
            actor=caller.user_id or "",
            project_id=project,
            scope="project" if project else "system",
            review_id=f"review-{uuid.uuid4().hex}",
            server_id=server.server_id,
            tool_count=len(server.tools),
            trust_class=server.trust_class,
            placement_kind=_placement_kind(server.placement),
            severity="info",
            mode="shadow",
        )
    except Exception:  # noqa: BLE001 — an observer never changes admission (D-2)
        logger.warning("MCP admission telemetry not written")


@router.post(
    "/servers", status_code=status.HTTP_201_CREATED, response_model=ServerResponse
)
async def register_server(
    req: ServerRegistrationRequest,
    request: Request,
) -> ServerResponse:
    """
    Register or update an MCP server.

    A server with the same name in the same project (or the global registry,
    for admins) is updated (upsert); names are unique per project, so a
    project never writes another project's or the global server.
    """
    req = _enforce_registration_scope(request, req)
    by_admin = _caller_scope(request).is_admin

    # SSRF protection: validate URL before storing
    use_allowlist = by_admin or is_global(req)
    _validate_mcp_url(req.url, use_allowlist)
    await _refuse_blocked_resolution(req.url, use_allowlist)

    # Governance: quota check before registration
    from .governance import check_quota

    check_quota(req.project_id or "", "mcp_servers")

    server = _store_register(
        _get_store(),
        req,
        _owner_guarded(request),
        registered_by=ADMINISTRATOR if by_admin else None,
    )
    logger.info("Registered MCP server: %s (id=%s)", server.name, server.server_id)
    _record_registration_audit(server, req)
    _record_admission_shadow(request, server)

    return _server_to_response(server)


@router.get("/servers/{server_id_or_name}", response_model=ServerResponse)
async def get_server(request: Request, server_id_or_name: str) -> ServerResponse:
    """Get an MCP server by ID or name (404-hides servers outside scope)."""
    scope = _caller_scope(request)
    unrestricted = scope.is_admin or scope.anonymous
    store = _get_store()
    try:
        server = _server_by_id_or_name(store, request, server_id_or_name)
    except MCPServerNotFoundError:
        raise_typed(
            PlatformError.mcp("not_found", f"Server not found: {server_id_or_name}")
        )
    if not _server_visible(server, scope.project_id, unrestricted):
        raise_typed(
            PlatformError.mcp("not_found", f"Server not found: {server_id_or_name}")
        )
    return _server_to_response(server)


def _enforce_unregister_scope(store, request: Request, server_id_or_name: str) -> None:
    """Non-admin verified callers may only delete servers bound to their own
    project; global servers are admin-only (B9 write-path)."""
    scope = _caller_scope(request)
    if scope.is_admin or scope.anonymous:
        return
    try:
        server = _server_by_id_or_name(store, request, server_id_or_name)
    except MCPServerNotFoundError:
        return
    bound = (getattr(server, "project_id", None) or "").strip()
    if bound != scope.project_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "scope_denied",
                "message": (
                    "Only your own project's MCP servers can be "
                    "unregistered; global servers are admin-only."
                ),
            },
        )


@router.delete("/servers/{server_id_or_name}")
async def unregister_server(request: Request, server_id_or_name: str) -> dict[str, str]:
    """Unregister an MCP server by ID or name."""
    store = _get_store()
    _enforce_unregister_scope(store, request, server_id_or_name)

    if server_id_or_name.startswith("mcp-"):
        deleted = store.unregister_server_by_id(server_id_or_name)
    else:
        deleted = store.unregister_server(
            server_id_or_name, project_id=_caller_project(request)
        )

    if not deleted:
        raise_typed(
            PlatformError.mcp("not_found", f"Server not found: {server_id_or_name}")
        )

    from .audit_events import emit_audit

    emit_audit("mcp.unregistered", details={"server": server_id_or_name})
    from .governance import record_resource_deleted

    record_resource_deleted("mcp_servers", server_id_or_name)

    return {"status": "unregistered", "server": server_id_or_name}


# =============================================================================
# Tool Routes
# =============================================================================


@router.get("/tools", response_model=list[ToolResponse])
async def list_tools(
    request: Request,
    server: str | None = Query(None, description="Filter by server name"),
) -> list[ToolResponse]:
    """List tools across registered MCP servers visible to the caller."""
    scope = _caller_scope(request)
    unrestricted = scope.is_admin or scope.anonymous
    store = _get_store()
    # By server id: names are unique per project (migration 0140), so a
    # visible global server's name no longer vouches for a foreign
    # project's server of the same name.
    visible_ids = {
        s.server_id
        for s in store.list_servers()
        if _server_visible(s, scope.project_id, unrestricted)
    }
    tools = store.list_tools(server_name=server, visible_server_ids=visible_ids)
    return [
        ToolResponse(
            name=t["name"],
            description=t["description"],
            inputSchema=t["inputSchema"],
            server=t["server"],
        )
        for t in tools
        if t.get("server_id") in visible_ids
    ]


@router.get("/tools/lookup", response_model=ServerResponse | None)
async def lookup_tool_server(
    request: Request,
    tool: str = Query(..., description="Tool name to look up"),
) -> ServerResponse | None:
    """Find which server provides a given tool (one the caller may see)."""
    server = _visible_server_for_tool(request, tool)
    if not server:
        raise_typed(PlatformError.mcp("not_found", f"No server found for tool: {tool}"))
    return _server_to_response(server)


def _visible_server_for_tool(
    request: Request, tool: str, server_name: str | None = None
):
    """The server providing ``tool`` when the caller may see it, else None.

    Lookup and call took no identity: any caller found any project's tool and
    the call went out with that server's stored upstream credentials (H-1,
    2026-10-17). Strict mode now needs identity (401), and a project-bound
    server is visible to its project only, as in the listing (audit B9);
    another project's tool reads as not found.

    The pick runs among the visible servers only (and on ``server_name``
    when the caller names one): a global LIMIT 1 let another project's later
    registration of the same tool name shadow the caller's own (hunt #27).
    """
    scope = _caller_scope(request)
    unrestricted = scope.is_admin or scope.anonymous
    server = _get_store().get_server_for_tool(
        tool,
        server_name=(server_name or "").strip() or None,
        visible_project=None if unrestricted else scope.project_id,
    )
    if server is None:
        return None
    return server if _server_visible(server, scope.project_id, unrestricted) else None


# =============================================================================
# Health
# =============================================================================


@router.get("/health")
async def mcp_health() -> dict[str, Any]:
    """MCP subsystem health check."""
    store = _get_store()
    stats = store.get_stats()
    return {
        "status": "ok",
        "servers": stats["servers"],
        "tools": stats["tools"],
    }


# =============================================================================
# Helpers
# =============================================================================


def _redact_auth_config(auth_config: dict[str, Any] | None) -> dict[str, Any]:
    """Which auth keys a server has, never their values.

    ``auth_config`` holds upstream credentials (``r4 mcp register
    --auth-token`` stores ``{"token": ...}``). Every listing and lookup returns
    a ``ServerResponse``, so returning the dict verbatim disclosed those
    credentials to any caller allowed to list servers.
    """
    return {key: "***" for key in mcp_credentials.key_names(auth_config)}


def _open_credential(server) -> dict[str, Any]:
    """The server's auth config in plaintext: the one place UMRS unseals it."""
    try:
        return mcp_credentials.open_auth_config(
            getattr(server, "auth_config", None),
            project_id=getattr(server, "project_id", None),
            name=server.name,
        )
    except mcp_credentials.MCPCredentialError as exc:
        _refuse_credential(server.name, exc)


def _upstream_auth_headers(server) -> dict[str, str]:
    """The credential UMRS presents when it proxies a tool call.

    Registration stored ``auth_type``/``auth_config`` but the proxy never sent
    them, so a server that requires a credential could not be called through
    UMRS. Convention (r4 ``--auth-token``): ``auth_config["token"]`` is sent as
    ``Authorization: Bearer <token>``; an optional ``auth_config["header"]``
    names a different header that carries the bare token instead. A credential
    that cannot be opened refuses the call; it is never sent without one.
    """
    if (getattr(server, "auth_type", "none") or "none") == "none":
        return {}
    cfg = _open_credential(server)
    token = cfg.get("token") or cfg.get("api_key")
    if not token:
        return {}
    header = cfg.get("header")
    if header:
        return {str(header): str(token)}
    return {"Authorization": f"Bearer {token}"}


def _server_to_response(server) -> ServerResponse:
    """Convert MCPServer dataclass to API response."""
    return ServerResponse(
        server_id=server.server_id,
        name=server.name,
        url=server.url,
        version=server.version,
        transport=server.transport,
        status=server.status,
        description=server.description,
        auth_type=server.auth_type,
        auth_config=_redact_auth_config(server.auth_config),
        metadata=server.metadata,
        registered_by=server.registered_by,
        project_id=server.project_id,
        tools=[
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.input_schema,
            }
            for t in server.tools
        ],
        created_at=_iso(server.created_at),
        updated_at=_iso(server.updated_at),
    )


def _iso(value) -> str | None:
    """ISO text for a timestamp; tolerate a value that already is text."""
    if not value:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


# =============================================================================
# Tool Invocation (moved from Python Gateway)
# =============================================================================


@router.post("/call", response_model=ToolCallResponse)
@router.post("/invoke", response_model=ToolCallResponse)
async def call_tool(
    request: ToolCallRequest,
    http_request: Request,
) -> ToolCallResponse:
    """
    Invoke an MCP tool.

    Looks up which server owns the tool (the named ``server`` when the
    request gives one), then proxies the call directly.
    D-19 call-time trust enforcement: a trusted-host-only server is
    reachable only from its named trusted:<host> venue rail — no such
    rail exists yet (mcp is not in RAIL_GW_FAMILIES either), so every
    existing lane refuses by name rather than approximating. When the
    trusted-host venue lane lands, the rail's venue marker becomes the
    accepted path.
    """
    server = _visible_server_for_tool(http_request, request.tool, request.server)
    if not server:
        raise_typed(PlatformError.mcp("not_found", f"Tool not found: {request.tool}"))
    if (getattr(server, "trust_class", "") or "") == "trusted-host-only":
        _audit_invoke_refused(http_request, server, request.tool, "trust_class_denied")
        raise_typed(
            PlatformError.mcp(
                "trust_class_denied",
                f"Tool {request.tool!r} lives on trusted-host-only server "
                f"{server.name!r}: no trusted:<host> venue rail exists yet "
                "(D-19) — refusing by name, never approximating.",
            )
        )

    logger.info("Invoking tool %s on server %s", request.tool, server.name)
    if _placed_on_frontend(server):
        return await _call_instance(http_request, server, request)

    try:
        result = await _proxy_tool_call(
            server.url,
            server.transport,
            request.tool,
            request.arguments,
            metadata=request.metadata,
            auth_headers=_upstream_auth_headers(server),
            post=functools.partial(
                _post_tool_call_once,
                use_allowlist=allowlist_counts(server),
                private_help=_call_help(server),
            ),
        )
        return ToolCallResponse(
            content=result.get("content", []),
            isError=result.get("isError", False),
            server=server.name,
        )
    except _MCPProxyError as e:
        logger.error("MCP proxy error: %s", e)
        return ToolCallResponse(
            content=[{"type": "text", "text": _call_error_text(server, e)}],
            isError=True,
            server=server.name,
        )


# =============================================================================
# Front-end instances (SH-M2): listing, stop, and the call path
# =============================================================================

#: Stands where a URL is expected; an instance is called at its recorded
#: address (``_post_instance_call_once``), and this name resolves nowhere.
_INSTANCE_URL = "http://instance.invalid"


class InstanceResponse(BaseModel):
    """One front-end instance. Its address is never part of an answer."""

    instance_id: str
    server_id: str
    server: str
    state: str
    attempt: int | None = None
    started_at: str | None = None
    last_check: str = ""


def _placed_on_frontend(server: Any) -> bool:
    return (getattr(server, "placement", "") or "") == "frontend"


def _instance_job_store() -> Any:
    """The job store instances are read through, or 503."""
    from .jobs import get_optional_job_store

    store = get_optional_job_store()
    if store is None:
        raise_typed(PlatformError.mcp("unavailable", "Job store not available"))
    return store


def _server_name(project_id: str, found: mcp_instances.Instance) -> str:
    """The instance's server name: as started, else the registry's."""
    if found.server or not found.server_id:
        return found.server
    from ..mcp.project_scope import resolve_server_for_project

    row = resolve_server_for_project(
        _get_store(), project_id=project_id, server_id=found.server_id
    )
    return str(getattr(row, "name", "") or "")


@router.get("/instances", response_model=list[InstanceResponse])
async def list_instances(
    request: Request, include_terminal: bool = False
) -> list[InstanceResponse]:
    """The caller's live front-end instances, optionally including terminal ones.

    The instance id is the id of its ``mcp_server`` job. Another project's
    instances are never listed, for an admin either.
    # auth: verified
    """
    scope = _caller_scope(request)
    store = _instance_job_store()
    try:
        found = await asyncio.to_thread(
            mcp_instances.project_instances,
            store,
            scope.project_id,
            include_terminal=include_terminal,
        )
    except mcp_instances.InstanceLivenessUnavailable as exc:
        raise_typed(PlatformError.mcp("unavailable", "Job store not available"), cause=exc)
    return [
        InstanceResponse(
            **{**one.public(), "server": _server_name(scope.project_id, one)}
        )
        for one in found
    ]


def _cancel_instance(store: Any, job: Any) -> None:
    """Cancel through the job store; the executor's reaper removes the
    container. An instance that ended already is stopped."""
    from ..jobs.store import InvalidTransitionError
    from ..jobs.workflow_run import cancel_job_and_run

    try:
        cancel_job_and_run(store, job, reason="mcp_instance_stopped")
    except InvalidTransitionError:
        return


@router.delete("/instances/{instance_id}")
async def stop_instance(request: Request, instance_id: str) -> dict[str, str]:
    """Stop an instance of the caller's project (an admin: of any project).

    Another project's instance answers 404, like an unknown id.
    # auth: verified
    """
    scope = _caller_scope(request)
    store = _instance_job_store()
    project = None if scope.is_admin else scope.project_id
    try:
        job = await asyncio.to_thread(
            mcp_instances.project_instance, store, project, instance_id
        )
        await asyncio.to_thread(_cancel_instance, store, job)
    except mcp_instances.InstanceNotFound:
        raise_typed(
            PlatformError.mcp("not_found", f"Instance not found: {instance_id}")
        )
    except Exception as exc:  # noqa: BLE001 - lifecycle store failures fail closed
        raise_typed(
            PlatformError.mcp("unavailable", "Job store not available"), cause=exc
        )

    from .audit_events import emit_audit

    emit_audit(
        "mcp.instance_stopped",
        actor=scope.user_id or "",
        project_id=str(job.project_id or ""),
        details={"instance_id": instance_id},
    )
    return {"status": "stopped", "instance_id": instance_id}


@router.post("/instances/{instance_id}/restart")
async def restart_instance(request: Request, instance_id: str) -> dict[str, str]:
    """Restart an instance through the job store's atomic MCP operation.

    # auth: verified
    """
    scope = _caller_scope(request)
    store = _instance_job_store()
    project = None if scope.is_admin else scope.project_id
    try:
        job = await asyncio.to_thread(
            mcp_instances.project_instance, store, project, instance_id
        )
        await asyncio.to_thread(
            mcp_instances.restart_mcp_instance, store, project, instance_id
        )
    except mcp_instances.InstanceNotFound:
        raise_typed(
            PlatformError.mcp("not_found", f"Instance not found: {instance_id}")
        )
    except mcp_instances.InstanceRestartPending as exc:
        raise_typed(
            PlatformError.mcp(
                "restart_pending",
                "MCP instance restart is already pending; wait for the current "
                "restart to finish before retrying.",
            ),
            cause=exc,
        )
    except Exception as exc:  # noqa: BLE001 - lifecycle store failures fail closed
        raise_typed(
            PlatformError.mcp("unavailable", "Job store not available"), cause=exc
        )

    from .audit_events import emit_audit

    emit_audit(
        "mcp.instance_restarted",
        actor=scope.user_id or "",
        project_id=str(job.project_id or ""),
        details={"instance_id": instance_id},
    )
    return {"status": "restarting", "instance_id": instance_id}


def _refuse_not_running(
    http_request: Request, server: Any, tool: str, reason: str
) -> NoReturn:
    """Typed 409: a front-end server is called at its instance or not at all."""
    _audit_invoke_refused(http_request, server, tool, "instance_not_running")
    raise_typed(
        PlatformError.mcp(
            "instance_not_running",
            f"MCP server {server.name!r} is placed on the front end and has no "
            f"running instance in your project ({reason}). Start one with "
            f"`r4 mcp hatch start {server.name} --placement frontend` (an "
            "mcp_server job: POST /umrs/jobs), then call again. The registered "
            "URL of a front-end server is never called.",
            server=server.name,
            reason=reason,
        )
    )


async def _post_instance_call_once(
    store: Any,
    instance: mcp_instances.Instance,
    session_timeout: aiohttp.ClientTimeout,
    _url: str,
    payload: dict[str, Any],
    tool_name: str,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, Any]:
    """One attempt at the instance's recorded address, and only while the job
    store and podman both still say it is this attempt's (asked every time).
    The address is an IP literal: nothing is resolved, no proxy, no redirect."""
    await asyncio.to_thread(
        mcp_instances.confirm, store, mcp_instances.instance_runtime(), instance
    )
    async with aiohttp.ClientSession(timeout=session_timeout) as session:
        return await _send_tool_call(
            session,
            f"http://{instance.address}/tools/call",
            payload,
            tool_name,
            extra_headers,
        )


async def _call_instance(
    http_request: Request, server: Any, request: ToolCallRequest
) -> ToolCallResponse:
    """Call a front-end server's tool at the caller's project's instance."""
    project = _caller_scope(http_request).project_id
    store = _instance_job_store()
    try:
        instance = await asyncio.to_thread(
            mcp_instances.live_instance, store, project, server.server_id
        )
    except mcp_instances.InstanceLivenessUnavailable as exc:
        _audit_invoke_refused(http_request, server, request.tool, "unavailable")
        raise_typed(
            PlatformError.mcp("unavailable", "Job store not available"), cause=exc
        )
    except mcp_instances.InstanceNotRunning as exc:
        _refuse_not_running(http_request, server, request.tool, exc.reason)
    try:
        result = await _proxy_tool_call(
            _INSTANCE_URL,
            "http",
            request.tool,
            request.arguments,
            metadata=request.metadata,
            auth_headers=_upstream_auth_headers(server),
            post=functools.partial(_post_instance_call_once, store, instance),
        )
    except mcp_instances.InstanceLivenessUnavailable as exc:
        _audit_invoke_refused(http_request, server, request.tool, "unavailable")
        raise_typed(
            PlatformError.mcp("unavailable", "Job store not available"), cause=exc
        )
    except mcp_instances.InstanceNotRunning as exc:
        _refuse_not_running(http_request, server, request.tool, exc.reason)
    except _MCPProxyError as e:
        text = instance.hide(str(e))
        logger.error("MCP proxy error: %s", text)
        result = {"content": [{"type": "text", "text": text}], "isError": True}
    return ToolCallResponse(
        content=result.get("content", []),
        isError=result.get("isError", False),
        server=server.name,
    )


def _audit_invoke_refused(
    http_request: Request, server: Any, tool: str, reason: str
) -> None:
    """ADR-088 W0: one ``mcp.invoke_refused`` row (ids and codes only, never
    the call's arguments or metadata)."""
    from umrs.audit.security_events import emit_security

    try:
        scope = _caller_scope(http_request)
        actor, project = scope.user_id or "", scope.project_id or ""
    except Exception:  # noqa: BLE001 - the refusal stands; the row has no actor
        actor, project = "", ""
    emit_security(
        "mcp.invoke_refused",
        actor=actor,
        project_id=project,
        scope="project",
        server_id=getattr(server, "server_id", ""),
        tool=tool,
        reason=reason,
        trust_class=getattr(server, "trust_class", "") or "",
    )


# =============================================================================
# Tool Discovery + Proxy Helpers
# =============================================================================


class _MCPProxyError(Exception):
    """Error proxying request to MCP server."""


_MCP_DISCOVERY_MAX_BYTES = 1024 * 1024
_JSON_CONTENT_TYPE = re.compile(r"^application/(?:[\w.+-]+?\+)?json")


async def _read_discovery_json(response: aiohttp.ClientResponse) -> Any:
    """Read a bounded discovery body, preserving ``response.json`` semantics."""
    content_type = response.headers.get("Content-Type", "").lower()
    if not _JSON_CONTENT_TYPE.match(content_type):
        raise aiohttp.ContentTypeError(
            response.request_info,
            response.history,
            status=response.status,
            message=(
                f"Attempt to decode JSON with unexpected mimetype: {content_type}"
            ),
            headers=response.headers,
        )

    body = bytearray()
    while len(body) <= _MCP_DISCOVERY_MAX_BYTES:
        chunk = await response.content.read(
            min(65_536, _MCP_DISCOVERY_MAX_BYTES + 1 - len(body))
        )
        if not chunk:
            break
        body.extend(chunk)
    if len(body) > _MCP_DISCOVERY_MAX_BYTES:
        response.close()
        raise ValueError("MCP tool discovery response is too large")

    stripped = bytes(body).strip()
    if not stripped:
        return None
    try:
        encoding = response.get_encoding()
    except RuntimeError:
        # Structured JSON suffixes default to UTF-8, just like application/json.
        encoding = "utf-8"
    return json.loads(stripped.decode(encoding))


async def _discover_server_tools(
    url: str, use_allowlist: bool = False
) -> list[dict[str, Any]]:
    """Try to discover tools from an HTTP MCP server."""
    if not url.startswith("http"):
        return []

    timeout = aiohttp.ClientTimeout(total=5)
    tools_url = f"{url.rstrip('/')}/tools"
    try:
        _validate_mcp_url(url, use_allowlist)
        async with mcp_egress.checked_session(
            timeout, use_allowlist=use_allowlist
        ) as session:
            async with session.get(tools_url, allow_redirects=False) as response:
                if response.status != 200:
                    return []
                payload = await _read_discovery_json(response)
    except Exception:  # noqa: BLE001 — proxy/route degradation is named in the response
        return []

    if isinstance(payload, dict):
        tools = payload.get("tools", [])
    elif isinstance(payload, list):
        tools = payload
    else:
        tools = []

    return [_normalize_tool_def(t) for t in tools if isinstance(t, dict)]


def _normalize_tool_def(tool: dict[str, Any]) -> dict[str, Any]:
    """Normalize MCP tool definitions."""
    normalized = dict(tool)
    if "inputSchema" not in normalized and "parameters" in normalized:
        normalized["inputSchema"] = normalized["parameters"]
    if "parameters" not in normalized and "inputSchema" in normalized:
        normalized["parameters"] = normalized["inputSchema"]
    return normalized


async def _parse_tool_response(
    response: aiohttp.ClientResponse, tool_name: str
) -> dict[str, Any] | None:
    """Parse the JSON-RPC response from a tool call. Returns None for retryable 5xx."""
    if response.status == 200:
        result = await response.json()
        if "result" in result:
            return result["result"]
        if "error" in result:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": result["error"].get("message", "Unknown error"),
                    }
                ],
                "isError": True,
            }
        return result
    if response.status == 404:
        raise _MCPProxyError(f"Tool '{tool_name}' not found on server")
    if response.status >= 500:
        return None  # retryable
    text = await response.text()
    raise _MCPProxyError(f"HTTP {response.status}: {text}")


def _tool_call_headers() -> dict[str, str]:
    """JSON content type + correlation ID propagation (best-effort)."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    try:
        from umrs.server.correlation import get_request_id

        rid = get_request_id()
        if rid:
            headers["X-Request-ID"] = rid
    except Exception:  # noqa: BLE001, S110 — proxy/route degradation is named in the response
        pass
    return headers


async def _post_tool_call_once(
    session_timeout: aiohttp.ClientTimeout,
    url: str,
    payload: dict[str, Any],
    tool_name: str,
    extra_headers: dict[str, str] | None = None,
    *,
    use_allowlist: bool = False,
    private_help: str = _PRIVATE_HELP,
) -> tuple[str, Any]:
    """One proxy attempt.

    Returns ("ok", result) when the tool call succeeded, ("retry", None) for
    a retryable HTTP error. Raises _MCPProxyError on hard failures.
    """
    _validate_mcp_url(url, use_allowlist, private_help)
    async with mcp_egress.checked_session(
        session_timeout, use_allowlist=use_allowlist
    ) as session:
        return await _send_tool_call(session, url, payload, tool_name, extra_headers)


async def _send_tool_call(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    tool_name: str,
    extra_headers: dict[str, str] | None,
) -> tuple[str, Any]:
    """POST the call on ``session`` without following a redirect."""
    async with session.post(
        url,
        json=payload,
        headers={**_tool_call_headers(), **(extra_headers or {})},
        allow_redirects=False,
    ) as response:
        result = await _parse_tool_response(response, tool_name)
        if result is not None:
            return ("ok", result)
        return ("retry", response.status)


def _tool_call_payload(
    tool_name: str, arguments: dict[str, Any], metadata: dict[str, Any] | None
) -> dict[str, Any]:
    params: dict[str, Any] = {"name": tool_name, "arguments": arguments}
    if metadata:
        params["_meta"] = metadata
    return {"jsonrpc": "2.0", "method": "tools/call", "params": params, "id": 1}


async def _proxy_tool_call(
    server_url: str,
    transport: str,
    tool_name: str,
    arguments: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    auth_headers: dict[str, str] | None = None,
    post: Any = None,
) -> dict[str, Any]:
    """Proxy a tool call to the MCP server via HTTP. ``post`` makes one
    attempt (default: the egress-checked ``_post_tool_call_once``)."""
    post = post or _post_tool_call_once
    if transport not in ("http", "sse") and not server_url.startswith("http"):
        raise _MCPProxyError(
            f"Transport '{transport}' not yet supported. Please use HTTP transport."
        )

    url = f"{server_url.rstrip('/')}/tools/call"
    payload = _tool_call_payload(tool_name, arguments, metadata)
    timeout = aiohttp.ClientTimeout(total=_MCP_PROXY_TIMEOUT)
    last_status: Any = "unknown"

    for attempt in range(_MCP_MAX_RETRIES):
        last = attempt >= _MCP_MAX_RETRIES - 1
        try:
            outcome, info = await post(timeout, url, payload, tool_name, auth_headers)
        except aiohttp.ClientError as e:
            if not last:
                await asyncio.sleep(2**attempt)
                continue
            raise _MCPProxyError(f"Connection error: {e}") from e
        if outcome == "ok":
            return info
        last_status = info
        if not last:
            await asyncio.sleep(2**attempt)
            continue
        raise _MCPProxyError(f"HTTP {last_status} after retries")

    raise _MCPProxyError("Max retries exceeded")
