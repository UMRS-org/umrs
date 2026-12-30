"""
MCP Server Registry data access layer.

CRUD operations for mcp_servers and mcp_tools tables.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection
from typing import Any, TypeVar

import psycopg2
from psycopg2.extensions import TRANSACTION_STATUS_IDLE

from .credential_seal import SEALED, is_sealed, seal_auth_config, sealed_view
from .models import MCPServer, MCPTool, generate_server_id, generate_tool_id

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Exception classes a dead session raises (Postgres restart, network cut, the
# R-14 idle_in_transaction_session_timeout reaper). Only a session psycopg2
# has marked ``closed`` counts as lost: QueryCanceled, deadlock, serialization
# and lock-timeout errors subclass OperationalError on a live session.
_CONNECTION_LOSS = (psycopg2.OperationalError, psycopg2.InterfaceError)


def _session_lost(conn, exc: BaseException) -> bool:
    return isinstance(exc, _CONNECTION_LOSS) and bool(conn.closed)


class _SessionLost(Exception):
    """Internal: the first attempt's session died before any commit."""


def _json_column(value):
    """JSONB column that may arrive as text (codec-less connections)."""
    return json.loads(value) if isinstance(value, str) else value


class MCPServerStoreError(Exception):
    """Base error for MCP server store operations."""


class MCPServerNotFoundError(MCPServerStoreError):
    """Raised when a server is not found."""


class DuplicateMCPServerError(MCPServerStoreError):
    """Raised when registering a server with a duplicate name."""


class MCPServerOwnershipError(MCPServerStoreError):
    """Raised when a guarded registration would rebind another owner's row.

    Names are unique per project (migration 0140: the key is
    ``(COALESCE(TRIM(project_id), ''), name)``), so a registration only ever
    conflicts with its own project's row; the guard stays as a second check
    on the upsert. Before, names were registry-unique and the upsert rebound
    an existing row to the registering project: any project could take over
    the global or another project's server (2026-11-23 hunt #26).
    """


# Upsert guard: update only a row already bound to the registering project
# (NULL and '' both mean global). Unguarded keeps the admin path's rebind.
_OWNER_GUARD = (
    "WHERE COALESCE(TRIM(mcp_servers.project_id), '') = "
    "COALESCE(TRIM(EXCLUDED.project_id), '')"
)


# The registry key (migration 0140): NULL and '' (and padding) mean global.
_PROJECT_KEY = "COALESCE(TRIM(project_id), '')"


def _name_lookup(name: str, project_id: str | None) -> tuple[str, list[str]]:
    """WHERE + ORDER BY (and params) picking one row for ``name``.

    A project caller sees its own row first, then the global one; another
    project's row with the same name is never picked. ``None`` (admin,
    internal callers) prefers the global row, then the most recent.
    """
    if project_id is None:
        return (
            f"name = %s ORDER BY ({_PROJECT_KEY} = '') DESC, updated_at DESC",
            [name],
        )
    project = project_id.strip()
    where = (
        f"name = %s AND {_PROJECT_KEY} IN ('', %s) ORDER BY ({_PROJECT_KEY} = %s) DESC"
    )
    return where, [name, project, project]


def _tool_lookup_filter(
    tool_name: str, server_name: str | None, visible_project: str | None
) -> tuple[str, list[str]]:
    """WHERE ... ORDER BY + params for ``get_server_for_tool``.

    Tool names collide across servers (e.g. a user's hatch copy of a default
    package), and since migration 0140 a project's server may share its name
    with a global one: the caller's own project's row is picked first, then
    a healthy, most recently registered one (2026-09-25: two stale July
    entries on dead ports shared names with the default set).
    """
    clauses, params = ["t.name = %s"], [tool_name]
    order = "(s.status = 'healthy') DESC, s.updated_at DESC"
    if server_name:
        clauses.append("s.name = %s")
        params.append(server_name)
    if visible_project is not None:
        clauses.append("COALESCE(TRIM(s.project_id), '') IN ('', %s)")
        order = f"(COALESCE(TRIM(s.project_id), '') = %s) DESC, {order}"
        params += [visible_project, visible_project]
    return f"{' AND '.join(clauses)} ORDER BY {order}", params


class MCPServerStore:
    """
    MCP Server Registry data access layer.

    Provides CRUD operations for MCP server and tool registrations.
    """

    def __init__(
        self,
        conn: psycopg2.extensions.connection | None = None,
        *,
        pool: Any | None = None,
    ):
        """``pool`` (preferred): every call borrows its own connection and
        hands it back. ``conn``: a caller-owned connection the store never
        replaces (per-request callers). Writes commit, as they always did; a
        read ends only a transaction it opened itself, so a caller's open
        transaction on ``conn`` (bundle_restore's uncommitted skill stubs)
        is left for the caller to commit or roll back."""
        if conn is None and pool is None:
            raise ValueError("MCPServerStore needs a connection or a pool")
        self.conn = conn
        self._pool = pool

    # -------------------------------------------------------------------------
    # Transaction plumbing
    # -------------------------------------------------------------------------

    def _run(self, work: Callable[[Any], _T], *, write: bool = False) -> _T:
        """Run ``work(cursor)``; a transaction the store opened always ends.

        Live bdrt 2026-09-27: reads never ended their implicit transaction,
        the boot-leased connection sat ``idle in transaction`` until R-14's
        reaper killed it, and GET /umrs/mcp/servers answered 500 ("server
        closed the connection unexpectedly", then "connection already closed"
        on every later call). Now writes commit and reads roll back what they
        opened. A session lost before the commit is dropped and the work
        retried once on a fresh pooled connection (nothing was committed); a
        loss during the commit is raised, never retried (the commit may have
        landed).
        """
        try:
            conn, owned, result = self._attempt(work, retry_on_loss=True)
        except _SessionLost as lost:
            logger.warning(
                "MCP store connection lost (%s); retrying once on a fresh one",
                lost.__cause__,
            )
            conn, owned, result = self._attempt(work, retry_on_loss=False)
        if write:
            self._commit(conn, owned)
        self._release(conn, owned=owned)  # a read's rollback ends its transaction
        return result

    def _attempt(self, work: Callable[[Any], _T], *, retry_on_loss: bool):
        """``(conn, owned, work(cursor))``; on failure ``conn`` is released.

        A lost pooled session raises ``_SessionLost`` when ``retry_on_loss``
        (only ``_run`` sees it); every other failure is raised as-is.
        """
        conn = self._acquire()
        owned = self._owns_transaction(conn)
        try:
            with conn.cursor() as cur:
                return conn, owned, work(cur)
        except BaseException as exc:
            lost = _session_lost(conn, exc)
            self._release(conn, owned=owned)
            if lost and retry_on_loss and self._pool is not None:
                raise _SessionLost from exc
            raise

    def _acquire(self):
        return self._pool.getconn() if self._pool is not None else self.conn

    def _owns_transaction(self, conn) -> bool:
        """A pooled connection is the store's own; a caller's connection only
        while the caller has no transaction open on it."""
        if self._pool is not None:
            return True
        return conn.get_transaction_status() == TRANSACTION_STATUS_IDLE

    def _commit(self, conn, owned: bool) -> None:
        try:
            conn.commit()
        except BaseException:
            self._release(conn, owned=owned)
            raise

    def _release(self, conn, *, owned: bool) -> None:
        """End the store's own transaction; hand a pooled conn back (closed
        when the session is gone, so the pool never reissues it)."""
        broken = bool(conn.closed)
        if owned and not broken:
            try:
                conn.rollback()
            except psycopg2.Error:
                broken = True
        if self._pool is not None:
            self._pool.putconn(conn, close=broken or bool(conn.closed))

    # -------------------------------------------------------------------------
    # Server CRUD
    # -------------------------------------------------------------------------

    def register_server(
        self,
        name: str,
        url: str,
        *,
        version: str = "0.1.0",
        transport: str = "http",
        description: str = "",
        auth_type: str = "none",
        auth_config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        registered_by: str | None = None,
        project_id: str | None = None,
        placement: str = "local",
        trust_class: str = "local-safe",
        owner_guard: bool = False,
    ) -> MCPServer:
        """
        Register or update an MCP server and its tools.

        If a server with the same name exists, it is updated (upsert).
        ``owner_guard`` (every non-admin caller): the update applies only when
        that row is bound to ``project_id``; otherwise nothing is written and
        ``MCPServerOwnershipError`` is raised. The check is part of the
        upsert itself, so a concurrent registration cannot slip between a
        lookup and the write.
        Placement + trust class are validated (D-19/D-49: grammar, declared
        hosts, ADR-061 class map) before any write — a bad placement never
        reaches the registry.
        ``auth_config`` is stored sealed (``credential_seal``); without a sealing
        key ``MCPCredentialError`` is raised and nothing is written.

        Returns:
            The registered MCPServer (``auth_config`` as stored: sealed).
        """
        from umrs.shared.venue_placement import (
            validate_placement,
            validate_trust_class,
        )

        placement = validate_placement(placement)
        trust_class = validate_trust_class(placement, trust_class)
        sealed_config = seal_auth_config(auth_config, project_id=project_id, name=name)
        server_id = generate_server_id()

        def _upsert(cur) -> tuple[Any, list[MCPTool]]:
            # Upsert server
            cur.execute(
                """
                INSERT INTO mcp_servers (
                    server_id, name, version, url, transport, status,
                    description, auth_type, auth_config, metadata,
                    registered_by, project_id, placement, trust_class,
                    created_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, 'healthy',
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, NOW(), NOW()
                )
                ON CONFLICT ((COALESCE(TRIM(project_id), '')), name) DO UPDATE SET
                    version = EXCLUDED.version,
                    url = EXCLUDED.url,
                    transport = EXCLUDED.transport,
                    status = 'healthy',
                    description = EXCLUDED.description,
                    auth_type = EXCLUDED.auth_type,
                    auth_config = EXCLUDED.auth_config,
                    metadata = EXCLUDED.metadata,
                    registered_by = EXCLUDED.registered_by,
                    project_id = EXCLUDED.project_id,
                    placement = EXCLUDED.placement,
                    trust_class = EXCLUDED.trust_class,
                    updated_at = NOW()
                """
                + (_OWNER_GUARD if owner_guard else "")
                + """
                RETURNING server_id, created_at, updated_at
                """,
                (
                    server_id,
                    name,
                    version,
                    url,
                    transport,
                    description,
                    auth_type,
                    json.dumps(sealed_config),
                    json.dumps(metadata or {}),
                    registered_by,
                    project_id,
                    placement,
                    trust_class,
                ),
            )
            row = cur.fetchone()
            if row is None:  # the owner guard refused the update
                raise MCPServerOwnershipError(
                    f"MCP server {name!r} of project {project_id!r} "
                    "is bound to another owner"
                )
            actual_server_id = row[0]

            # Replace tools: delete old, insert new
            cur.execute(
                "DELETE FROM mcp_tools WHERE server_id = %s",
                (actual_server_id,),
            )

            mcp_tools = []
            for tool_def in tools or []:
                tool_name = tool_def.get("name", "")
                if not tool_name:
                    continue
                tool_id = generate_tool_id()
                # Normalize: accept both "inputSchema" and "parameters"
                input_schema = tool_def.get(
                    "inputSchema", tool_def.get("parameters", {})
                )
                tool_desc = tool_def.get("description", "")

                cur.execute(
                    """
                    INSERT INTO mcp_tools (tool_id, server_id, name, description, input_schema)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        tool_id,
                        actual_server_id,
                        tool_name,
                        tool_desc,
                        json.dumps(input_schema),
                    ),
                )
                mcp_tools.append(
                    MCPTool(
                        tool_id=tool_id,
                        server_id=actual_server_id,
                        name=tool_name,
                        description=tool_desc,
                        input_schema=input_schema,
                    )
                )
            return row, mcp_tools

        row, mcp_tools = self._run(_upsert, write=True)
        actual_server_id, created_at, updated_at = row[0], row[1], row[2]
        return MCPServer(
            server_id=actual_server_id,
            name=name,
            url=url,
            version=version,
            transport=transport,
            status="healthy",
            description=description,
            auth_type=auth_type,
            auth_config=sealed_config,
            metadata=metadata or {},
            registered_by=registered_by,
            project_id=project_id,
            placement=placement,
            trust_class=trust_class,
            tools=mcp_tools,
            created_at=created_at,
            updated_at=updated_at,
        )

    def get_server(self, server_id: str) -> MCPServer:
        """
        Get a server by ID.

        Raises:
            MCPServerNotFoundError: If server not found.
        """

        def _select(cur, plaintext: list[str]) -> MCPServer:
            cur.execute(
                """
                SELECT server_id, name, version, url, transport, status,
                       description, auth_type, auth_config, metadata,
                       registered_by, project_id, placement, trust_class,
                       created_at, updated_at
                FROM mcp_servers WHERE server_id = %s
                """,
                (server_id,),
            )
            row = cur.fetchone()
            if not row:
                raise MCPServerNotFoundError(f"Server not found: {server_id}")

            server = self._row_to_server(row, plaintext)
            server.tools = self._get_tools_for_server(cur, server_id)
            return server

        return self._read_servers(_select)

    def get_server_by_name(
        self, name: str, *, project_id: str | None = None
    ) -> MCPServer:
        """
        Get a server by name, as ``project_id`` sees it.

        Names are unique per project (migration 0140): a project caller gets
        its own row, else the global one; ``None`` prefers the global row.

        Raises:
            MCPServerNotFoundError: If server not found.
        """
        where, params = _name_lookup(name, project_id)

        def _select(cur, plaintext: list[str]) -> MCPServer:
            cur.execute(
                f"""
                SELECT server_id, name, version, url, transport, status,
                       description, auth_type, auth_config, metadata,
                       registered_by, project_id, placement, trust_class,
                       created_at, updated_at
                FROM mcp_servers WHERE {where}
                LIMIT 1
                """,
                params,
            )
            row = cur.fetchone()
            if not row:
                raise MCPServerNotFoundError(f"Server not found: {name}")

            server = self._row_to_server(row, plaintext)
            server.tools = self._get_tools_for_server(cur, server.server_id)
            return server

        return self._read_servers(_select)

    def list_servers(
        self,
        project_id: str | None = None,
        status_filter: str | None = None,
    ) -> list[MCPServer]:
        """List all registered servers, optionally filtered."""
        conditions = []
        params: list = []

        if project_id is not None:
            conditions.append("project_id = %s")
            params.append(project_id)
        if status_filter is not None:
            conditions.append("status = %s")
            params.append(status_filter)

        where = ""
        if conditions:
            where = "WHERE " + " AND ".join(conditions)

        def _select(cur, plaintext: list[str]) -> list[MCPServer]:
            cur.execute(
                f"""
                SELECT server_id, name, version, url, transport, status,
                       description, auth_type, auth_config, metadata,
                       registered_by, project_id, placement, trust_class,
                       created_at, updated_at
                FROM mcp_servers {where}
                ORDER BY name
                """,
                params,
            )
            servers = [self._row_to_server(row, plaintext) for row in cur.fetchall()]

            # Load tools for each server
            for server in servers:
                server.tools = self._get_tools_for_server(cur, server.server_id)

            return servers

        return self._read_servers(_select)

    def unregister_server(self, name: str, *, project_id: str | None = None) -> bool:
        """
        Unregister a server by name. Tools are cascade-deleted.

        ``project_id`` deletes only that project's own row (never the global
        one or another project's); ``None`` deletes the row
        ``get_server_by_name(name)`` resolves (the global one first).

        Returns:
            True if deleted, False if not found.
        """
        if project_id is None:
            where, params = _name_lookup(name, None)
            where = (
                f"server_id = (SELECT server_id FROM mcp_servers WHERE {where} LIMIT 1)"
            )
        else:
            where, params = (
                f"name = %s AND {_PROJECT_KEY} = %s",
                [name, project_id.strip()],
            )

        def _delete(cur):
            cur.execute(
                f"DELETE FROM mcp_servers WHERE {where} RETURNING server_id",
                params,
            )
            return cur.fetchone()

        if self._run(_delete, write=True):
            logger.info("Unregistered MCP server: %s", name)
            return True
        return False

    def unregister_server_by_id(self, server_id: str) -> bool:
        """
        Unregister a server by ID.

        Returns:
            True if deleted, False if not found.
        """

        def _delete(cur):
            cur.execute(
                "DELETE FROM mcp_servers WHERE server_id = %s RETURNING name",
                (server_id,),
            )
            return cur.fetchone()

        row = self._run(_delete, write=True)
        if row:
            logger.info("Unregistered MCP server: %s (id=%s)", row[0], server_id)
            return True
        return False

    def update_status(self, server_id: str, status: str) -> None:
        """Update a server's status."""

        def _update(cur) -> None:
            cur.execute(
                """
                UPDATE mcp_servers SET status = %s, updated_at = NOW()
                WHERE server_id = %s
                """,
                (status, server_id),
            )

        self._run(_update, write=True)

    def reseal_plaintext_credentials(self) -> int:
        """Seal the credentials rows still hold in plaintext; how many it sealed.

        Raises ``MCPCredentialError`` without a sealing key (nothing changes).
        ``updated_at`` stays: tool lookups order by it. A row another session
        is writing is skipped. If that session is an older UMRS version, the
        row ends up in plaintext; the next read of it seals it
        (``_read_servers``).
        """

        def _reseal(cur) -> int:
            cur.execute(
                """
                SELECT server_id, name, project_id, auth_config FROM mcp_servers
                WHERE auth_config <> '{}'::jsonb
                  AND (auth_config -> 'umrs_sealed') IS NULL
                FOR UPDATE SKIP LOCKED
                """
            )
            sealed = 0
            for server_id, name, project_id, stored in cur.fetchall():
                config = _json_column(stored)
                if not config or is_sealed(config):
                    continue
                envelope = seal_auth_config(config, project_id=project_id, name=name)
                cur.execute(
                    "UPDATE mcp_servers SET auth_config = %s WHERE server_id = %s",
                    (json.dumps(envelope), server_id),
                )
                sealed += 1
            return sealed

        return self._run(_reseal, write=True)

    # -------------------------------------------------------------------------
    # Tool queries
    # -------------------------------------------------------------------------

    def list_tools(
        self,
        server_name: str | None = None,
        visible_server_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        List tools, optionally filtered by server name and visible server ids.

        Returns list of tool dicts with server name attached.
        """
        visible_ids = (
            None if visible_server_ids is None else list(visible_server_ids)
        )
        if visible_ids is not None and not visible_ids:
            return []

        def _select(cur) -> list[dict[str, Any]]:
            clauses = []
            params: list[Any] = []
            if server_name:
                clauses.append("s.name = %s")
                params.append(server_name)
            if visible_ids is not None:
                clauses.append("s.server_id = ANY(%s)")
                params.append(visible_ids)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            cur.execute(
                f"""
                SELECT t.name, t.description, t.input_schema, s.name as server_name,
                       s.server_id
                FROM mcp_tools t
                JOIN mcp_servers s ON t.server_id = s.server_id
                {where}
                ORDER BY t.name
                """,
                params,
            )
            return [
                {
                    "name": row[0],
                    "description": row[1],
                    "inputSchema": row[2]
                    if isinstance(row[2], dict)
                    else json.loads(row[2]),
                    "server": row[3],
                    "server_id": row[4],
                }
                for row in cur.fetchall()
            ]

        return self._run(_select)

    def get_server_for_tool(
        self,
        tool_name: str,
        *,
        server_name: str | None = None,
        visible_project: str | None = None,
    ) -> MCPServer | None:
        """Find which server provides a given tool.

        ``server_name`` pins the server (tool names collide across servers;
        ``mcp.<server>.<tool>`` names one). ``visible_project`` limits the
        candidates to global servers and that project's own before the pick:
        a later registration of the same tool name by another project used to
        win the global LIMIT 1 and the caller's own tool read as not found
        (2026-11-23 hunt #27). ``None`` keeps the unrestricted lookup.
        """
        where, params = _tool_lookup_filter(tool_name, server_name, visible_project)

        def _select(cur, plaintext: list[str]) -> MCPServer | None:
            cur.execute(
                f"""
                SELECT s.server_id, s.name, s.version, s.url, s.transport, s.status,
                       s.description, s.auth_type, s.auth_config, s.metadata,
                       s.registered_by, s.project_id, s.placement, s.trust_class,
                       s.created_at, s.updated_at
                FROM mcp_servers s
                JOIN mcp_tools t ON t.server_id = s.server_id
                WHERE {where}
                LIMIT 1
                """,
                params,
            )
            row = cur.fetchone()
            if not row:
                return None

            server = self._row_to_server(row, plaintext)
            server.tools = self._get_tools_for_server(cur, server.server_id)
            return server

        return self._read_servers(_select)

    # -------------------------------------------------------------------------
    # Stats
    # -------------------------------------------------------------------------

    def get_stats(self) -> dict[str, int]:
        """Get registry statistics."""

        def _select(cur) -> dict[str, int]:
            cur.execute("SELECT COUNT(*) FROM mcp_servers")
            server_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM mcp_tools")
            tool_count = cur.fetchone()[0]
            return {"servers": server_count, "tools": tool_count}

        return self._run(_select)

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _read_servers(self, select: Callable[[Any, list[str]], _T]) -> _T:
        """A read of server rows; credentials it met in plaintext are then sealed.

        An older UMRS version on the same database can write one after this
        server's boot sealed the table. The read answers even if that fails.
        A caller's own connection is never written to.
        """
        plaintext: list[str] = []
        result = self._run(lambda cur: select(cur, plaintext))
        if plaintext and self._pool is not None:
            self._seal_after_read()
        return result

    def _seal_after_read(self) -> None:
        try:
            sealed = self.reseal_plaintext_credentials()
        except Exception as exc:  # noqa: BLE001 — the read itself succeeded
            logger.warning(
                "MCP credentials found in plaintext were not sealed: %s",
                type(exc).__name__,
            )
            return
        if sealed:
            logger.warning(
                "Sealed the credentials of %d MCP server(s) found in plaintext: "
                "an older UMRS version may still write to this database",
                sealed,
            )

    def _row_to_server(self, row, plaintext: list[str]) -> MCPServer:
        """Convert a database row to MCPServer.

        The id goes to ``plaintext`` when the row holds an unsealed credential
        that this server's key can seal.
        """
        stored = _json_column(row[8])
        auth_config = sealed_view(stored, project_id=row[11], name=row[1])
        if stored and not is_sealed(stored) and auth_config[SEALED]:
            plaintext.append(row[0])
        metadata = _json_column(row[9])
        return MCPServer(
            server_id=row[0],
            name=row[1],
            version=row[2],
            url=row[3],
            transport=row[4],
            status=row[5],
            description=row[6] or "",
            auth_type=row[7],
            auth_config=auth_config,
            metadata=metadata or {},
            registered_by=row[10],
            project_id=row[11],
            # Every server SELECT returns the same 16 columns in this order
            # (_SERVER_COLUMNS). 2026-09-25: the mapper read created_at from
            # the placement slot (list/get -> 500 on .isoformat()) and the
            # call-time lookup had no trust_class column, so D-19's
            # trusted-host-only refusal could never fire.
            placement=row[12] or "local",
            trust_class=row[13] or "local-safe",
            created_at=row[14],
            updated_at=row[15],
        )

    def _get_tools_for_server(self, cur, server_id: str) -> list[MCPTool]:
        """Get all tools for a server."""
        cur.execute(
            """
            SELECT tool_id, server_id, name, description, input_schema, created_at
            FROM mcp_tools WHERE server_id = %s ORDER BY name
            """,
            (server_id,),
        )
        tools = []
        for row in cur.fetchall():
            input_schema = row[4]
            if isinstance(input_schema, str):
                input_schema = json.loads(input_schema)
            tools.append(
                MCPTool(
                    tool_id=row[0],
                    server_id=row[1],
                    name=row[2],
                    description=row[3] or "",
                    input_schema=input_schema or {},
                    created_at=row[5],
                )
            )
        return tools
