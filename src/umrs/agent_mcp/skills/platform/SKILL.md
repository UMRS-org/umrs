---
name: umrs-platform
description: Discover and operate UMRS through its native MCP tools without R4.
---

# UMRS platform

Use the live tool inventory and `agent_brief`; do not infer deployment state
from static documentation. The JWT and gateway URL come from
`umrs login <JWT>`, the selected UMRS profile, or the MCP process environment.
Never ask a model to print or return the token.

## Start here

1. Call `platform_health` for connectivity.
2. Call `agent_brief` with the active project when a brief is needed.
3. Discover the relevant resources before acting: `model_list`,
   `endpoint_list`, `workflow_list`, `knowledge_graph_list`, `skill_list`, or
   `mcp_list_servers` / `mcp_list_tools`.
4. Use the narrowest tool for the operation. Durable UMRS job state is
   authoritative; do not create a local job database or scheduler.

The MCP resources `umrs://skills/workflows`, `umrs://skills/knowledge`, and
`umrs://skills/compute` contain task procedures. `platform_guide` returns the
same material to agents that expose tools but not MCP resources.

Server-side authorization is authoritative. The optional
`UMRS_WORKFLOW_POLICY_FILE` is a local veto, not a privilege grant.
