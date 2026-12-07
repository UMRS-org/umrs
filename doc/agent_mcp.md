# UMRS MCP and Agent Skills

UMRS ships an agent-facing MCP stdio server in the `umrs` distribution. It
calls UMRS's authenticated HTTP APIs directly and does **not** import or launch
`r4` or `r4-mcp`. This is separate from `/umrs/mcp/*`, which is UMRS's registry
and outbound proxy for other MCP servers.

## Login and start

A lightweight gateway client is sufficient for every tool exposed by this
adapter; direct ZeroMQ operations of the older CLI still use `client-full`.

```bash
python -m pip install 'umrs[client]'
umrs login <JWT>                 # uses gateway_url and profile from the JWT
umrs ping
umrs-mcp --list-tools
umrs-mcp                         # newline-delimited JSON-RPC on stdio
```

`umrs login` preserves the resolved username and ZMQ metadata in a hybrid
`mode: direct` profile (or `ssh_tunnel` when explicitly selected) alongside
`gateway_url`, so installing `umrs[client-full]` later also enables the legacy
direct client. Login verification itself uses the selected HTTP gateway.
For a token without connection hints, supply `--gateway-url` and, when needed,
`--username`.

The MCP server reads only UMRS-native configuration, in this order:

1. `--gateway-url` / `UMRS_GATEWAY_URL` and `UMRS_API_KEY` (or `UMRS_JWT`);
2. the profile selected by `--profile` / `UMRS_PROFILE` / the current-profile
   pointer, including its sibling `.token` file.

It never needs R4's `sources.json` or `tokens.json`. Do not put a production
JWT in a shared MCP configuration file. Login with `umrs login` and leave the
token in its mode-0600 UMRS profile token file instead.

A generic MCP client configuration is:

```json
{
  "mcpServers": {
    "umrs": {
      "command": "umrs-mcp",
      "args": []
    }
  }
}
```

For a direct UMRS sidecar rather than the authenticated edge, set
`UMRS_API_PREFIX=/umrs` and point `UMRS_GATEWAY_URL` at that sidecar. The
default `/gw` prefix includes the special `/umrs/k2/*` →
`/gw/knowledge/ingest/*` route mapping. `UMRS_MCP_TIMEOUT` controls HTTP
request time in seconds (default 30).

## Tool coverage

The server builds its core tools from the packaged ADR-105
`agent-tools.json` and `agent-openapi.json` contracts. It currently provides
41 explicit tools; there is no unrestricted raw-HTTP or arbitrary-path tool.

| Area | Tools |
|---|---|
| Discovery | `platform_health`, `platform_guide`, `agent_brief` |
| Durable jobs | `job_list`, `job_status`, `job_events`, `job_cancel`, `job_retry` |
| Workflows | `workflow_list`, `workflow_describe`, `workflow_plan`, `workflow_run`, `workflow_trigger`, `workflow_status`, `workflow_wait`, `workflow_results`, `workflow_cancel`, `workflow_upload` |
| Models and endpoints | `model_list`, `model_get`, `endpoint_list`, `endpoint_status`, `endpoint_provision`, `endpoint_stop` |
| Knowledge and RAG | `knowledge_graph_list`, `knowledge_graph_get`, `knowledge_graph_content`, `knowledge_query`, `knowledge_propose`, `knowledge_proposal_list`, `knowledge_proposal_get`, `knowledge_ingest`, `rag_query`, `rag_list_documents`, `rag_get_document` |
| Files | `file_list` |
| Registered extensions | `skill_list`, `skill_get`, `mcp_list_servers`, `mcp_list_tools`, `mcp_invoke` |

The adapter sends `X-R4-Actor: agent`, so UMRS's existing mutation guards apply.
In particular, agent-originated knowledge ingest needs an approved proposal;
there is deliberately no proposal-decision or skill-review tool. Agents
propose, and a person decides outside this adapter.

### Deliberate exclusions

"Agent-accessible" does not mean "every privileged or transport-level route".
The following are not exposed as MCP tools:

- offline administration, account/credential/key minting, secret-broker and
  internal orchestrator routes;
- `workflow_commit`, whose current ADR-105 contract is `companion-only`
  (external MCP has no R4 approval ladder). A `require_plan` project can need
  that companion approval path;
- human decisions, including knowledge-proposal approval and skill review;
- model-selected local-file RAG upload, raw/presigned storage access, and
  direct ZeroMQ data movement. Those remain subject to their own interfaces
  and policy rather than being hidden behind a generic MCP escape hatch.

## Packaged Agent Skills

Four reviewed procedural skills ship inside the UMRS wheel and are available
as MCP resources:

- `umrs://skills/platform`
- `umrs://skills/workflows`
- `umrs://skills/knowledge`
- `umrs://skills/compute`

Agents without MCP resource support can call `platform_guide` with `topic` set
to `platform`, `workflows`, `knowledge`, `compute`, or `all`. Shell users can
inspect the same installed resources without a gateway or credentials:

```bash
umrs-mcp --list-skills
umrs-mcp --show-skill workflows
```

The skills contain procedures rather than static deployment inventories.
Use live tools for models, endpoints, quotas, workflows, graphs, and jobs.

## Local policy and upload confinement

`UMRS_WORKFLOW_POLICY_FILE` is an optional local JSON veto with `defaults`,
`projects`, and `agents` tables over `list`, `describe`, `upload`, `run`,
`status`, `wait`, `results`, and `cancel`. An unreadable or invalid policy
fails `run`, `cancel`, and `upload` closed. This does not replace UMRS's
server-side authorization.

`workflow_upload` reads only a user-designated ZIP under a directory named in
`UMRS_MCP_UPLOAD_ROOTS` (multiple directories use the platform path separator).
Without that variable every upload is refused before opening a file.
`UMRS_MCP_MAX_UPLOAD_BYTES` defaults to 52428800 (50 MiB). Other tools do not
read arbitrary local paths.

Protocol responses and logs never intentionally include the bearer token;
stdout contains only MCP JSON-RPC messages while the server is running.
