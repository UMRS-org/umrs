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

The MCP server reads its configuration in this order:

1. `--gateway-url` / `UMRS_GATEWAY_URL` and `UMRS_API_KEY` (or `UMRS_JWT`);
2. the profile selected by `--profile` / `UMRS_PROFILE` / the current-profile
   pointer, including its sibling `.token` file;
3. without a token there, the unexpired login that R4 stored on this computer
   (`login_profile` in R4's `sources.json`, then `tokens.json`), only when that
   login was made for the same address.

R4 is not needed. Its files are read when they exist and are never written. Do not put a production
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
request time in seconds (default 30, maximum 600). The gateway must use HTTPS
except on loopback, and credential-bearing URLs are refused.
`UMRS_MCP_OUTPUT_CHAR_BUDGET` bounds each tool result (default 32000).

## Tool coverage

The server builds its core tools from the packaged 23-operation ADR-105/124
`agent-tools.json` and `agent-openapi.json` contracts plus reviewed native
operations. It provides 33 safe tools by default and 44 tools when started
with `--allow-elevated` (also available as `UMRS_MCP_MAX_RISK=elevated`).
There is no unrestricted raw-HTTP or arbitrary-path tool. Local risk exposure
is not authorization: the user must request the specific mutation and UMRS
remains authoritative.

| Area | Tools |
|---|---|
| Discovery | `platform_health`, `platform_guide`, `agent_brief` |
| Durable jobs | `job_list`, `job_status`, `job_events`, `job_receipt`, `job_plan`, `job_cancel`, `job_retry` |
| Workflows | `workflow_list`, `workflow_describe`, `workflow_executions`, `workflow_plan`, `workflow_run`, `workflow_trigger`, `workflow_status`, `workflow_wait`, `workflow_results`, `workflow_cancel`, `workflow_upload` |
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
- `workflow_commit` and `job_commit` as generic MCP tools; the contract marks
  commit `companion-only`. An ordinary saved workflow plan can instead be
  reviewed and committed once through the separate human CLI below; it does not
  accept a `job_plan` result. Signed intent, grants,
  own-account execution and all other delegation stay in the trusted ADR-112
  path; `require_plan` alone is not execution authorization;
- human decisions, including knowledge-proposal approval and skill review;
- model-selected local-file RAG upload, raw/presigned storage access, and
  direct ZeroMQ data movement. Those remain subject to their own interfaces
  and policy rather than being hidden behind a generic MCP escape hatch.

## Packaged Agent Skills

Four reviewed procedural skills ship inside the UMRS wheel and are available
through the finalized MCP Skills extension and as backward-compatible MCP
resources:

- `umrs://skills/platform`
- `umrs://skills/workflows`
- `umrs://skills/knowledge`
- `umrs://skills/compute`

The stdio server advertises `io.modelcontextprotocol/skills` through
`server/discover` for protocol version `2026-07-28`. `skills/list` returns each
skill's YAML frontmatter and a manifest of every packaged file, including its
`skill://<name>/<path>` URI, raw-byte SHA-256 digest, and byte size.
`skills/get` retrieves the skill manifest; read each listed file through
`resources/read`. Only files in the packaged skill trees are readable, and
directory reads are not advertised. Modern requests carry the 2026-07-28
protocol and client metadata, and their results carry the negotiated protocol
version and current response envelopes. The older `initialize`,
`umrs://skills/*`, `platform_guide`, and export interfaces remain available
with their legacy response shapes.

Agents without MCP resource support can call `platform_guide` with `topic` set
to `platform`, `workflows`, `knowledge`, `compute`, or `all`. Shell users can
inspect the same installed resources without a gateway or credentials:

```bash
umrs-mcp --list-skills
umrs-mcp --show-skill workflows
umrs-mcp skills list
umrs-mcp skills export /explicit/destination/skills
```

The exporter uses the same four directory names as the MCP resources and
refuses to overwrite existing skill directories. It never edits agent
configuration automatically. The skills contain procedures rather than static
deployment inventories; use live tools for models, endpoints, quotas,
workflows, graphs, and jobs.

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
Successful and failed HTTP tool calls use the same structured envelope:
`ok`, `http_status`, `platform_error_code`, `request_id`, and `result` or
`error`. Oversized responses become bounded `response_too_large` errors and
retain bounded durable execution/job identifiers for reconciliation. Network
failures are not retried. Redirects are returned as errors without being
followed, so they cannot turn a one-shot POST into another authenticated GET.

## Human-only saved-plan commit

Save only the MCP `structuredContent` object from a successful `workflow_plan`
call as `PLAN_FILE`, not the complete MCP response wrapper or only its result.
Then ask the human operator—not the agent—to run:

```bash
umrs-mcp workflow commit PLAN_FILE
```

The exact envelope contains `ok`, `http_status`, `platform_error_code`,
`request_id`, and `result`. The CLI validates its complete
`WorkflowPlanResponse`, bounds the input file, and refuses duplicate keys,
non-finite numbers, contradictory mirrored fields, expired or malformed plans,
and every non-null result/signed `grant_id`. It requires explicit
`requires_intent: false`; intent and grant flows are not implemented here.
Additional signed extension fields are preserved, while no signing or
delegation inputs become generic MCP or CLI arguments.

Both stdin and stderr must be TTYs. The review on stderr includes the full
canonical signed object, complete digest and plan id, expiry, unverified
request and intent/grant metadata, and every informational step as escaped
JSON. The only accepted response is `COMMIT <full-digest>`; there is no force
or `--yes` bypass. Expiry is checked before and after confirmation. A refusal,
EOF or pre-dispatch interrupt sends no HTTP request.

After confirmation one request posts `signed`, `digest`, and `auto: false`.
HTTP status zero, 5xx and post-dispatch interruption report
`outcome_unknown: true` with the plan id because acceptance may have occurred.
There is no retry. Reconcile through safe reads before another mutation.
TTY confirmation is only a local process boundary, not human authentication or
a server-recorded approval; UMRS's HMAC verification, re-resolution and
admission remain authoritative.
