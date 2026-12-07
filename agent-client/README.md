# UMRS MCP + Agent Skills

`umrs-mcp` is the standalone, per-user MCP adapter for the authenticated UMRS
HTTP control plane. It lets MCP-compatible agents inspect and, when explicitly
enabled, operate UMRS without installing R4.

The package also carries four curated, text-only Agent Skills: `umrs`,
`umrs-workflows`, `umrs-hpc`, and `umrs-knowledge`.

## Security and scope

- One process serves one user and one gateway/site. Use separate MCP entries for
  separate sites; there is no cross-site failover.
- Credentials come only from `UMRS_GATEWAY_TOKEN`. They are never accepted as a
  tool argument and are hidden from configuration reprs.
- The gateway URL must use HTTPS except for loopback development.
- Safe operations are exposed by default. `--allow-elevated` opts into the
  manifest's elevated operations, including direct workflow trigger and cancel.
  This is local exposure filtering, not authorization: the gateway and UMRS
  remain authoritative.
- The MCP manifest never exposes `workflow_commit` or `job_commit`; agent-provided
  HPC signing fields, raw job submission, multipart upload and automatic
  cross-site routing are also excluded. `workflow_plan` remains non-mutating.
- A project with `require_plan` can refuse direct `workflow_run`. A saved plan
  can instead be committed through the separate interactive CLI below, never
  through an MCP tool, replan, direct trigger or client-side approval database.
- Responses are size-bounded. Network failures are not retried, so a timeout
  cannot cause an automatic duplicate submission.
- This first release is stdio-only and has no shared daemon, SSE listener,
  streamable-HTTP listener, MCP Tasks implementation, job store or scheduler.

## Run

Python 3.11 or newer is required.

```bash
export UMRS_GATEWAY_URL='https://<public-edge-host>/<site>'
export UMRS_GATEWAY_TOKEN='<per-user-token>'
umrs-mcp
```

Configure the agent to launch that command over stdio with both environment
variables set. Do not put the token in the command arguments or a checked-in
configuration file.

To include elevated operations, launch with:

```bash
umrs-mcp --allow-elevated
```

## Interactively commit a saved workflow plan

This is a separate human-only CLI flow, not an MCP operation:

```bash
umrs-mcp workflow commit /explicit/path/plan.json
```

Save only the standalone `structured_content` object returned by
`workflow_plan` as JSON. Its exact top-level keys are `ok`, `http_status`,
`platform_error_code`, `request_id`, and `result`; the successful envelope has
`ok: true`, `http_status: 200`, `platform_error_code: null`, and a complete
`WorkflowPlanResponse` in `result`. Do not save the full MCP `CallToolResult`
wrapper, only `result`, or only the `signed`/`digest` pair. Duplicate JSON keys,
non-finite numbers, malformed/truncated responses, contradictory mirrored
fields, oversized files, and expired plans are refused. The complete baseline
signed field set (`project_id`, `user_id`, `workflow_name`, `version`,
`source_sha256`, `parameters`, `input_files`, `lane`, `partition`, `account`,
`gpu_steps`, `max_wall_seconds`, `max_gpu_hours`, `expires_at`) is required;
additional signed extension fields are preserved. Missing, non-boolean, or true
`requires_intent`, and every non-null `result.grant_id` or `signed.grant_id`,
are refused before TTY interaction or HTTP. An absent grant id is treated the
same as an explicit null; neither absence nor null is evidence of trusted
exclusion from intent or grant handling.

Both stdin and stderr must be interactive TTYs. The CLI writes the review to
stderr: the full canonical `signed` object, full digest and plan id, expiry, the
unverified envelope request id, explicitly unverified intent/grant metadata,
and every step as a JSON-escaped informational quote. Steps are not
independently covered by the digest. There is no `--yes`, force flag, or
environment approval bypass. The one accepted response is
`COMMIT <full-digest>`; EOF, a mismatch, interruption during confirmation, or
expiry after the review sends no request. After confirmation the CLI posts
exactly once with `{"signed": ..., "digest": ..., "auto": false}` to the
escaped workflow commit route. Gateway JSON envelopes are printed to stdout.
HTTP status zero, every HTTP 5xx response, and interruption after request
dispatch report `outcome_unknown: true` and the plan id; HTTP 5xx output also
preserves the typed platform error code and request id. These outcomes are
uncertain because UMRS might have accepted the dispatch. No retry or alternate
submission path is attempted, so reconcile through safe reads before any later
submission. Post-dispatch interruption exits with status 130.

Security limits:

- Requiring an interactive TTY is a local process boundary, **not human
  authentication**. Saved envelope metadata is untrusted, and even the
  digest-covered values are not server-verified merely because they appear in
  the review. `requires_intent: false` and null/absent grant ids are only
  editable file assertions. Client-side envelope flags and grant checks cannot
  enforce trust against malicious editing or prove that own-account intent or
  grant semantics do not apply. This client does not verify HMAC or import the
  server: UMRS's HMAC verification, re-resolution, identity, and admission
  checks remain authoritative.
- `require_plan` requires a mandatory plan; it is not independent proof of a
  human decision. Likewise, `auto: false` does not create an approval record.
  Anyone able to call the bearer-authenticated HTTP commit endpoint can bypass
  this local CLI, so this flow must not be described or audited as
  server-recorded human approval.
- Baseline own-account `requires_intent` execution without the grant protocol
  and every grant-based delegation remain exclusively in the trusted ADR-112
  flow. The generic CLI implements neither protocol; editing its unverified
  flags to false/null does not make either case a supported generic commit.

## Export the curated skills

```bash
umrs-mcp skills list
umrs-mcp skills export /explicit/destination/skills
```

The exporter refuses to overwrite existing skill directories. Install or point
the exported files at your agent's skill location according to that agent's
documentation; this package does not edit agent configuration automatically.

## Development

From the UMRS repository:

```bash
uv run --locked --project agent-client --extra dev pytest agent-client/tests
uv run --locked --project agent-client ruff check agent-client/src agent-client/tests
for skill in umrs umrs-workflows umrs-hpc umrs-knowledge; do
  uv run --locked --project agent-client agentskills validate "agent-client/src/umrs_mcp/skills/$skill"
done
```

The generated contract files under `src/umrs_mcp/contracts/` are byte-exact
mirrors of the root UMRS agent contract. They are not a second catalog and must
not be edited independently.
