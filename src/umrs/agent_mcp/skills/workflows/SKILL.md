---
name: workflows
description: "Discover, inspect, plan, run, monitor, and cancel registered UMRS workflows through the portable MCP surface. Use for workflow parameters, execution results, durable job linkage, timeouts, retries, and workflow refusals."
license: Apache-2.0
metadata:
  author: UMRS
  version: "1.0"
---

# UMRS workflows

Operate registered workflows through the configured user-and-site-specific MCP process. Never assume a workflow exists or that another site provides an equivalent one.

## Discover before acting

1. Use MCP schema discovery for every operation before constructing its arguments.
2. Call `workflow_list` to find registered workflows available to this user and site. Select only an exact returned name or durable identifier.
3. Call `workflow_describe` and inspect its actual description, parameter schema, step graph, and requirements. Do not infer accepted parameters from the workflow name or from the example reference.
4. Use `workflow_plan` to inspect the proposed execution when planning is available. Planning is safe; it does not start the workflow.
5. After an execution exists, use `workflow_status` and `workflow_results` for execution state and outputs, and `job_list`, `job_status`, or `job_events` for linked durable-job details.

Preserve returned execution and job identifiers verbatim. Do not substitute a display name, an array position, or an identifier seen at another site.

## Run only with explicit elevation

`workflow_run` and `workflow_cancel` require the user's explicit request for that exact mutation and an adapter explicitly started with `--allow-elevated`. Before a run, confirm the returned workflow identity, validate parameters against its discovered schema, and review the plan. Call the run operation once and retain every returned durable identifier.

`require_plan` does not imply that execution is available: the plan may be readable while the run operation remains disabled or refused. A plan is not a signed grant and is not permission to execute.

Never model-set signed `grant`, `intent`, or `signature` fields. If the trusted host flow has not supplied required signed material, stop and report that execution is unavailable.

`workflow_commit` is not exposed. When ordinary plan/commit applies, the only supported completion for a saved run plan is to hand its exact standalone envelope to the human operator for `umrs-mcp workflow commit PLAN_FILE`. The agent must not execute that command or answer its prompt; TTY confirmation is not independent human proof, and intent/grant/own-account work stays in the trusted ADR-112 flow. Creating, updating, approving, or committing workflow definitions remains unsupported through this MCP surface. Only `workflow_upload` can submit a user-designated ZIP, only with explicit elevation, and only beneath `UMRS_MCP_UPLOAD_ROOTS`; the agent does not choose other local paths. The bundle reference is explanatory material for an authorized external authoring process, not permission to upload.

## Queues, timeouts, and failures

- A queue wait, client timeout, disconnected response, or stale status does not prove that a run was rejected or that a job disappeared. Never submit a duplicate run in response.
- Reconcile uncertainty with `workflow_status`, `job_list`, `job_status`, and `job_events` using durable identifiers. Report what those reads establish and what remains unknown.
- Read actual error fields and events before diagnosing a failure. Do not convert a generic timeout into a claim about memory, scheduler capacity, model availability, or user error.
- `job_retry` is elevated and requires the same explicit user request and `--allow-elevated` gate. Retry only a known durable job after inspecting its terminal failure and confirming that a new attempt is wanted. Never retry an ambiguous or active job.
- `job_cancel` is also elevated. Do not cancel a job as a cleanup guess or as a workaround for a slow queue.

Any typed refusal ends the attempted action. Stop, report the refusal code and message, and never bypass it through another tool, direct sidecar access, raw scheduler commands, or another site.

## Portable bundle reference

For a site-neutral example of workflow structure, explicit dependencies, parameters, and limited templating, read [the portable workflow bundle example](references/workflow-bundle.md). It cannot establish what a deployed workflow accepts; current discovery and server responses remain authoritative.
