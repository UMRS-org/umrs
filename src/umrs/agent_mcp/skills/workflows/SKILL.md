---
name: umrs-workflows
description: Inspect, upload, run, monitor, and cancel durable UMRS workflows.
---

# Workflow operations

1. `workflow_list` → `workflow_describe` to find the exact workflow and its
   input schema. Do not invent workflow names or parameters.
2. For costly runs, use `workflow_plan` first. A project with `require_plan`
   may reject direct `workflow_run`; the ADR-105 approval/credential-ladder
   `workflow_commit` remains intentionally excluded from external MCP. Tell
   the user when that project requires the companion approval path.
3. Start with `workflow_run` (or the `workflow_trigger` alias), then use
   `workflow_status` or `workflow_wait`. Fetch outputs with
   `workflow_results`. Use `job_list`, `job_status`, and `job_events` for
   durable execution facts rather than assuming success from acceptance.
4. Cancel only an identified in-flight execution with `workflow_cancel`.

## Upload a workflow bundle

Use `workflow_upload` only for a user-designated ZIP archive. The native MCP
adapter refuses arbitrary local paths: set `UMRS_MCP_UPLOAD_ROOTS` on the MCP
process to the allowed directory or directories. Verify the uploaded schema
with `workflow_describe` before running it.

Do not fabricate local files, model paths, partitions, reservations, or
credentials. The server validates every mutation and remains authoritative.
