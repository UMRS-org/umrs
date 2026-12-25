---
name: compute
description: Discover models, operate endpoints and jobs, inspect files, and invoke registered MCP tools.
---

# Models, endpoints, jobs, and files

## Models and inference endpoints

1. `model_list` then `model_get` establishes the exact model ID and staged
   state. Models must be staged by UMRS before inference; never download a
   model inside an inference sandbox.
2. `endpoint_list` avoids duplicate provisioning. Provision the selected
   model with `endpoint_provision`, inspect the returned durable job with
   `endpoint_status` / `job_status`, and stop it with `endpoint_stop` when the
   user is finished.
3. Do not connect to vLLM, LiteLLM, or object storage directly. Use the UMRS
   edge and its project-scoped APIs.

## Durable jobs and files

A submitted job is not a successful result. Use `job_status`, `job_list`, and
`job_events`; inspect attempts before declaring a job stuck. `job_retry` and
`job_cancel` act only on explicit IDs.

`job_plan` answers what a job script would use and starts nothing. Its GPU-hour
quote holds only when `estimate_complete` is true. Committing the plan is not
an MCP tool.

`file_list` lists objects in an owned bucket without exposing storage
credentials or presigned URLs.

## Registered MCP extensions

Use `mcp_list_servers` and `mcp_list_tools` before `mcp_invoke`. Supply only
the selected tool's declared JSON arguments. UMRS checks visibility and trust
class and proxies the call with any upstream credential held server-side;
never ask for or forward that credential through the agent.

## Mutation and uncertainty rules

Provisioning, stopping, cancellation, retry, knowledge mutation and arbitrary
registered-tool invocation require an explicit user request and the operator's
`--allow-elevated` flag. Discovery and model download never imply permission
to provision. Inspect a known terminal failure before `job_retry`; never retry
or duplicate an active or ambiguous job.

A queued or disconnected submission is not proof of rejection. Reconcile with
`job_status`, `job_list`, `job_events`, `job_receipt`, or `endpoint_status`
before any new mutation. Do not invent scheduler, memory, image or storage
causes that the responses do not establish. Raw scheduler commands and direct
container, object-store or cross-site access are outside this MCP surface.
