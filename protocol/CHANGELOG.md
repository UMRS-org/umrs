# umrs-protocol changelog

Error codes are append-only: a code is retired before it is removed, and
removals happen only at a major version (see `errors.py`).

## Unreleased

### Changed

- `POST /umrs/files/presign` and `/presign/batch` sign a download URL for at
  most 900 seconds, the maximum of `POST /umrs/files/download-capability`,
  which supersedes them for downloads. A longer or omitted `ttl_sec` is cut,
  not refused; the answer's `ttl_sec` and `expires_at` are the ones in force.
  Before, the limit was 86400 and the default 3600. Upload URLs keep both.
  `expires_at` now ends in `Z` alone (it was `+00:00Z`, which is not ISO 8601).
  No code is added.

### Added

- HPC gate version 6 (`hpc_gate.py`, `GATE_VERSION = "6"`; ADR-141, ADR-112).
  A new gate file is a gate release: every person runs `r4 hpc add` again, and
  `r4 hpc profile` after the site's profile gains a `build` block.
  - A third signed message type, the **build** (`validate_build`), under its
    own SSHSIG namespace `umrs-build-v1@<domain>` (`namespace("build", …)`).
    `allowed_signers_line` now lists four namespaces, so only an account
    enrolled with this gate can verify a build. It is sent through the
    existing verb: `submit <wd> build` with stdin
    `{"build": {"payload", "signature"}}` and exactly that key; the answer is
    `{"job_id", "wd", "step": "build", "log_head", "build_id"}`. `VERBS` and
    `hello` are unchanged in shape. A build envelope submitted as another
    step refuses `wrong_step`. The name is not reserved: an intent may still
    have a step called `build`, and the two never meet (the `type` constant,
    the signature namespace and the ids differ).
  - The build's fields are closed and typed (`BUILD_SYSTEMS`,
    `BUILD_COMPILERS`, module names with a version, a fixed set of flag
    forms, defines without reserved names, targets); none reaches an `#SBATCH`
    line. `render_build_script` runs every command of the build, the site's
    module code included, inside an unprivileged user, mount, pid, net and ipc
    namespace (bubblewrap, else util-linux `unshare`) whose root is an
    allow-list: the person's home and the gate's work directory are absent,
    the source is read-only, one build directory is writable and there is no
    network. Each launch tests the namespace before its command; when no
    namespace can be made the job ends with exit 78 and the fixed line
    "no isolated build namespace could be made…; nothing of the build ran".
    The job closes every descriptor above 2 before each launch and the
    namespace's self-test refuses one that is still open; the fallback binds
    no terminal device and starts each stage in its own session.
  - `src.sha256` lists each file as `<sha256>  ./<path>`, and no segment of a
    manifest path or of `source_dir` may start with `-`. The reserved define
    names now include the remaining ways to choose a program (`PATH`, `LD_*`,
    `*_CC`, `CMAKE_LINKER`, `CMAKE_*_COMPILE_OBJECT`, `CMAKE_MODULE_PATH`, …),
    and no flag may start with `-fplugin`.
    A stage that fails is a result (`reply/output.json`, `outcome: failed`),
    not a failed job.
  - Site profile: one optional key `build`
    (`enabled`, `isolation`, `module_init`, `ro_trees`, `partitions`). A
    profile without it validates as before and offers no build.
    `module_init` names the resolved regular file (a link refuses
    `profile_unsafe`: declare its target) and must lie under `/usr`, `/etc`
    or a declared `ro_trees` entry, the only places the namespace shows. `/`
    is never a tree.
  - One new gate refusal, appended to `REFUSALS`: `build_not_offered`.
  - The intent body (and a grant's run spec) has a new **required** key
    `plan_digest`: 64 lower-case hex digits, or `""` for a run started without
    a plan. The gate records it: every `submit ok` log detail ends with
    ` plan=<digest>` or ` plan=-`. An intent signed before the redeploy has no
    such key and cannot start a further step on a version 6 gate.
  - Failure messages of the job scripts name a node by its index in the
    allocation (`on node <SLURM_NODEID>`), never by its host name;
    `SLURM_NODEID` is carried through the job's clean environment.
- `resources` is a known step key (`KNOWN_STEP_KEYS`): a step's typed
  resource topology (ADR-139 D-3: `node_count`, `gpus_per_node`,
  `ranks_per_node`, `cpus_per_task`, `launcher`, `parallelism`). The server
  validates it (`umrs.pipeline_sdk.topology`); the upload check no longer
  warns about the key. No code is added.
- `POST /umrs/knowledge/redactions` (admin only) shows, or with
  `dry_run: false` and `confirm` makes, the redaction of one artifact, node or
  person's identifier in a project. It answers existing codes:
  `knowledge_guard.forbidden` (403), `.conflict` (409, the confirmed dry run no
  longer holds), `.not_found` (404), `.unavailable` (503) and
  `knowledge2.bad_request` (400). `POST /umrs/knowledge/upload` now answers
  `knowledge_guard.conflict` (409) for bytes that were erased from the project,
  and `knowledge_events` has the new type `redacted`. No code is added.
- `jobs.plan_invalid`, `jobs.plan_mismatch`, `jobs.auto_commit_refused`,
  `jobs.plan_required` (403), `jobs.plan_expired`, `jobs.plan_stale` (409) and
  `jobs.policy_unavailable` (503): the refusals of `POST /umrs/jobs/plan` and
  `/umrs/jobs/commit`, which plan and start one `hpc_script` job as the
  workflow routes do. In a project with `require_plan` set, `POST /umrs/jobs`
  with an `hpc_script` (as the job or a fan-out child) and a reproduce
  that can run one again are now refused with `jobs.plan_required`; other projects and job types
  see no change.
- `mcp.instance_not_running` (409): `POST /umrs/mcp/call` (and `/invoke`) to a
  server registered with `placement: frontend` now goes only to the running
  instance of the caller's project, at the address UMRS recorded when it
  started that instance. Without one the call is refused with this code; the
  registered `url` of such a server is no longer called. New routes
  `GET /umrs/mcp/instances` (the caller's project's instances; the instance id
  is the `mcp_server` job id; no address) and
  `DELETE /umrs/mcp/instances/{id}` (cancels that job; another project's id
  is `mcp.not_found`, 404).
- the `hosts.*` and `enroll.*` families: agent hosts (`/umrs/hosts`, ADR-098
  D-5), off by default (`hosts.agent_api_disabled`, 404). A refused host token
  is a 401 that names the reason: `hosts.host_token_required`,
  `hosts.host_token_invalid`, `hosts.host_token_expired`,
  `hosts.host_token_replayed`, `hosts.host_unenrolled`. Also
  `hosts.bad_request` (400), `hosts.not_registered` (404, no heartbeat yet),
  `hosts.body_too_large` (413) and `hosts.unavailable` (503, no site database
  or the hosts janitor does not run). A heartbeat token is signed for that use
  and one body; any other token there is `hosts.host_token_invalid`. A refused
  enrollment is `enroll.token_invalid`, `enroll.token_used` or
  `enroll.token_expired` (401), `enroll.key_invalid` (400) or
  `enroll.already_enrolled` (409).
- `mcp_workflow_template` and `mcp_workflow_convert` (ADR-136, F-31-I1 items 1
  and 2): a strict reader for MCP-contributed workflow templates (closed
  manifest, package archive, three digest pins, signature) and a pure converter
  to the R4 authoring DAG and the UMRS `workflow.json`. The caller supplies the
  Ed25519 check and the trusted keys; without them a template is refused.
  **A converted workflow cannot run yet:** its step adapter
  (`umrs.pipeline_sdk.templates.mcp_step:MCPStep`, item 3) and its registration
  (item 4) do not exist. Those items must also apply the defaults of
  `parameter_schema`: nothing does so today, and a parameter with a default may
  fill a required argument. No route and no platform error code is added.
- the `sources.*` family: external data sources (`/umrs/sources`, ADR-131).
  Besides the usual `unauthorized` (401), `bad_request` (400), `forbidden`
  (403), `not_found` (404), `conflict` (409), `unavailable` (503) and
  `failure` (500): `sources.server_lane_off` (409, the site has no `sources`
  setting), `sources.kind_not_allowed` and `sources.host_not_allowed` (409,
  the setting does not list the kind or the exact host),
  `sources.sealing_unavailable` (503, the server has no transfer recipient
  key; nothing is stored unsealed), `sources.client_lane_source` (409, an
  import asked of a source the client fetches),
  `sources.server_lane_unavailable` (503, the import was valid and allowed
  but no transfer worker runs on this server, or it does not answer) and
  `sources.remote_failed` (502, the transfer worker could not read the
  source).
- an upload record (`GET /umrs/uploads/manifests/{id}`) that was `verifying`
  now ends as `aborted`, with the reason in `error_note`, when its object was
  deleted before it was verified, as it did for a replaced one. No code is
  added.
- `knowledgegraphs.conflict` (409): the access list of a graph changed while
  `PUT /umrs/knowledge/graphs/{graph_id}/access` was judged; nothing is
  written. `PUT /umrs/scientific-catalogs/{catalog_id}/access` answers
  `scientificcatalogs.conflict` (409, existing code) in the same case.
- `mcp.sealing_unavailable` (503): the server has no key for stored MCP
  credentials. `POST /umrs/mcp/servers` stores nothing, and a tool call to a
  server with a credential is not sent. `mcp.credential_unreadable` (409): the
  stored credential does not open with the server's key; the message says
  `sealing_key_changed` (put the former key back, or register the server
  again) or `sealed_value_invalid` (register the server again with its
  credential).
- `intake.server_lane_refused` (403): an upload record whose `origin` says
  `lane: "server"`. Only the transfer worker may say so, and no caller is
  one yet (`POST /umrs/uploads/manifests`).
- `selection.input_verifying` (409, `Retry-After`): a trigger or a commit
  selected objects the server has not hashed yet (`legacy` or `pending`). It
  queued their `OBJECT_VERIFY` jobs, or found the caller's own still open, and
  started no run. The error's `details` hold `retryable`,
  `retry_after_seconds`, `unverified`, `not_queued` and `verify_jobs`
  (`job_id`, `bucket`, `key`); send the same selection again when they ended.
  One request covers at most 100 objects and the bytes one run may stage.
  Before, this was `selection.input_unverified`, which now means: a plan or an
  intent proposal (they queue nothing), a `mismatch`, a server that could
  not queue, or an object version whose verification failed three times. In
  that last case nothing is queued, there is no `Retry-After`, and `details`
  hold `retryable: false` and `failed_jobs` (`job_id`, `bucket`, `key`,
  `reason`, `failures`); an `OBJECT_VERIFY` submitted by hand still settles it.
  Before that, a `verify_jobs` entry carries `last_failure` (`job_id`,
  `reason`, `failures`). In a project with `require_plan`, a trigger answers this code
  before `workflows.plan_required` while its objects are not verified. A
  selection that is too large is refused `selection.too_large` before any
  object is verified.
- the `selection.*` family (ADR-115 D-7): the refusals of a workflow's
  `selection` block and of the objects a run selects, on
  `POST /umrs/workflows/upload` (`selection.invalid_declaration`, 400) and on
  `.../trigger`, `.../plan`, `.../commit` and `.../intent-proposal`:
  `selection.invalid`, `selection.manifest_reserved`, `selection.refs_required`,
  `selection.duplicate_ref`, `selection.extension_refused` (400),
  `selection.bucket_denied` (403), `selection.object_missing` (404),
  `selection.input_unverified`, `selection.input_changed`,
  `selection.digest_mismatch`, `selection.stem_collision`,
  `selection.chunked_unavailable`, `selection.input_batch_unavailable` (409),
  `selection.too_many_items`, `selection.too_large` (413). A commit whose
  selected objects changed since the plan is the existing
  `workflows.plan_stale`. Since slice S8 the server runs `mode: "chunked"`
  and expands `{"input_batch": id}`: `selection.chunked_unavailable` now
  means a run under the caller's own HPC account or a server without the
  durable job store, `selection.input_batch_unavailable` that the upload
  records cannot be read. `selection.input_changed` also means that a key of
  an input batch no longer holds the uploaded bytes, and
  `selection.too_many_items` that a selection names more than 10,000 objects.
  A repeated commit of a run already accepted answers that run, not
  `hpcaccess.budget_exceeded`.
- `auth.<reason>` for the refusal words of a bearer token (`auth.wrong_site`,
  `auth.expired`, `auth.bad_signature`, ...; all 401) and
  `auth.idp_keys_unavailable` (503), the one that did not judge the token
  (ADR-137). A refusal without such a word keeps its code.
- the `login.*` family: the refusals of the login issuer (ADR-137), listed in
  UMRS `doc/login_issuer.md`.
- `files.intake_prefix_reserved` (409): `POST /umrs/files/upload` named a key
  under `intake/`; that area is written only through an upload record
  (`POST /umrs/uploads/manifests`), whose bytes the server verifies (ADR-115
  O-8). `POST /umrs/uploads/lookup` (new) adds no code: a bucket the caller
  may not use is `files.bucket_denied` (403), more than 1000 items is the
  request-validation 422.
- `intake.part_sha256_mismatch` (400), `intake.part_too_large` (413),
  `intake.part_size_mismatch` (400) and `intake.store_unavailable` (503): a
  relay part (`PUT /umrs/uploads/manifests/{id}/parts/{n}`) whose bytes do
  not hash to its `X-Part-SHA256` header, that is larger than the record's
  part size, whose size is not the one its position needs, or that the object
  store did not take; nothing is recorded for the part.
- `intake.transfer_mode_not_allowed` (409): the upload asked for a transfer
  mode (`relay` or `direct`) the site's `data_transfer` setting does not
  allow; the server never switches it to another mode
  (`POST /umrs/uploads/manifests`).
- `files.direct_not_configured` (409): the site allows `direct` transfer but
  names no object store address for clients, so no download capability is
  issued and the client downloads through the relay
  (`POST /umrs/files/download-capability`). `POST /umrs/files/presign`,
  `/presign/batch` and the capability route answer the existing
  `intake.transfer_mode_not_allowed` on a site that does not allow `direct`.
- `files.pipeline_unavailable` (503): the server that answered runs no object
  pipeline, or could not record the request
  (`GET /umrs/buckets/{bucket}/status`, `POST /umrs/buckets/{bucket}/ready`).
- `files.pipeline_not_configured` (409): the pipeline does not index the
  bucket: it has no settings for it, or the caller's project keeps its objects
  in another store (`POST /umrs/buckets/{bucket}/ready`, as the next two).
- `files.object_list_invalid` (400): the object list is empty, too long,
  repeats a key or holds a key the server would have to change.
- `files.object_mismatch` (409): an object is missing from the store or has
  another size than declared; nothing was started.
- `files.pipeline_settings_invalid` (400): the modality, model or task is not
  on the server's list; the answer names the allowed ones
  (`PUT /umrs/buckets/{bucket}/pipeline`, `POST /umrs/buckets`, as the next).
- `files.pipeline_in_config_file` (409): a user config file configures the
  bucket and wins; nothing was changed.
- `result_manifest`: `ResultManifest` (`schema_version` 1) and its parts. It
  describes what a run produced as references to native files: bucket, key,
  ETag, size, media type, role and checksum state. UMRS answers it at
  `GET /umrs/workflows/executions/{execution_id}/manifest`.

### Changed

- `GET /umrs/quota/units` gained `disk_reserved_bytes`: the bytes the caller's
  open intake uploads hold. `POST /umrs/files/upload` and
  `POST /umrs/knowledge/upload` now count them, so `quota.disk_bytes_exceeded`
  (existing code) is answered when `disk_bytes.current` plus
  `disk_reserved_bytes` plus the upload is over `disk_bytes.limit`.
- the status of a fan-out parent (`GET /umrs/jobs/{id}`, any job type) stays
  `running` until every child has ended; before, it was `failed` at the first
  failed child. A child whose dependency failed or was cancelled is
  `cancelled`, and `spec._fan_out.cancelled` says why (`by`: `request`,
  `parent` or `dependency`, and `reason`). `POST /umrs/jobs/{id}/cancel` on a
  parent that is `all_complete` answers 409 `jobs.conflict`, and so does
  `/retry` or `/reproduce` on a child whose dependency failed or was
  cancelled.
- `/retry` and `/reproduce` give a job its whole budget of tries again.
  `attempt_no` still counts up, so it may exceed `desired_max_attempts`; an
  attempt that does not count has `metrics.not_counted`.
- `scientificcatalogs.forbidden` (403, existing code) now also answers
  `PUT /umrs/scientific-catalogs/{catalog_id}/access` when an added entry
  reaches outside the catalog's project and the caller is neither the project
  owner nor an admin, or the project's `data_class` is not `non_sensitive`
  (ADR-118 D-8), as `knowledgegraphs.forbidden` does for graphs. The answer to
  a successful change gained `effective_readers`, and a catalog row gained
  `access_confirmed`: the entries the project owner or an admin set while the
  project was `non_sensitive`.
- A shared Scientific Catalog grants read on the member graphs of its own
  project (ADR-118 D-3), so graph reads that answered
  `knowledgegraphs.not_found` now answer 200 for its readers. Readers outside
  the project need an entry in `access_confirmed`; it is empty for lists stored
  before migration 0169, so those open no graph outside the project until the
  owner or an admin sends the list again.
  `proposals.forbidden` (403, existing code) answers
  `POST /umrs/knowledge/graphs/{graph_id}/proposals` from a caller who reads
  the graph only through a catalog. `effective_readers` of
  `PUT /umrs/knowledge/graphs/{graph_id}/access` gained `catalogs`.
- `DELETE /umrs/knowledge/artifacts/{id}` and `DELETE /umrs/rag/documents/{id}`
  follow the contributor and owner rule (ADR-118 D-4). No code is added.
  - A project writer who did not add the artifact, and is not the project
    owner or an admin, gets the existing `knowledge_guard.forbidden` (403)
    with `error: "delete_not_contributor"` in its detail.
  - A contributor who shares the artifact with others gets 200 with
    `deleted: false`: only their contribution was removed, and the artifact is
    still there. A client that prints "deleted" on any 200 must read the field.
  - `counts` gains `contributions`.
- `GET /umrs/k2/artifacts` may list an untraced contribution (`user_id: ""`)
  beside the attributed ones: adding the same bytes no longer replaces it.
  Attributed contributions come first.
- work routes for agent hosts (ADR-098 D-3, still behind
  `hosts.agent_api_disabled`): `POST /umrs/hosts/claim`, `/report` and
  `/ack-stop`. Each takes a host token signed for that route and that body and
  spends it; a second use is `hosts.host_token_replayed`, a token of another
  route `hosts.host_token_invalid`. New codes: `hosts.host_draining` and
  `hosts.host_down` (409, a claim from a host that is not active),
  `hosts.assignment_not_found` (404, also for an assignment of another host
  or site), `hosts.assignment_conflict` (409, a report on an assignment that
  was never claimed) and `hosts.stop_not_requested` (409).

## 0.3.0 — 2026-11-30

### Retired

- `pipelines.*` (`not_found`, `forbidden`, `conflict`, `bad_spec`,
  `rag_profile_not_found`) and `verification.*` (`unavailable`, `forbidden`,
  `bad_request`) move to the new `RETIRED_CODES` registry (DEC-H10, decision
  record 2026-11-24). Their routes were deleted in hardening H-10.1
  (2026-10-18), so no current UMRS raises them.
  - `known_error_codes()`, the live catalog, no longer lists them.
  - They stay decodable: `PlatformError.from_dict` accepts them,
    `decodable_error_codes()` maps them to their old status, and
    `is_retired(code)` names them. A self-hosted UMRS that upgrades later can
    still send them to a newer client.
  - The `PlatformError.pipelines` and `PlatformError.verification` factories
    stay until removal; no server module may call them
    (`tests/test_retired_codes.py`).

### Scheduled removal

- **1.0:** `RETIRED_CODES`, `PIPELINES_ERRORS`, `VERIFICATION_ERRORS` and the
  two factories are deleted (`RETIRED_CODES_REMOVED_IN = "1.0"`;
  `test_removal_is_scheduled_for_protocol_1_0` fails a 1.0 version that still
  carries them).
