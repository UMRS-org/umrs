# umrs-protocol changelog

Error codes are append-only: a code is retired before it is removed, and
removals happen only at a major version (see `errors.py`).

## Unreleased

### Added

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
- `intake.server_lane_refused` (403): an upload record whose `origin` says
  `lane: "server"`. Only the transfer worker may say so, and no caller is
  one yet (`POST /umrs/uploads/manifests`).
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
  `workflows.plan_stale`.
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
