# UMRS Access Control

This document describes the current access-control boundary in UMRS. In the
full R4 platform, the Gateway is the external authentication and policy
boundary. UMRS receives either Gateway-verified headers or MVP/testing
parameters, then enforces ownership and project scoping in the relevant API
handlers.

## Current Identity Sources

| Surface | Current source | Strict mode behavior |
|---|---|---|
| Endpoint and file APIs | `X-Verified-Project-ID` from Gateway, or `X-Project-ID` in MVP mode | `UMRS_AUTH_MODE=strict` requires the Gateway-verified project header |
| Job APIs | `X-User-ID` + `X-Verified-Project-ID`, or query params in MVP mode | `UMRS_AUTH_MODE=strict` requires Gateway-verified caller identity |
| Model registry APIs | `user_id`, `is_admin`, and `project_memberships` query params | Still an MVP/test surface; Gateway should wrap external access |
| ZMQ/control commands | `AuthContext` from UMRS shared auth helpers | Command-level role checks apply |

Authoritative implementation files:

- `src/umrs/shared/auth.py` for roles, admin/service/user checks, admin tokens,
  and XDG config helpers.
- `src/umrs/shared/isolation.py` for path and project isolation helpers.
- `src/umrs/api/endpoints.py` and `src/umrs/api/files.py` for project header
  extraction and strict-mode fallback behavior.
- `src/umrs/api/jobs.py` for `CallerIdentity` and durable-job ownership checks.
- `src/umrs/api/models.py` for model registry access contexts and model policy
  enforcement.

## Gateway Boundary

External clients should call the Platform Gateway, not UMRS directly. Gateway
adds user authentication, project membership validation, rate limiting, audit
logging, and policy checks before forwarding to UMRS.

UMRS still exposes direct HTTP/ZMQ surfaces because they are needed for local
development, harness validation, and trusted operator workflows. In shared
deployments, those surfaces should be bound to trusted networks or reached
through SSH tunnels and Gateway routes.

## Resource Ownership

### Jobs

Every durable job carries `project_id` and `user_id`. Non-admin callers can
read, list, cancel, or retry only jobs they own, unless the endpoint explicitly
allows an operator/admin action.

Current job checks live in `src/umrs/api/jobs.py`:

```python
CallerIdentity.can_access_job(job)
_enforce_job_access(caller, job, action)
```

### Models

The model registry supports system, project, and user scopes. Access checks are
handled by the model registry store and API layer. Model staging and downloads
are submitted as durable `MODEL_DOWNLOAD` jobs; inference containers do not
download models at runtime.

Key files:

- `src/umrs/api/models.py`
- `src/umrs/model_registry/`
- `src/umrs/jobs/model_download.py`
- `src/umrs/jobs/model_download_state.py`

### Files and Presigned URLs

UMRS owns S3/MinIO object access. File APIs validate project-scoped keys before
issuing presigned URLs. External clients should upload through Gateway HTTP;
presigned URLs are for controlled internal/runtime access, especially compute
nodes that need S3 access without holding MinIO credentials.

Key files:

- `src/umrs/api/files.py`
- `src/umrs/shared/storage/`

## Compute Isolation

UMRS orchestrates Mini-RiVault jobs through the selected backend
(`slurm-podman`, Kubernetes, or Compose). The execution authority is selected
once for each job and must not change during the job lifecycle.

Current safeguards:

- Mini-RiVault inference jobs set `TRANSFORMERS_OFFLINE=1` and
  `HF_HUB_OFFLINE=1`.
- Egress proxy environment is injected into Mini-RiVault launches.
- Direct Slurm network blocking is a site infrastructure requirement; see the
  parent repo's `docs/EGRESS_INFRASTRUCTURE.md`.
- Slurm/Podman launch defaults are declared by each external `site.yaml`; the generic starting point is `deploy/templates/login-node/site.yaml`
  and `src/umrs/orchestrator/site_profiles/rccs-cloud.yaml`.

## Where a Project's Data May Go for Inference

*Added 2026-12-24.*

Every project has a `data_class`, `sensitive` by default. A sensitive project
uses the site's own models. It reaches a public provider only when the
provider's host is on one of two lists:

- the site's institutional list (`UMRS_INSTITUTIONAL_PROVIDER_HOSTS`), kept by
  the operator for every project;
- the project's own list (table `project_allowed_providers`, migration 0164),
  kept by the project's owner or an admin.

The owner changes the project's list with
`PATCH /umrs/projects/{project_id}`, body
`{"action": "allow_provider", "host": "api.example.com"}` or
`{"action": "remove_provider", "host": "api.example.com"}`. A member is
refused (403). Each change writes an audit event, `project.provider_allowed`
or `project.provider_removed`, with the actor, the project and the host.
`GET /umrs/projects/{project_id}` returns the list as `allowed_providers`.

Rules for an entry:

- It is one exact host name or a global IP address. A wildcard, a user name
  or password, and a scheme other than http(s) are refused, and so are
  `localhost`, single-label names and internal addresses.
- A port is not part of an entry: `api.example.com:8443` is stored as
  `api.example.com` and covers every port of that host.
- The match is exact. A subdomain, a parent domain, an IP address for the
  same name, a trailing dot, another spelling or a look-alike name does not
  match.

The list does not change the class. External literature search and every
other use of the class behave as for any sensitive project.

Every server check asks one function,
`umrs.shared.project_providers.project_allows_host`: lease creation
(`api/infer_leases.py`), the three checks of the inference proxy
(`infer_proxy/app.py`) and the registry route
(`shared/endpoint_locality.py`). The list is read on every request, so a
removal applies to the next request, also on a lease issued earlier. A list
that cannot be read allows nothing.

## External Data Sources

*Added 2026-12-24.*

A data source is a place outside UMRS that files are imported from, such as a
WebDAV server. Every kind uses one record (table `data_sources`, migration
0165) and the routes under `/umrs/sources`.

| Route | What it does |
|---|---|
| `POST /umrs/sources` | Connect a source. |
| `GET /umrs/sources` | List the sources the caller may use. |
| `GET /umrs/sources/{id}` | Read one source. |
| `DELETE /umrs/sources/{id}` | Disconnect a source. |
| `POST /umrs/sources/{id}/import` | Ask the server to import files from a source. |

Who owns a source:

- A `user` source belongs to the caller who connected it. Nobody else sees it,
  an admin included.
- A `project` source belongs to the caller's verified project. Its members see
  and use it. Only the project's owner or an admin connects or disconnects it.
- A source the caller may not see answers 404, the same as a missing one.

A source has a lane:

- `server`: the site's transfer worker fetches from the remote. The source may
  hold a credential.
- `client`: the researcher's own machine fetches and uploads. The source holds
  no credential; a create that sends one to a client-lane source is refused.

The site decides what its server may reach, in `site.yaml`:

```yaml
sources:
  kinds:
    webdav:
      hosts:
        - files.site-a.example          # port 443
        - files.site-b.example:8443     # this port only
```

- Without the block the server lane is off: a server-lane create and every
  import answer 409 `sources.server_lane_off`.
- An entry is one exact host, with an optional port (443 when omitted). A
  wildcard, a network wider than one address, a scheme, a path and a user
  name refuse to load.
- A source matches only when its host and port are an entry's, as written. A
  kind or host that is not listed answers 409 `sources.kind_not_allowed` or
  `sources.host_not_allowed`.
- A source's `base_url` is `https`, with no user name, password, query or
  fragment.

How a credential is kept:

- It is sent once, in the create body (`credential`: a `username` with a
  `password`, or a `token`).
- The API process seals it with the public key in
  `UMRS_TRANSFER_SEAL_PUBKEY_B64` before it stores anything. Only the transfer
  worker holds the private key, so the API process cannot read a stored
  credential. This key must not be the inference key (`UMRS_SEAL_PUBKEY_B64`).
- Without the key a create that carries a credential answers 503
  `sources.sealing_unavailable`, and nothing is stored.
- No route returns a credential. No log line or audit event carries one. A
  refused create names the fields at fault and never repeats a value.
- Disconnecting a source erases its sealed credential.

The API process never contacts a source. Browsing a source
(`GET /umrs/sources/{id}/tree`) and fetching from it belong to the transfer
worker, a process of its own (`python -m umrs.transfer`):

| Setting | Process | Meaning |
|---|---|---|
| `UMRS_TRANSFER_SEAL_PUBKEY_B64` | both | the public half of the transfer keypair |
| `UMRS_TRANSFER_UNSEAL_PRIVKEY_PATH` | worker only | file with the private half; the worker does not start when it does not match |
| `UMRS_TRANSFER_TOKEN_PATH` | both | file with the shared secret (32 characters or more) |
| `UMRS_TRANSFER_URL` | server | where the worker answers on the internal network |
| `UMRS_TRANSFER_HOST`, `UMRS_TRANSFER_PORT` | worker | listen address (default `127.0.0.1:8445`) |

The worker also needs the server's database, object store and site settings.
Under a login role of its own, that role needs `umrs_transfer` (migration
0167: read of `data_sources`, the sealed columns included), read and write of
the intake upload, provenance, disk ledger and job tables, and read of the
schema version, session policy and project storage tables. Publish its port
to no user. Without `UMRS_TRANSFER_URL` and the secret, an import and a tree
read answer 503 `sources.server_lane_unavailable` and nothing is queued.

`POST /umrs/sources/{id}/import` answers 202 with a parent job that has one
`source_import` job per file, so a file that failed retries alone. The parent
is `running` until every file has ended; then it is `failed` if one failed,
else `cancelled` if one was cancelled, else `all_complete`. Cancelling
the parent cancels the files that have not ended, also after some have
failed; retrying it runs the failed and cancelled files again, and no other.
Retrying one file sets the parent back to `running`, unless the parent itself
was cancelled: that stays until the parent is retried. A retry gives a file
all its tries again. A server restart does not use up a try of a file that
still waited for the worker (up to 20 restarts). A file
lands under `prefix`, or under `intake/<kind>/<source name>` when none is
named, and keeps its remote path. No other route makes such a job, for admins
either. The server hands a file over when the worker has a free slot, and
checks at that moment that the job's owner may still write the destination
bucket. Only a definite "no" fails the file. When the check has no answer (the
database or a project's storage binding is away), the files wait: that user's
files in that project are not checked again for 15 seconds, and other users'
imports go on. The pause doubles while that user's checks stay without an
answer, up to 4 minutes. After two users in a row without an answer, no file
is checked for 15 seconds. While files of more than one user wait, a user holds
at most half of the worker's slots and the users take turns; a user who waits
alone may hold them all. The server hands the worker identifiers only. The worker reads the job and the source itself
and checks again:

- the job is still running this attempt, and the source is still its owner's
  or their project's. A removal from the project after the import was queued
  is not seen here: cancel the import;
- the source is server-lane and the site lists its kind and host now;
- the owner's web policy (session policy rules) does not rule the host out;
- each connection is `https` to that one host and port, read-only, to an
  address checked just before. A listed name must resolve to public addresses
  only; an internal server is listed by its address. Loopback, link-local and
  metadata addresses are always refused, and no redirect is followed.

A listed name is reached even when its public address is in the site's
`denied_networks`: the exact entry is the operator's exception.

A file may take 15 minutes plus one second per MiB, at most 48 hours, and each
64 MiB part of it 15 minutes plus one second per MiB. A connection that drops
is opened again; the import gives up after five drops in a row that brought
less than 1 MiB each.

A file version that is already at the destination, verified or waiting for its
verdict, is not fetched again. An object that was deleted or replaced since
does not count.

The bytes go through the intake (quota, provenance, `OBJECT_VERIFY`) as an
upload record with `origin.lane: server`. Its owner may read or abort that
record, but may not send a part or complete it.

For any completed upload, a client's too: when its object is deleted or
replaced before `OBJECT_VERIFY` has read it, the record ends as `aborted` with
the reason in `error_note`, and its reserved bytes are released. A verdict
counts only for the upload it judged: the same bytes sent again to the same key
get a verdict of their own.

Audit events: `data.source_bound`, `data.source_revoked`,
`data.source_refused`, `data.import_queued` and `data.import_refused`.

An upload record's `origin.lane` (`POST /umrs/uploads/manifests`) says who
fetched the bytes. A caller may say `client`. `server` is the transfer
worker's statement, and it is refused from every caller (403
`intake.server_lane_refused`).

## Tests

Focused coverage lives in:

- `tests/test_auth.py`
- `tests/test_strict_auth_mode.py`
- `tests/test_jobs.py`
- `tests/test_egress_audit_api.py`
- `tests/test_mini_rivault_egress.py`
- `tests/test_slurm_orchestration_authority.py`
- `tests/test_project_provider_list.py`
- `tests/test_project_provider_gates.py`
- `tests/test_sources_routes.py`
- `tests/test_source_records.py`
- `tests/test_source_seal.py`
- `tests/test_source_egress.py`
- `tests/test_source_import.py`
- `tests/test_source_import_lane.py`
- `tests/test_site_sources_policy.py`
