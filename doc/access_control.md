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

### Knowledge Artifacts

An artifact is stored once per project, and one contribution row per graph and
contributor says who added it where. `DELETE /umrs/knowledge/artifacts/{id}`
and `DELETE /umrs/rag/documents/{id}` follow those rows (ADR-118 D-4):

| Caller | Result |
|---|---|
| Project owner, admin, or the only contributor | The artifact is deleted from every graph, other members' personal graphs included |
| A contributor, while others also hold it | Only their own contribution goes, with the nodes, vectors and edges of a graph nobody else added it to. The answer is 200 with `deleted: false` |
| Any other member who may write the project | 403 `knowledge_guard.forbidden`, detail `delete_not_contributor`: propose to retract it, by asking the project owner |
| A member who can read none of its contributions | 404 |
| An agent | 403 |

A contribution without a user (an artifact the backfill could not trace) counts
as somebody else's, so only the owner or an admin deletes such an artifact.
Adding the same bytes again does not change that: the untraced contribution
stays beside the new one, and is written if the artifact had none. A graph that
holds the artifact's nodes and no contribution counts as untraced too.

A contribution that was removed stays removed. An understand or embed job still
queued for that graph writes nothing there and names the artifact as failed
(`contribution removed`), until somebody adds the artifact to the graph again.

The outputs of a workflow run go to the project's default graph. A run can
name another one: `graph_id` (an id or a name) in the body of
`POST /umrs/workflows/{name}/trigger` or `/plan`; the plan signs it. The graph
must exist, be active, and be one the caller may write: a graph of the run's own
project, their own personal graph or, for an admin, a system graph. Any other
answers `workflows.unknown_graph`, the same for a graph of another project as
for one that does not exist. Nothing creates a graph on the way, and what an
agent's run adds is proposed, as in the default graph.

Each job that writes the outputs checks again. When the caller can no longer
write the graph, the outputs go to no graph at all, because the default graph
has other readers. The run stays successful and keeps its outputs; its receipt
(`GET /umrs/jobs/{id}/receipt`) lists a failed `knowledge_ingest` job, and that
job's `exit_reason` names the refusal. An admin can retry the job later. The
check runs once at the start of each job: a change while a job writes takes
effect at the next one. The failed ingest job adds no failure record to the
default graph. A run that itself fails is recorded there, as any other run.

What the check can see depends on the site. An archived or moved graph is
always noticed. A person who was removed from the project is noticed only with
`UMRS_PROJECT_MEMBERSHIP=enforce`. Below that, which is the default, no
membership record is read, and the outputs of their running workflow are still
added to a project graph.

A repeated commit of a plan answers the run already started, also when its
graph was archived or lost in between.

| Code | Status | Meaning |
|---|---|---|
| `workflows.unknown_graph` | 400 | No such graph, or one the caller may not write |
| `workflows.graph_not_active` | 400 | The graph is archived |
| `workflows.graph_not_supported` | 409 | A run definition, a ZMQ `RUN_WORKFLOW`, or a server without the durable job store: these cannot name a graph |
| `workflows.graph_unavailable` | 503 | The graph registry cannot be read now |

Each delete records one `deleted` row in `knowledge_events`, in the same
transaction, and one audit record: `knowledge.artifact_deleted`, or
`knowledge.contribution_removed` when the artifact stays. The event's
`details.graph_ids` may name a graph its reader cannot read, so filter it
before showing it.

Key files:

- `src/umrs/api/knowledge_artifact_delete.py`
- `src/umrs/knowledge/artifact_delete.py`
- `src/umrs/knowledge/contributions.py`
- `src/umrs/knowledge/run_graph.py`

### Erasure Requests

A delete removes a document, and anyone may add it again. An erasure request
needs more: `POST /umrs/knowledge/redactions` (ADR-118 D-6) replaces content
and identifiers with `[redacted]` and keeps ids, tombstones and events, so the
document does not come back. Only an admin, in person: an agent (either actor
header), a request with a work-level scope and a member get 403.

1. Ask for the dry run. Nothing changes; the answer has the counts per kind,
   the documents concerned and a `digest`.

   ```json
   {"project_id": "p-1", "target": {"kind": "artifact", "id": "art-1"}, "reason": "case 7"}
   ```

   `kind` is `artifact`, `node` or `person` (`id` is then the person's
   identifier, matched exactly and as a whole word; `@name` and `name.pdf`
   count). The reason is kept in the audit record and must not name the person.

   For a person, read two more parts of the answer. `replaced_nodes` lists the
   graph nodes that will be erased whole, with their labels. `similar` counts,
   by table, the rows that keep another spelling, such as `Name`,
   `name@site-a.org` or `name-notes`, and lists these spellings. They may be
   somebody else, so they are not replaced: make a run for each one that is
   this person.
2. Send it again with `"dry_run": false` and `"confirm": "<digest>"`. 409 means
   that the target changed since: nothing was erased, make a new dry run. 503
   means that the object store does not answer: nothing was erased either.
3. While the answer says `"done": false`, send the `digest` it returns. One
   call changes about 50000 rows at most. `error` says where a run stopped;
   when `digest` is empty, make a new dry run.

| Target | What it means |
|---|---|
| `artifact` | The document, its stored file, everything derived from it, and other rows of the project with the same bytes. A scanned PDF and its OCR text go together |
| `node` | One node and what names it. The document it came from still holds the text; the answer lists it |
| `person` | The identifier, in every knowledge row of the project. A document whose text or file name names the person is held: nothing is derived from it again, but its stored file may still name them. An upload staged under a name with the identifier is deleted when the document has its own copy. The answer lists these documents, and those that only record the person; redact each as an `artifact` to erase the file |

- Every stored export bundle of the project is deleted, because a signed bundle
  cannot be edited. Export again afterwards.
- Files are deleted from the server's store and from the project's own store
  (a bound project has both), and counted only when they are gone.
- A bundle import skips the files and catalog rows of documents that the
  project erased.
- Who adds an erased document again gets 409 from the upload route, or a failed
  item `knowledge redacted` in the ingest job; nothing is stored. The record
  keeps the SHA-256 of the bytes for this. A changed file is a new document.
- Not reached: exports already downloaded, backups, object versions, logs, job
  and run records, chats, the rag endpoint's own index, and an original file in
  a user's bucket. The table in `src/umrs/knowledge/redaction.py` and its
  `NOT_REACHED` list give the reasons.
- An erased person who contributed a document is shown as `[redacted]`, and
  loses the access that came from the replaced identifier in this project.
  Their account and membership are not changed.

Each run writes one `redacted` row in `knowledge_events` and one audit record
(`knowledge.redaction_planned` or `knowledge.redacted`): who, the target, the
reason and the counts, never the text. A person is named there only by the
marker.

Key files: `src/umrs/knowledge/redaction.py`,
`src/umrs/api/knowledge_redaction.py`, migration `0178_knowledge_redaction.sql`.

### Exports, Work Levels and Review State

A proposal written under a work level is visible only inside that level, and a
discarded one nowhere (`src/umrs/scopes/visibility.py`). A knowledge bundle
follows the reader without a level, whoever asks for the export:

| Row | In the bundle |
|---|---|
| Established, or proposed without a level | Yes, but not an edge with an end that is left out. `edges_to_left_out_nodes` counts those edges, the reviewed ones too |
| Proposed under a work level | No. The manifest and the job result count them by table in `work_level_proposals_left_out` |
| Discarded with its level | No, and not counted |
| What belongs to such a row: edges, vectors, extracted text, A2L links, the stored file, the catalog row of that file | No |
| The name of a skill compiled from such a document | No, unless a person approved the skill |

- A level is a name in one project of one installation, so a bundle cannot carry
  it. To export the work of a level, merge the level or establish its proposals
  first. A copy that keeps levels is a copy of the database.
- An established fact travels when its document stays behind. Its row then names
  the document in `left_out_documents`: the id, the content hash and the id of
  the scan, without a name or text. A project that erased those bytes on request,
  or holds them because they name an erased person, does not import the fact, its
  edges or its vectors. A server from before this rule ignores the field. A
  project that imported the fact and exports it again cannot name the document.
- No skill is compiled from a document while it is a proposal of a work level.
- A catalog row of a project file stays in the bundle when a level only read
  that file: the row describes the file, not the proposal. It
  then has the hash of the file, and a project that erased the file does not
  import it.
- Bundles exported before this rule may hold such rows without a mark. They
  import as before. Delete stored archives under `<project>/knowledge-exports/`
  and export again if that matters.
- `GET /umrs/knowledge/reconcile` names and counts only the documents that its
  caller sees.
- The review lists (`GET /umrs/knowledge/graphs/{id}/proposed`,
  `/umrs/rag/documents`, `/umrs/rag/stats`) show the proposals of work levels
  only to a caller who may write the graph or the project. A reader through a
  circle, a shared corpus or a shared catalog does not see them.

**Private graphs.** A bundle holds the graphs that every member of the project
may read, because every member can download it. The rule is the one of the graph
routes, asked for a member without a name (`src/umrs/knowledge/bundle_graphs.py`).

- The rows of a personal graph stay out, for its owner too: a bundle carries no
  graphs, so they would arrive in the default graph of the target. A graph of
  another project stays out unless its access list names this project.
- A document travels when it was added to a graph that is copied, as its
  contributions say (the rule of the artifact listing). It then travels without
  what a member saved with it in a private graph (title, tags, session).
  Otherwise it stays out, with its text, vectors, links, stored file, catalog row
  and the name of an unreviewed skill made from it.
- For a document without a contribution, the nodes made of it decide: all of them
  must be in graphs that are copied. A document with neither stays out, because
  its graph is not known. The server log counts these. To let the ones that a job
  record or a node can place travel again, run
  `python -m umrs.knowledge.contribution_backfill` (a dry run; `--apply` writes).
  It lists the others.
- Nothing in the bundle or the answer counts what stays out.
- `GET /umrs/knowledge/reconcile` and the scan in the manifest read only the rows
  of graphs that the reader may read. The state of a document that a private graph
  holds too is the state of the shared copy.
- Archives from before this rule may hold such rows. Delete the ones under
  `<project>/knowledge-exports/`.

**Review state.** An artifact, node or edge row of a bundle carries its `tier`
(`proposed` or `established`), a node or edge its `confidence`.

| Import | The rows arrive |
|---|---|
| By a person who may write the project, no work level | In the tier the bundle states |
| The same, from a bundle without tiers | Established, as before. `review_state.not_stated` in the answer counts them |
| By an agent with an approved proposal, or under a work level | All proposed, whatever the bundle states |

- An established row keeps `review.established_by` and the evidence. That name is
  of the source, so `review.imported_by` adds who imported it here. A proposed
  row has no `review`.
- A row that the target has already is never changed: not its tier, not its
  review, not its content. An import does not raise a stored proposal either.
- A server from before this rule ignores the fields and stores every row as
  established.

**One moment.** An export reads the database in one read-only snapshot and the
object store after it. Each export job writes in a directory of its own,
`<UMRS_KB_EXPORT_DIR>/<project>/<id>/<project>`, and removes it after the archive
is published.

- The newest export that could not be published stays in
  `<UMRS_KB_EXPORT_DIR>/<project>/unpublished/<project>`, in place of the one
  before it. The server log names it.
- An export removes the directories of the same project in which nothing was
  written for a day: their process died.
- Files directly in `<UMRS_KB_EXPORT_DIR>/<project>` are from before this rule. An
  operator may delete them, and the unpublished copy.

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

*Added 2026-12-26.* When the class itself cannot be read (a database error, a
missing right, a project that is not registered), a request that would go to a
public provider is refused with 503 and the name `data_class_unreadable`.
After a failed read it can be tried again; a project that is not registered,
which can include `default`, must be registered first. The operator does this
for a shared project (`POST /umrs/projects` makes its caller the owner) and
sets its class: a new row is `sensitive` unless the site chose another default.
Requests to the site's own models go on. After a failed read, a session or an
MCP server is placed as one of a sensitive project, and a refusal names the
failed read. A project that is not registered is placed as before. An
inference proxy with its own database role needs to read `project_id` and
`data_class` of `projects` and the provider list; migration 0180 grants this
to `umrs_infer`.

## Sharing Knowledge Outside a Project

*Added 2026-12-24 (platform ADR-118, D-3 and D-8).*

A knowledge graph and a Scientific Catalog each carry an access list: the
readers beyond the members of its project. It is set with
`PUT /umrs/knowledge/graphs/{graph_id}/access` and
`PUT /umrs/scientific-catalogs/{catalog_id}/access`. Both routes apply one
gate (`src/umrs/api/_share_gate.py`):

- An entry inside the project may be added by everyone who may write the
  resource. Inside means the project itself, a live member, or a circle of
  the project whose whole roster is inside.
- Any other entry (another project, a circle of another project, a user who
  is not a member, `system`) needs the project's owner or an admin, **and** a
  project whose `data_class` is `non_sensitive`. An admin is not exempt from
  the class. A project without a readable record is refused.
- Entries already stored may be kept or removed by every writer.
- When another request changes the list while this one is judged, nothing is
  written and the answer is 409, `knowledgegraphs.conflict` or
  `scientificcatalogs.conflict`. Read the list and send the change again.

A refusal is 403, `knowledgegraphs.forbidden` or
`scientificcatalogs.forbidden`, and names the entries and the reason. The
answer to a successful change carries `effective_readers`.

Create, `PATCH` and a new version of a catalog take no access list: a new
version starts private and is shared again through the gate.

When a graph or a catalog is read, a circle of its own project admits only a
reader who is inside the project, because a circle's manager may add anyone.

### A shared catalog also grants read on its graphs

A reader whom a catalog's access list admits may read the graphs in the
catalog's `member_graph_ids`: in the registry routes and listing, in a query
or retrieval that names the graph, and in the artifact listing. The rule is
`graph_read_allowed` in `src/umrs/api/_access.py`. It holds only when:

- the catalog is not retired;
- the graph belongs to the catalog's own project. The member ids are not
  checked when a catalog is created, so a foreign graph listed in a catalog is
  not readable through it;
- the graph is not a personal graph;
- the project is not retired;
- the reader is inside the project, or is admitted by a **confirmed** entry
  while the project is `non_sensitive`. The class is read on every request, so
  a project set to `sensitive` stops granting at once.

An entry is confirmed when the project's owner or an admin sends the list that
holds it and the project is `non_sensitive` at that time. The catalog row names
these entries in `access_confirmed`. Another writer may keep an entry, which
keeps its state, but cannot confirm one.

The share grants read only. Such a reader changes nothing on the graph, files
no proposal on it (403 `proposals.forbidden`) and deletes no artifact through
it. `effective_readers` of a graph names these catalogs under `catalogs`;
`outside_access` holds the entries that admit readers outside the project.

**Catalogs shared before 2026-12-24.** Nothing is rewritten. A stored list
keeps its readers on the catalog row itself, except non-members in a circle of
the catalog's own project. None of these entries is confirmed (migration
0169), so an old share grants no graph read outside the project; readers inside
the project do read the graphs through it. To list the shares that wait for a
decision:

```sql
SELECT c.catalog_id, c.project_id, p.owner_id, p.data_class,
       c.access, c.access_confirmed, c.member_graph_ids
  FROM scientific_catalogs c LEFT JOIN projects p USING (project_id)
 WHERE c.status <> 'retired' AND NOT c.access_confirmed @> c.access
 ORDER BY c.project_id, c.catalog_id;
```

To confirm one, the project's owner or an admin sends the same list again with
the `PUT` route. To withdraw one, set its access list to `[]` or retire it.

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
0172: read of `data_sources`, the sealed columns included), read and write of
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
bucket, that the account is not disabled and, where project membership is
enforced (`UMRS_PROJECT_MEMBERSHIP=enforce`), that the owner is still in the
project. Only a definite "no" fails the file. When the check has no answer (the
database or a project's storage binding is away), the files wait: that user's
files in that project are not checked again for 15 seconds, and other users'
imports go on. The pause doubles while that user's checks stay without an
answer, up to 4 minutes. After two users in a row without an answer, no file
is checked for 15 seconds. While files of more than one user wait, a user holds
at most half of the worker's slots and the users take turns; a user who waits
alone may hold them all. The server hands the worker identifiers only. The worker reads the job and the source itself
and checks again:

- the job is still running this attempt, and the source is still its owner's
  or their project's. The account's own standing is the server's to check: its
  account sweep (every 30 seconds) cancels the open imports of a disabled or
  deleted account and, under `enforce`, of a former member. When a job could
  not be listed or cancelled, the `account.cascade` audit event has the outcome
  `error` and `jobs_left: true`, and the next sweep tries again;
- the source is server-lane and the site lists its kind and host (the worker
  reads the site settings when it starts);
- the owner's web policy (session policy rules) does not rule the host out;
- each connection is `https` to that one host and port, read-only, to an
  address checked just before. A listed name must resolve to public addresses
  only; an internal server is listed by its address. Loopback, link-local and
  metadata addresses are always refused, and no redirect is followed.

The worker repeats these checks before each part of a file and each time it
opens a dropped connection again. A cancelled import, or one whose source was
disconnected, stops there: within one 64 MiB part.

A directory listing may take 35 seconds in all and 1000 entries. The worker
reads at most 16 at once and 4 of one source, the server 8 at once and 3 for
one user; one more answers 503 `sources.unavailable` at once.

A listed name is reached even when its public address is in the site's
`denied_networks`: the exact entry is the operator's exception.

An answer about files is refused above 4 MiB (256 KiB about one file), 100,000
XML elements or 32 levels, and when a tag is longer than 16 KiB, a namespace
longer than 1 KiB, or all names together longer than 8 MiB. It must be UTF-8 or
another encoding that extends ASCII.

A file may take 15 minutes plus one second per MiB, at most 48 hours, and each
64 MiB part of it 15 minutes plus one second per MiB. A connection that drops
is opened again; the import gives up after five drops in a row that brought
less than 1 MiB each.

A file version that is already at the destination, verified or with its verify
job still open, is not fetched again. An object that was deleted or replaced since
does not count.

The bytes go through the intake (quota, provenance, `OBJECT_VERIFY`) as an
upload record with `origin.lane: server`. Its owner may read or abort that
record, but may not send a part or complete it.

For any completed upload, a client's too: when its object is deleted or
replaced before `OBJECT_VERIFY` has read it, the record ends as `aborted` with
the reason in `error_note`, and its reserved bytes are released. A verdict
counts only for the upload it judged: the same bytes sent again to the same key
get a verdict of their own.

An `OBJECT_VERIFY` job that fails or is cancelled without a verdict is queued
again, three jobs in all. After that the server deletes the object, releases
the reserved bytes and ends the record as `aborted`. While the owner's account
is disabled, or the owner is out of the project under `enforce`, the record
waits. A server restart costs a job no try while it waits for its re-read.

Audit events: `data.source_bound`, `data.source_revoked`,
`data.source_refused`, `data.import_queued` and `data.import_refused`.

An upload record's `origin.lane` (`POST /umrs/uploads/manifests`) says who
fetched the bytes. A caller may say `client`. `server` is the transfer
worker's statement, and it is refused from every caller (403
`intake.server_lane_refused`).

## MCP Server Credentials

An MCP server may be registered with a credential (`auth_config` of
`POST /umrs/mcp/servers`). UMRS presents it when it calls that server's tools.

- It is stored sealed (AES-256-GCM), bound to the server's project and name.
  The column holds the sealed text and the key names. A listing returns the key
  names only, and UMRS opens the seal only to make the upstream call.
- The key is `UMRS_PROJECT_STORAGE_KEY`, the one that seals project storage
  bindings. While it is not set, `JWT_SECRET` is used, and then changing
  `JWT_SECRET` makes everything sealed with it unreadable: MCP credentials and
  project storage bindings. Every UMRS server that shares a database needs the
  same key.
- Set the storage key and keep it. On a server that has already run with
  `JWT_SECRET` only, its first value must be the present `JWT_SECRET` value.
  Any other value makes both kinds of sealed data unreadable, until the
  `JWT_SECRET` value is put there. Only a new site, with nothing sealed yet, may
  choose a fresh value. After that, `JWT_SECRET` can change on its own.
- Without either variable, a registration that carries a credential answers 503
  `mcp.sealing_unavailable` and stores nothing. A tool call to a server with a
  credential gets the same answer and is not sent. Servers without a credential
  are not affected.
- With another key than the one that sealed it, a tool call answers 409
  `mcp.credential_unreadable`. Put the old key back, or register the server
  again with its credential.

Upgrading: older versions stored the credential in plaintext. At its first start
with a key the server seals those rows and logs how many. Without a key they
stay in plaintext, the start logs an error, and calls that need them are
refused as above. An older UMRS version cannot read a sealed row: it calls the
MCP server without the credential. So upgrade every server that shares the
database together, and after a downgrade register the servers again. An older
server that still runs can write a plaintext row after that first start. The
next listing, lookup or call that reads the row seals it and logs a warning.
After the last old server has stopped, list all servers as an admin, or restart
one server; this query must then return 0:

```sql
SELECT count(*) FROM mcp_servers
WHERE jsonb_typeof(auth_config) = 'object' AND auth_config <> '{}'
  AND NOT auth_config ? 'umrs_sealed';
```

Sealing does not reach database backups, so replace a credential that an old
backup holds.

## MCP Servers at a Private Address

UMRS calls a registered MCP server at a public address. A private one
(loopback, `10.0.0.0/8` and the like) needs both of these:

- `MCP_URL_ALLOWLIST` names it: networks and host names, separated by commas,
  for example `127.0.0.1/32,tools.example.org`. An entry covers every port of
  that address.
- An administrator registered the server: without a `project_id` for all
  projects, or with one for that project only.

A server that a project member registered is refused at a private address,
whatever the list says, because an entry covers every port. UMRS writes who
registered a server from the verified identity at each registration:
`registered_by` is `administrator`, or empty for anybody else. A
`registered_by` in the request is ignored. When a member registers the same
name in the project again, the mark is gone, so the address must be public.

`r4 mcp hatch connect` follows the same rule. It starts the package on the
user's machine and registers it, at a loopback address by default, without a
`project_id`. With an administrator's identity that makes a global server,
which all projects can call. For one project, an administrator registers the
address with that `project_id` (`POST /umrs/mcp/servers`). Anybody else gets
the refusal, which names what works: an administrator registers the server, or
the operator sets it up on the front end. A project's own row goes before the
global one, so a project that connected the package earlier must delete its row
first (see Upgrading). The package makes its own gateway calls with the
credential of the person who started it, whoever calls its tools.

The rule holds at registration (422 `mcp.unprocessable`), at every tool call
and at the health check of an `mcp_server` job, for an address and for a name
that resolves to one. The address judged is the one UMRS connects to, however
the URL spells it. A redirect is never followed. A project that needs its own
server on the front end uses `placement: frontend` (below). The operator adds
a manifest for that server name first. The registration still needs a `url`,
which UMRS never calls and which must not be a private address, for example
`http://instance.invalid`.

Upgrading (2026-12-26): older versions applied the list to every server.
`MCP_URL_ALLOWLIST` keeps its value, and global servers keep working. A
project's server at a private address stops: calls and health checks are
refused. Older versions did not record who registered a server, so this holds
for one that an administrator registered too. This query lists the project
servers to look at (a host name can resolve to a private address too):

```sql
SELECT project_id, name, url FROM mcp_servers
WHERE COALESCE(TRIM(project_id), '') <> '' AND placement <> 'frontend'
  AND registered_by IS DISTINCT FROM 'administrator';
```

To keep one, register it again as an administrator, with the same name,
`project_id`, tools and credential. That updates the row and marks it. Do not
set the mark by SQL without knowing what listens at the address.

To use a global server instead, delete the project's row. It goes before the
global one, also when only the tool name is the same, so calls from that
project stay refused while it exists. `r4 mcp hatch connect` of an
administrator makes the global server and leaves the project's row. A member
of the project deletes it with `r4 mcp unregister hatch-<package>`. An
administrator gives the server id, which the refusal and `r4 mcp list` show:
for an administrator the name means the global server.

## MCP Front-End Instances

A server registered with `placement: frontend` runs as an instance that UMRS
starts on the front end: one `mcp_server` job per instance, and the job id is
the instance id.

- `GET /umrs/mcp/instances` lists the instances of the caller's project that
  have not ended: id, server, `state` (`starting` or `running`), attempt
  number, start time and the last check. An address is never part of an answer
  or of a log line.
- `DELETE /umrs/mcp/instances/{id}` stops one by cancelling its job. Any member
  of the project may, and an admin for any project. Another project's
  instance, another kind of job and an unknown id all answer 404
  `mcp.not_found`.
- A tool call (`POST /umrs/mcp/call`) to such a server goes to the running
  instance of the caller's project, at the address UMRS recorded when it
  started that attempt. The registered `url` of the server is not used: project
  members can write it. Before every connection UMRS checks that the job store
  still names that attempt as the running one and that the container runtime
  runs that attempt's container at that address, so a port that an ended
  attempt left behind is not called.
- Without such an instance the call answers 409 `mcp.instance_not_running`.
  Start one (an `mcp_server` job for the server) and call again.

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
- `tests/test_mcp_credentials_sealed.py`
- `tests/test_mcp_egress_guard.py`
- `tests/test_mcp_allowlist_scope.py`
- `tests/test_mcp_instances_api.py`
- `tests/test_mcp_call_instance.py`
- `tests/test_source_records.py`
- `tests/test_source_seal.py`
- `tests/test_source_egress.py`
- `tests/test_source_import.py`
- `tests/test_source_import_lane.py`
- `tests/test_site_sources_policy.py`
