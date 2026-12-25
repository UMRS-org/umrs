# UMRS — scientific AI and workflow infrastructure

UMRS (Unified Multimodal Retrieval System) is a multi-user server for
scientific AI, data-processing, and research workflows. It brings model
serving, multimodal retrieval, durable execution, knowledge services, and
project-scoped storage behind a common control plane.

UMRS can run on an HPC front-end, a Kubernetes cluster, or a local container
host. Applications interact with it through HTTP APIs or authenticated ZeroMQ
channels; the `umrs` CLI provides direct user, operator, and diagnostic
operations.

## What UMRS provides

| Area | Capabilities |
|---|---|
| **Identity, projects, and policy** | User records, roles, durable projects, access controls, per-user quotas, and optional mapping to Slurm accounts or SSH identities |
| **Durable workflows and jobs** | Declarative workflows, persistent Job/Attempt state, scheduling, retry and recovery, cancellation, and execution manifests |
| **Compute orchestration** | Slurm with Podman Compose (preferred), Slurm with Singularity (legacy), Kubernetes Jobs, and Docker/Podman Compose |
| **Model lifecycle and inference** | Scoped model registry, versions and certification, explicit model staging/downloads, and deployment of LLM, embedding, and vision services on CPU/GPU resources |
| **Multimodal retrieval and RAG** | Text and scientific-image embeddings, vector and hybrid search, reranking, and ingest → understand → embed → verify pipelines backed by PostgreSQL + pgvector |
| **Knowledge, catalog, and provenance** | Knowledge graphs, ontology and verification workflows, data catalogs, experiment/artifact registries, and A2L lineage |
| **Data and storage** | Project- and user-scoped files and buckets through an S3-compatible abstraction (SeaweedFS or MinIO), with PostgreSQL for durable state |
| **Remote sessions and isolation** | Rootless-Podman session venues, containerized workloads, credential-injecting inference proxies, and egress controls |
| **Extensions** | Pipeline SDK, user workflows and plugins, skill registry, and Model Context Protocol (MCP) server registry/proxy |
| **Service interfaces** | FastAPI HTTP APIs, ZeroMQ control/data transport with CURVE/ZAP authentication options, operator CLIs, and TUIs |

UMRS owns the lifecycle of the jobs, services, and model endpoints it launches.
Its scheduler and reconciler track execution and expose status and artifacts to
clients, rather than requiring each client to manage cluster-specific state.

## Architecture at a glance

```text
Applications, automation, notebooks, and operator tools
                         |
                 HTTP APIs / ZeroMQ
                         v
              +----------------------+
              |   UMRS control plane |
              | identity and policy  |
              | durable jobs and APIs|
              | models and registries|
              +----------------------+
                  |          |
        +---------+          +------------------+
        v                                      v
Compute and service orchestration       Data and knowledge services
Slurm / Kubernetes / Compose            PostgreSQL + pgvector
Podman / Singularity                    S3-compatible object storage
LLM and vision model endpoints          retrieval, catalog, lineage
```

A typical deployment places UMRS where it can reach both institutional compute
and shared storage, such as a cluster front-end. A local Docker deployment uses
the same server and API surfaces for development and lightweight experiments.

## Using UMRS as a backend for R4

[R4](https://github.com/R-CCS-HPBD/r4) is one possible client for UMRS. R4
provides the researcher-facing console, CLI, agent environment, and research
interactions; UMRS supplies the server-side infrastructure those interactions
need.

```text
R4 console / CLI / agent
           |
    HTTP edge / ZeroMQ
           |
           v
          UMRS
           |
   compute, models, workflows,
   knowledge, and project data
```

In this arrangement:

- **R4** handles presentation, local interaction, agent/session UX, and
  workflow authoring.
- **UMRS** handles authentication and authorization on its resources, durable
  execution, scheduling, model deployment, retrieval, storage, and provenance.
- **Other clients are equally possible.** They can use UMRS's HTTP APIs,
  ZeroMQ protocol, or `umrs` CLI without adopting R4.

R4-specific APIs are packaged in `packages/umrs-r4`, an extension in the
`umrs.extensions` entry-point group; the UMRS core never imports that package.
The R4 integration is therefore a use of UMRS, not the definition of UMRS.

Integration contracts are documented in
[doc/AI4S_PLATFORM_BOUNDARY.md](doc/AI4S_PLATFORM_BOUNDARY.md). The public R4
repository holds the joint [platform design](https://github.com/R-CCS-HPBD/r4/blob/main/docs/R4-UMRS-DESIGN.md)
and [integration gap analysis](https://github.com/R-CCS-HPBD/r4/blob/main/docs/R4-UMRS-GAP-ANALYSIS-2026-09-22.md);
these track the combined deployment rather than limiting other uses of UMRS.

> **Branch model:** UMRS development lands on `main`. The former
> `ai4s-platform` branch has been archived as `archive/ai4s-platform-final`.
> The R4 repository consumes UMRS as a submodule pinned to a `main` commit.

## Repository layout

```text
protocol/                        umrs-protocol: stdlib-only wire protocol, handshake signing, error codes, HPC gate
packages/umrs-r4/                the R4 extension (entry-point group `umrs.extensions`); core never imports it
src/
  server_umrs.py                 server entrypoint (ZeroMQ server + HTTP sidecar)
  client_umrs.py                 CLI entrypoint (`umrs`)
  umrs/
    core/                        ZeroMQ MessageQueue, CURVE/ZAP, threads, task manager
    server/                      http_sidecar (router registry), provisioning, handlers, SQL, runtime
    api/                         FastAPI families (26 mounted lanes: llm, rag, mcp, knowledge*, catalog, companion*, jobs, workflows, models, endpoints, files, projects, grants, venue, …)
    jobs/                        durable Job/Attempt schema, scheduler, reconciler, backends per JobType
    orchestrator/                Slurm+Podman (preferred), Slurm+Singularity (legacy), Kubernetes, Compose, hybrid, site profiles
    mini-rivault-llm/            compose stack + Slurm wrapper for GPU inference (vLLM, LiteLLM, NGINX, BentoML)
    venues/                      frontend venue: podman sandbox, egress net, nftables render
    infer_proxy/                 credential-injecting inference proxy for remote sessions
    model_registry/              model catalog, scopes/ACL, versions, conversion, certification, capabilities
    inference/                   embedding batch pipeline, model loaders (sentence-transformers, MAE, HMAE, ResNet, SAM3)
    vision_service/              BentoML vision service + adapters
    knowledge/, knowledge_graph/, knowledge_model/, scientific_memory/, embeddings_api/, search_api/, evidence/, experiment_registry/
                                 knowledge spine: ingest, understand, extract, ontology, graph registry, proposals, verify, loop, bundle export/import
    data_catalog/, asset_index/  data catalog (catalog_objects) + console read-model
    a2l/, artifact_registry/     provenance and lineage
    skills/, mcp/                skill and MCP registries
    admin/, tenants/, companion_trust/, grants/, security/, shared/
                                 user records, (experimental) tenants, trust allowlist, asset grants, EgressGuard + scanners, config/storage/auth helpers
    workflow/, pipeline_sdk/, plugins/, recipes/
                                 workflow model, persistence, step execution, user pipelines
    migrations/                  numbered SQL migrations (`umrs-server admin migrate`)
    tui/, tui_v2/, cli/          operator TUIs and CLI
deploy/                          site deployment roots (umrs-front, rccs, rccs-front, ai4s, bdrt, bdrt-front, octopus, octopus-front, hpbd-atom, local, templates)
docker/                          local standalone stack (server + Postgres + object store)
demos/                           demo suite (private demos live in a separate private repository, 2026-11-03)
doc/, docs/                      documentation (see map below)
tests/                           5,1xx tests (2026-09-21)
src/umrs/agent_mcp/           native `umrs-mcp` stdio adapter + four curated Agent Skills (ADR-124)
```

## Quick start

Package manager: [uv](https://docs.astral.sh/uv/) (`pip` takes the same
arguments). This repository holds three distributions: `protocol/`
(`umrs-protocol`, the stdlib-only wire contract), `src/` (`umrs`, including
`umrs-mcp` and the extras `client`, `client-full`, `server`, …), and the
optional R4 extension in `packages/umrs-r4`.

### Client only

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e protocol/ -e "src[client-full]"
umrs --help
umrs ping                 # against a configured server profile (~/.config/umrs/)
umrs info                 # profile, mode (must be `direct` for umrs-front clusters), ZeroMQ status
```

`umrs` requires `umrs-protocol>=0.3.4`, which is not published (PyPI holds
only a `0.0.0` name reservation), so install `protocol/` from this checkout
in the same command: `uv pip install -e src/` alone cannot resolve it. The
`client-full` extra adds the direct ZeroMQ transport and the S3 libraries
that `umrs ping` and `umrs info` (and `umrs --help`) import; `src[client]` is
the lighter set for gateway-only use. CI runs this exact command in a clean
environment (the `source-install` job).

Site setup scripts under `deploy/<site>/setup_client.sh` create the venv and
the connection profile. `umrs` is the direct user and operator/diagnostic CLI;
`umrs-server admin` is the trusted-host administration CLI.

### Other AI agents (MCP + skills)

`src/umrs/agent_mcp/` contains the native `umrs-mcp` adapter for external MCP
hosts, plus the curated `platform`, `workflows`, `knowledge` and `compute`
Agent Skills. It is installed with `umrs` and needs no R4 packages or MCP SDK
runtime. To configure any MCP host, follow that host's current instructions
for a local stdio server; supported features remain host- and version-specific.

Each stdio-only process serves one user and one gateway/site, with no
cross-site failover. The gateway requires HTTPS except for loopback
development. Safe discovery is the default: `agent_brief`, model and endpoint
reads, workflow and durable-job reads, RAG reads, and the non-mutating
`workflow_plan` and `job_plan`. Elevated operations require explicit operator opt-in with
`--allow-elevated` (or `UMRS_MCP_MAX_RISK=elevated`), which exposes
`workflow_run`, `workflow_cancel`, `job_cancel`, and `job_retry`; the user must
separately request the mutation, and UMRS authorization still applies.

From this UMRS source checkout:

```bash
umrs login <per-user-JWT>   # writes the selected profile and its token file
umrs-mcp
umrs-mcp skills list
umrs-mcp skills export /explicit/destination/skills
```

Keep each user's token out of command arguments and checked-in configuration.
Skill export refuses to overwrite existing skill directories and does not edit
agent configuration automatically.

`workflow_commit` and `job_commit` are not MCP tools. For an ordinary saved
`workflow_plan`, a human operator can save the exact standalone MCP
`structuredContent` envelope (not the MCP wrapper or only its `result`) as
`PLAN_FILE`, then run the separate interactive CLI
`umrs-mcp workflow commit PLAN_FILE`:

```bash
umrs-mcp workflow commit PLAN_FILE
```

The CLI requires interactive TTYs, presents the full plan review, and accepts
only exact full-digest confirmation; an agent must not run it or answer its
prompt. TTY confirmation is not human authentication or server-recorded
approval, and `require_plan` is not independent human proof or permission to
execute without this human interaction. The generic command requires explicit
`requires_intent: false` and null/absent `grant_id` values. Own-account intent
execution and every grant-based delegation remain exclusively in the trusted
[ADR-112](https://github.com/R-CCS-HPBD/r4/blob/main/docs/adr/112-user-hpc-accounts-gated-delegation.md) flows, with
UMRS's server-side verification and admission checks authoritative.

The client has no generic file/knowledge/RAG upload, model or image staging,
raw job submission, hosted MCP listener, agent-resume/completion service, or
hosted third-party skill publication. Its separate `workflow_upload` tool
accepts only an explicitly elevated, user-designated ZIP beneath configured
upload roots. R4's separate
`r4-mcp platform` retains its R4-specific residual tools and behavior; the
shared protocol manifest/schema/path builder does not make the adapters'
personalities or policy behavior identical. See
[doc/agent_mcp.md](doc/agent_mcp.md) for exact configuration,
tool coverage, plan-envelope, security and failure semantics. Architecture and rollout:
[ADR-124](https://github.com/R-CCS-HPBD/r4/blob/main/docs/adr/124-umrs-external-agent-client.md).

### Local standalone stack

```bash
docker compose -f docker/docker-compose.yml up -d --build
docker logs -f umrs-server
```

The server never applies the numbered database migrations
(`src/umrs/migrations/*.sql`) itself. The compose stack runs them in a
one-shot `migrate` service before `umrs-server` starts (the server waits for
it to exit 0). Any other stand-alone install applies them before the first
start and after every upgrade, against the server's database:

```bash
umrs-server admin migrate --check --db-url postgresql://USER:PASS@HOST:5432/umrs_db  # exit 1 = pending
umrs-server admin migrate --db-url postgresql://USER:PASS@HOST:5432/umrs_db
# same runner without the installed script: python -m umrs.migrations --db-url ...
```

After an upgrade of the compose stack, `docker compose -f
docker/docker-compose.yml up -d --build` re-runs `migrate` (it applies only
what is new). At boot the server logs one ERROR naming the pending count, the
first pending version and this command; `UMRS_REQUIRE_MIGRATED=1` makes it
refuse to start instead (exit code 78). Set that flag only where migrations
run before the server starts, as in this compose stack; never on a host that
migrates after the restart (the umrs-front converge applies migrations inside
the freshly started server container, so the flag would stop the server
before the migration it waits for could run).

See [docker/README.md](docker/README.md).

### Site deployments

Deployment is by the parent repository's Ansible only, with an explicitly
supplied external inventory. Never hand-edit a deployed checkout. Generic
lifecycle code and shims live under [deploy/_common/](deploy/_common/),
[deploy/templates/](deploy/templates/) and [deploy/umrs-front/](deploy/umrs-front/).
Real site profiles, rosters, inventories and the production Compose definition
are operator-owned private configuration, not part of this public repository;
see the parent's ADR-107. The reusable administration guide is
[doc/admin_guide.md](doc/admin_guide.md).

## Inference paths

| Path | Use |
|---|---|
| `SentenceTransformer`, `TransformerEncoder`, `Resnet-50`, `MAE` | local CPU/GPU embedding models |
| `openai://…` | any OpenAI-compatible model (through the proxy for remote sessions) |
| `rivault://openai://…` | Slurm-launched vLLM/LiteLLM in a mini-RiVault |
| `rivault://bentoml://…` | Slurm-launched BentoML vision service |
| `user_script://…`, `user_workflow://…`, `pipeline://…` | user-defined workflow execution |

## Development

Changes land by pull request on `main`; the required check is `ci-success`
([.github/workflows/ci.yml](.github/workflows/ci.yml): protocol tests, lint
and complexity ratchets, import boundaries, the suite with and without the
R4 extension against Postgres + SeaweedFS, a clean source install, the server
image). The same checks from this checkout (CI installs CPU `torch` wheels
first; see the workflow's install step):

```bash
pip install -r src/requirements.txt
pip install -e protocol -e "src[server,client,otel]"
pip install pytest pytest-asyncio pytest-xdist ruff==0.16.6
python -m pytest tests -q -p no:cacheprovider -o asyncio_mode=auto
python ratchets/lint_baseline.py check src tests          # no new lint finding
python ratchets/complexity_baseline.py check src tests    # complexity <= 9; baselines only shrink
PYTHONPATH=src lint-imports --no-cache                    # pip install import-linter==2.16
```

Tests that need Postgres or S3 skip without `UMRS_TEST_DB_URL` and the S3
variables the workflow sets. From the R4 repository, where this checkout is
`umrs/`, the parent's gate also applies to the submodule diff:
`bash scripts/ci-lint-local.sh --umrs-changed`.

Rules: [CONSTITUTION.md](https://github.com/R-CCS-HPBD/r4/blob/main/CONSTITUTION.md) of the R4 repository
(foundation modules never import `umrs.api` / `umrs.server`; every router
mounted or deleted; complexity ≤ 9; baselines only shrink),
[.github/instructions/](.github/instructions/) (`claude.md`, `umrs-project`,
`demo-execution`, harness rules).
[MERGE_CONSTITUTION.md](MERGE_CONSTITUTION.md) is historical: it governed
merges between the two former branches, and its runtime invariants (§2)
still describe the code.

## Documentation map

- [doc/umrs_overview.md](doc/umrs_overview.md) — runtime surfaces and packages
- [doc/AI4S_PLATFORM_BOUNDARY.md](doc/AI4S_PLATFORM_BOUNDARY.md) — how this repository relates to the R4 repository, and the contracts between them
- [DEVELOPMENT_OBJECTIVES.md](DEVELOPMENT_OBJECTIVES.md) — UMRS objectives and the design anchors referenced by docstrings
- [doc/zmq_api_contract.md](doc/zmq_api_contract.md) — ZeroMQ control/data protocol (string commands)
- [doc/admin_guide.md](doc/admin_guide.md), [doc/user_guide.md](doc/user_guide.md), [doc/onboarding.md](doc/onboarding.md), [doc/access_control.md](doc/access_control.md), [doc/login_issuer.md](doc/login_issuer.md), [doc/multi_users.md](doc/multi_users.md), [deploy/](deploy/) site roots
- [doc/rag_implementation.md](doc/rag_implementation.md), [doc/set-up_pgvector.md](doc/set-up_pgvector.md), [doc/design_user_defined_models.md](doc/design_user_defined_models.md), [doc/s3_requirements_for_admin.md](doc/s3_requirements_for_admin.md)
- [src/umrs/mini-rivault-llm/README.md](src/umrs/mini-rivault-llm/README.md) — GPU runtime stack
- [doc/python_client.md](doc/python_client.md) — run a workflow with one command or from Python, over HTTPS
- [doc/agent_mcp.md](doc/agent_mcp.md) — native MCP and curated Agent Skills for other AI agents ([ADR-124](https://github.com/R-CCS-HPBD/r4/blob/main/docs/adr/124-umrs-external-agent-client.md))
- [demos/README.md](demos/README.md) — canonical demos (`00_onboarding` … `32_backbone_durability`, plus `99_cleanup`)
- R4 repository: [R4-UMRS-PLATFORM-OVERVIEW.md](https://github.com/R-CCS-HPBD/r4/blob/main/docs/R4-UMRS-PLATFORM-OVERVIEW.md) §3.3–3.8, ADRs under [docs/adr/](https://github.com/R-CCS-HPBD/r4/blob/main/docs/adr/README.md)

Documents in `doc/` dated before 2026-09-22 describe the implementation as of
their date; verify against the code before citing.

## License

UMRS is licensed under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE)
(relicensed on 2026-11-06 with the rights holders' approval; earlier commits
carried an evaluation-only licence). Third-party models and data used by the
demos keep their own licences.
