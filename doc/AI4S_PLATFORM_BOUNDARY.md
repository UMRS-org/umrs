# UMRS and the R4 platform repository: the boundary

**Updated 2026-12-03** (UMRS-org/umrs#169; the 2026-09-22 text described two
branches). This document says how the `umrs` repository relates to the R4
platform repository that deploys it, and which contracts each side keeps.
The file name is historical: `ai4s-platform` was the name of the platform
repository (now `r4`) and of a UMRS branch that no longer exists.

Decision records, in the R4 repository:
[ADR-117](https://github.com/R-CCS-HPBD/r4/blob/main/docs/adr/117-umrs-one-branch-protocol-extension-own-cicd.md)
(one branch, protocol package, extension, UMRS-owned CI);
[ADR-010](https://github.com/R-CCS-HPBD/r4/blob/main/docs/adr/010-umrs-submodule-branch-policy.md)
is the earlier two-branch policy it replaced.

## Repositories and branches

```
UMRS-org/umrs   main      ← the one UMRS branch: every change lands here by pull request
        ▲
        │  pinned by commit (git submodule `umrs/`)
        │
R4 platform repository    ← R4 client, edge, deployment, platform docs
  (development: private `mnagaso/r4`; public export: `R-CCS-HPBD/r4`)
```

- **One branch.** Since 2026-11-21 `main` holds what used to be two lines:
  the UMRS core developed on the old `main`, and the platform integration
  developed on `ai4s-platform`. They were merged in UMRS-org/umrs#129.
- **Archives, for history only.** `archive/main-pre-merge-2026-11` is the old
  `main` before the merge; `archive/ai4s-platform-final` is the last commit of
  the `ai4s-platform` branch. Nothing is developed on or merged from them. CI
  reads the first one for a single purpose: building a database from the
  pre-merge migrations to test the upgrade path.
- **The parent pins a commit.** The R4 repository's `.gitmodules` names
  `UMRS-org/umrs`, branch `main`, and each R4 commit records one UMRS commit.
  R4's CI and its deployments fetch exactly that commit from `UMRS-org/umrs`,
  and R4's push hook refuses a pin that is not on `UMRS-org/umrs`.
- **Forks are for pull requests.** A personal fork (`mnagaso/umrs` was once a
  push mirror) is not a source for CI or deployment.
- Older documents name the upstream branch `ejeannot/main` or
  `feature/user-defined-workflows`, and a deployment branch `ai4s-platform`;
  all three are historical names for what is now `main`.

## What lives in this repository

Three Python distributions, installed from the checkout:

| Path | Distribution | Role |
|---|---|---|
| `protocol/` | `umrs-protocol` | Stdlib-only wire protocol, handshake signing, error codes and the HPC gate: the contract shared by UMRS and its clients. Not published; install it editable next to `umrs`. |
| `src/` | `umrs` | The core: server, client CLI, durable jobs, orchestration, model registry, storage, knowledge spine, HTTP sidecar and API families. |
| `packages/umrs-r4/` | `umrs-r4` | The R4 runtime hosted by UMRS (venues, R4 job lanes, trust ledger, quotas, verifiers), loaded through the entry-point group `umrs.extensions`. |

Site deployment roots are under `deploy/`, the migrations under
`src/umrs/migrations/`.

## How a change travels

1. Open a pull request against `main` of `UMRS-org/umrs` (from a branch
   there, or from a fork). The required check is `ci-success`
   ([.github/workflows/ci.yml](../.github/workflows/ci.yml)): protocol tests,
   lint and complexity ratchets, import contracts, the suite without and with
   the R4 extension, a clean source install, the server image build.
2. After it merges, the R4 repository moves its submodule pointer to the
   merged `main` commit in its own pull request. R4's CI refuses a pin whose
   UMRS commit has no green `ci-success`.
3. Deployment is the R4 repository's Ansible, run for the pinned commit.
   Merging here deploys nothing.

When a UMRS change needs a matching R4 change, the UMRS pull request merges
first; documents in R4 that cite `umrs/` paths land with or after the
pointer move.

## Contracts inside this repository

These hold on `main` and are checked here, not by the parent.

- **Core never imports R4.** `src/umrs` imports neither `umrs_r4` nor
  `r4_mcp`, lazy imports included (`tests/test_core_r4_extension_fence.py`).
  What UMRS and its clients share is `umrs-protocol`; R4-specific behaviour
  belongs in `packages/umrs-r4` and reaches core through the extension
  hooks, never the other way.
- **The core runs without the extension.** CI runs the suite once with no
  R4-side module installed and once with `umrs-r4`.
- **Layering.** Foundation packages (`model_registry`, `mcp`, `rag`,
  `pipeline_sdk`, `orchestrator`, `jobs`, `security`, `shared`, `inference`,
  `skills`, …) never import `umrs.api` or `umrs.server`; the exact contracts
  are in [.importlinter](../.importlinter).
- **Every API router is mounted or absent.** A router module under
  `src/umrs/api` is mounted by the sidecar registry or does not exist
  (`tests/test_surface_characterization.py`; `/umrs/context` is the one named
  dormant family).
- **Ratchets.** No new lint finding, no new function above complexity 9;
  baselines only shrink (`ratchets/`).
- **Migrations.** A fresh database migrates completely and idempotently, and
  a database built on the pre-merge `main` upgrades.
- **The documented install works.** The README's source-install command is
  run in a clean environment (`scripts/check_source_install.sh`).

## Surfaces other code builds on

The integration code that used to live on a second branch extends these
core surfaces. They are now in one tree, so a rename shows up in the same
pull request, but the R4 extension, site deployments and operators' scripts
still depend on them; change them deliberately.

1. **Endpoint API** (`src/umrs/api/endpoints.py`): `list_endpoints(...)` and
   the provisioning arguments `partition_override` and `nodelist_hint`.
2. **Durable job engine** (`src/umrs/orchestrator/durable.py`,
   `src/umrs/server/durable_job_runtime.py`): the orchestration service and
   the job-type lanes extensions add to.
3. **Config** (`src/umrs/server/config.py`, `src/umrs/shared/config.py`):
   never remove or redefine constants; never assign a module-level constant
   twice; resolution never yields `None` (MERGE_CONSTITUTION §2.1–2.2).
4. **Job adapters** (`src/umrs/jobs/adapters.py`), including
   `_resolve_registered_model()`.
5. **Rivault launcher** (`src/umrs/server/rivault_launcher.py`):
   `get_slurm_script_from_host()` and `get_slurm_node(script, model_type_key,
   job_id_to_use=..., sbatch_env=..., job_metadata=..., slurm_overrides=...)`.
6. **Model registry** (`src/umrs/model_registry/`): the registry handler
   interface.
7. **ZeroMQ core** (`src/umrs/core/MessageQueue.py`): each queue owns its
   `zmq.Context`; ZAP authenticators are tracked and stopped; both halves of
   session-CURVE (provider init in `server_umrs.py`, socket application in
   `MessageQueue._apply_socket_security`) stay wired (MERGE_CONSTITUTION
   §2.3–2.7).
8. **HTTP reload context**: `set_reload_context()` is called in
   `server_umrs.py` after initial config and before the sidecar starts
   (MERGE_CONSTITUTION §2.8).

[MERGE_CONSTITUTION.md](../MERGE_CONSTITUTION.md) is historical as a merge
procedure; the invariants cited above (its §2) still describe the code.

## What the R4 repository relies on

- The pinned commit is on `main` of `UMRS-org/umrs` and its `ci-success` is
  green.
- The three distributions install from the checkout with the names and
  versions above, and `umrs-protocol` stays stdlib-only.
- `umrs-r4` registers itself under `umrs.extensions` as `r4`; a server
  without it is still a working UMRS.
- The parent's gate can run on the submodule diff between two pins
  (`bash scripts/ci-lint-local.sh --umrs-changed`, from the R4 repository).

## Working from the R4 repository

```bash
git -C umrs fetch origin && git -C umrs checkout -b my-change origin/main
# edit, test, commit in umrs/, then push the branch and open a PR to UMRS-org/umrs main
# after the PR merges:
git -C umrs fetch origin && git -C umrs checkout <merged main commit>
git add umrs && git commit -m "chore(umrs): bump to <sha>: <why>"
```

Remote names differ per checkout (a fresh submodule clone calls
`UMRS-org/umrs` `origin`); the rule is the repository and branch, not the
remote name.
