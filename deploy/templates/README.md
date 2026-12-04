# UMRS Deployment Templates

Minimal, **site-agnostic** reference templates that show *how* to deploy the
UMRS service. Copy a template directory, fill in the placeholders (`<...>` and
empty secrets), and adapt to your site.

These are **starting points**, not turnkey deployments. The live, site-specific
deployments (e.g. `../rccs-cloud/`, `../umrs-front/`) were distilled into these
templates — refer to them for battle-tested details, but do not copy their
hardcoded hostnames, Lustre paths, or credentials.

## Which template do I want?

| Template | Topology | Use when |
|----------|----------|----------|
| [`login-node/`](login-node/) | UMRS runs **natively on the HPC login node**; `sbatch` is local. | You have direct shell + Slurm access on a login node and want the simplest possible deployment. |
| [`frontend-multi-hpc/`](frontend-multi-hpc/) | One **persistent frontend server** runs one containerized UMRS per cluster; each reaches its HPC backend **over SSH**. A gateway path-routes clients to each cluster. | You want a single stable entry point in front of **multiple** HPC clusters, decoupled from any one login node's uptime. |

```
  ┌─────────────────────────── login-node ───────────────────────────┐
  │  client ──HTTP/ZMQ──> UMRS (native, on login node) ──sbatch──> compute │
  └───────────────────────────────────────────────────────────────────┘

  ┌──────────────────────── frontend-multi-hpc ───────────────────────┐
  │            ┌─> UMRS(cluster-a) ──SSH──> login-a ──sbatch──> compute-a │
  │  client ──> gateway ─┤                                                │
  │            └─> UMRS(cluster-b) ──SSH──> login-b ──sbatch──> compute-b │
  └───────────────────────────────────────────────────────────────────┘
```

## Common invariants (both templates)

- Infra (Postgres + MinIO) runs in **rootless Podman** containers.
- Presigned S3 URLs are internal-only; external clients upload via the gateway.
- Inference containers stay **offline** (`TRANSFORMERS_OFFLINE=1`); only model
  staging jobs get egress.
- All secrets live in `.env` (never commit it). `env.example` documents every var.
- Deploy through Ansible for managed hosts — these templates document the shape
  of what Ansible converges, not an ad-hoc SSH workflow.

## Vision serving shim (`serve-vision.slurm`)

[`serve-vision.slurm`](serve-vision.slurm) serves one BentoML vision endpoint
(SAM3 by default) as its own Slurm job. It runs the canonical launcher
`src/umrs/mini-rivault-llm/serve-model.slurm` with profiles
`harness vision-bentoml` and rootless podman. It suits a site whose LLM
serving wrapper is something else (for example a Singularity `serve.slurm`)
but whose compute nodes run podman. It names no site value. Nothing selects it
by default: no job uses it until the operator does the steps below.

The shim exits 1 before any container starts when any of these is missing:
the site config file, `RIVAULT_DIR` with its `serve-model.slurm`, `podman` on
the node's PATH, `BENTOML_VISION_IMAGE`, `SAM3_MODEL_PATH` (an existing
directory), or an image source (`VISION_TARBALL` or
`RIVAULT_IMAGE_ARCHIVE_DIR`). The job env always wins. The shim fills only the
missing vision values from the site config (`UMRS_SITE_CONFIG`, default
`<wrapper dir>/site.yaml`).

### Site config keys (the operator's external `site.yaml`)

| Key | Job env | Value |
|-----|---------|-------|
| `runtime.vision_image` | `BENTOML_VISION_IMAGE` | Local image ref, e.g. `localhost/umrs-vision:latest` |
| `storage.vision_tarball` | `VISION_TARBALL` | Archive base path. The launcher loads `<base>-<arch>.tar` (`arm64` or `amd64`) and saves it there after a first build on a node |
| `runtime.image_archive_dir` | `RIVAULT_IMAGE_ARCHIVE_DIR` | Alternative image source: a directory of `<name>-<tag>-<arch>.tar` archives |
| `storage.sam3_model_path` | `SAM3_MODEL_PATH` | Directory with the staged SAM3 weights, readable from compute nodes |
| `extra.code_repo_dir` | `RIVAULT_DIR`, `UMRS_SRC_DIR` | Submit-host path of the pinned UMRS checkout. The backend derives both for this shim's file name (`site_config.wrapper_code_source_defaults`) |

### Selecting the shim for a vision model

`env["SLURM_WRAPPER_SCRIPT"]` chooses the wrapper per job and wins over the
site-wide `extra.slurm_wrapper_script` (`orchestrator/remote_slurm_backend.py`,
`_get_wrapper_script`). Set it in the model's entry of the provision roster
that the front publishes through `UMRS_PROVISION_ROSTER`. The entry's
`env_vars` reach the job through the curated serving plan (`api/endpoints.py`,
`_plan_apply_env`). `_apply_vision_env` does not choose a wrapper: it sets only
`VISION_REQUIRE_PRESIGNED_URLS`, `TRANSFORMERS_OFFLINE`, `HF_HUB_OFFLINE` and
`BENTOML_VISION_IMAGE`.

```yaml
endpoints:
  - model: sam3-vision
    gpu_count: 1
    env_vars:
      SLURM_WRAPPER_SCRIPT: <ops site dir on the submit host>/serve-vision.slurm
```

Put a copy of this shim next to the site's `site.yaml`, as with
`serve-model.slurm`. The backend's default `RIVAULT_WRAPPER_DIR` is the shim's
directory, so it then holds the site config. To run the shim straight from the
pinned checkout instead, add `RIVAULT_WRAPPER_DIR: <ops site dir>` to the same
`env_vars`.

### Catalog entry

An admin registers one system-scope BentoML entry:

```bash
r4 model register sam3-vision --path <storage.sam3_model_path> --scope system \
  --type vision --backend bentoml --service-kind bentoml_vision \
  --launch-profile harness --launch-profile vision-bentoml \
  --container-image <runtime.vision_image> --vision-adapter sam3
```

### Host legs (operator)

1. Build the vision image for the compute architecture from
   `src/umrs/vision_service/Dockerfile` (CUDA 13 wheels; BentoML listens on
   port 3000 in the container) and save it as the `storage.vision_tarball`
   archive. Or let the first job build and save it, on a node with package
   egress.
2. Accept the SAM3 weights licence, download the weights and stage them under
   `storage.sam3_model_path`.
3. Set the site config keys and the roster entry above, and register the
   catalog entry.
4. Check with `r4 endpoint up sam3-vision` and one SAM3 segmentation step.
