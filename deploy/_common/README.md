# `deploy/_common` — shared cluster harness

Single implementation of the per-cluster deployment harness scripts.

## Why

These scripts previously existed as near-identical copies in every cluster
directory. Their tunnel targets, ports, profiles, model roots and install
behavior drifted invisibly. Consolidation keeps those mechanics in one generic
implementation while external site configuration supplies the values.
`setup_server.sh` installs `protocol/` (umrs-protocol) before r4-contracts from
local paths only and fails when either checkout is missing.

See [ADR-019](../../../docs/adr/019-deployment-tree-consolidation.md).

## How it works

Nothing here is invoked directly. Each cluster directory holds a shim per
script that exports `UMRS_CLUSTER_DIR` and execs the shared implementation:

```bash
UMRS_CLUSTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UMRS_CLUSTER_DIR
exec "${UMRS_CLUSTER_DIR}/../_common/start.sh" "$@"
```

`cluster-context.sh` — sourced first by every shared script — resolves that
directory and loads the cluster's `cluster.env`. All state (`.env`, `.venv`,
`logs/`, `server.pid`, `site.yaml`) stays in the cluster directory, so the
operator- and Ansible-facing contract is unchanged:

```bash
cd deploy/<cluster> && ./start.sh
```

This matters because Ansible invokes these by path — `roles/login_node/tasks/rccs.yaml`
and `roles/front_end/tasks/umrs-front.yaml` call `start.sh`, `stop.sh`,
`setup_server.sh` and `health_check_server.sh` directly.

## Per-cluster parameters

Set in the external site directory's `cluster.env`. Generic defaults apply only
where they are not site-specific; `UMRS_MODEL_ROOT` is required explicitly.

| Variable | Purpose |
|---|---|
| `UMRS_CLUSTER` | Cluster identity; defaults to the directory name |
| `UMRS_SITE_NAME` | Expected `name:` in `site.yaml`; defaults to the site directory name |
| `UMRS_MODEL_ROOT` | Required fallback model root; `site.yaml` `storage.model_cache_dir` wins when loadable |
| `UMRS_SSH_ALIAS` | Login-node SSH alias, used by `ssh_tunnel.sh` and operator hints |
| `UMRS_GATEWAY_PORT` | Local gateway port selected by the external site configuration |
| `UMRS_CLIENT_PROFILE` | Connection profile name written by `setup_client.sh` |
| `UMRS_PARTITIONS` | Slurm partitions swept by `harness_probe.sh` |

## What stays per-cluster

Data and cluster-specific configuration are **not** shared: `site.yaml`,
`.env` / `env.example`, `docker-compose.yml`, `pool-*.yaml`, `*.slurm`,
`s3cfg`, `conf_umrs.json`, `client/`, `user_files/`.

## Site-specific lifecycle choices

A site may retain its own lifecycle shim when its topology differs from the
shared hybrid implementation. That choice and the historical migration notes
belong to the external operations tree; do not encode them as defaults here.

## Venue contract (ADR-045) — what a compute job may assume

`src/umrs/mini-rivault-llm/venue.sh` is sourced by the wrapper, by
`harness_probe.sh` and by `stage_images.sh`, so the probe validates exactly the
code a serving job runs:

| Concern | Mechanism | site.yaml knob |
|---|---|---|
| podman configuration | job-private `storage.conf`/`containers.conf` via `CONTAINERS_STORAGE_CONF`/`CONTAINERS_CONF`; node-local graphroot + network config dir; runroot under `$XDG_RUNTIME_DIR`; state DB re-pinned when idle. Nothing under `~/.config/containers` or `~/.config/cni` is touched — `$HOME` is shared across nodes. | `runtime.storage_root`, `runtime.network_config_dir`, `runtime.cgroup_manager` |
| private network | dead-job networks reaped (Slurm's view of liveness), then a /24 from the pool walked from `jobid % 254 + 1`, podman's allocator last; every failed attempt printed | `network.private_subnet_pool` (default `172.16.0.0/16`) |
| images | node store → `<archive_dir>/<name>-<tag>-<arch>.tar` (`podman load`) → pull → refuse naming the archive | `runtime.image_archive_dir` |
| GPU | override generated from `/dev/nvidia*` and the host's driver libraries | — |

`stage_images.sh` builds the declared egress-guard image (ADR-040 D4) from the
parent code checkout — on a compute node of the target architecture via `srun`
when the login node's differs — and writes the archive. The external login-node
inventory selects whether Ansible runs it with `--if-missing`.

## Adding a cluster

1. Create `<external-ops-root>/sites/<site>/` with `site.yaml` (start from
   `templates/login-node/site.yaml`; fill `partition_profiles`,
   `runtime.image_archive_dir`, `network.private_subnet_pool`; a front overlay
   may `extends:` the compute file), `env.example`, `docker-compose.yml`.
2. Write `cluster.env` in that external directory.
3. Add its lifecycle shims and wrappers, starting from `deploy/templates/`.
   `serve-model.slurm` locates everything from `RIVAULT_WRAPPER_DIR`; it needs
   no paths, cleanup or per-site logic in the generic template.
4. `./harness_probe.sh` — every partition must report `VENUE_CONFIG=ok`,
   `NETWORK_CREATED=yes`, and `EGRESS_GUARD_IMAGE=ready` (or `not_declared`).
5. `./stage_images.sh` when the site declares `network.egress_proxy_image`.
   Core names no serving image or command (ADR-117 D10, 2026-11-22): a site
   that allows egress also declares `network.egress_proxy_command` (run as
   `<command> --port N`), and one that allows custom MCP mounts declares
   `runtime.mcp_custom_image` + `runtime.mcp_custom_command`; else refused.
   Core names no site either (U3 S6e-2, 2026-11-22): a front that runs
   cluster-venue loops declares `network.gateway_base` (the public base its
   cluster jobs call back; its host is the loop's only egress destination)
   and `runtime.loop_job_image`; a front that trains adapters declares
   `extra.finetune_site` (optional `extra.finetune_wrapper`); else refused.
6. Supply the external Ansible inventory explicitly; deploy through Ansible only.
