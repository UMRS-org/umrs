#!/bin/bash

SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
    _resolved_script="$(readlink -f "$SCRIPT_PATH" 2>/dev/null || true)"
    if [[ -n "$_resolved_script" ]]; then
        SCRIPT_PATH="$_resolved_script"
    fi
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# ADR-045 venue library: job-private container config (D1), private-network
# pool + garbage collection (D2), image staging (D3), host-probed GPU override
# (D4). Shared with deploy/_common/harness_probe.sh and stage_images.sh so the
# very same code is exercised on a venue before a serving job ever runs there.
# shellcheck source=venue.sh
source "${SCRIPT_DIR}/venue.sh"
# Vendored podman-compose (>=1.2): compute-node PATH prefix when $HOME carries
# one; the distro shim (1.0.x) cannot parse --profile and its version gate
# misreads its embedded podman version as the shim version, so compose calls
# fail with "invalid choice 'harness'" (live 2026-09-09 bdrt; was a nimbus
# hot-patch until now — see §6b-3/§8 housekeeping).
if [ -r "$HOME/venvs/pc-all/bin/podman-compose" ]; then
    export PATH="$HOME/venvs/pc-all/bin:$PATH"
fi

# ─── GOMAXPROCS: prevent Go-based services from NPROC exhaustion ─────────────
# Default to 1 if not already set by the outer wrapper or environment.
export GOMAXPROCS="${GOMAXPROCS:-1}"

# ─── Decode base64-transported env values ────────────────────────────────────
# Slurm `sbatch --export` is a comma-delimited KEY=VALUE list with NO escaping,
# so the control plane base64-encodes any value containing a comma (e.g. the
# VLLM_SPECULATIVE_CONFIG JSON) and passes it under a "<NAME>_B64" key. Decode
# every "*_B64" variable back to its original name here — before any consumer
# (env.<uuid> generation, compose interpolation, or the vLLM exec) reads it.
# No-op when no such variables are present.
for _b64_name in $(compgen -v | grep '_B64$' || true); do
    _orig_name="${_b64_name%_B64}"
    _b64_value="${!_b64_name}"
    if _decoded="$(printf '%s' "$_b64_value" | base64 -d 2>/dev/null)"; then
        export "${_orig_name}=${_decoded}"
    fi
    unset "$_b64_name"
done
unset _b64_name _orig_name _b64_value _decoded

# ─── Decode hex-transported env values (RCCS-proxy-safe lane) ───────────────
# The wrapper-job export wire has two traps: values with SPACES cannot be
# shell-quoted on this flow (the RCCS per-user SSH proxy charset whitelist
# rejects quotes), and `sbatch --export` is comma-delimited with no escaping.
# The control plane therefore hex-encodes any such value into "<NAME>_HEX".
# Hex is `[0-9a-f]` only, so the whole command line always satisfies the proxy
# charset. Decode by mapping every byte pair to the corresponding \xNN escape
# for `printf %b` (native bash, no child interpreters, no eval). A trailing
# `{target}_B64` decode above is kept for backward compatibility.
for _hex_name in $(compgen -v | grep -E '_HEX$' || true); do
    _orig_name="${_hex_name%_HEX}"
    _hex_value="${!_hex_name}"
    if _esc="$(printf '%s' "$_hex_value" | sed 's/\(..\)/\\x\1/g' 2>/dev/null)" \
        && _decoded="$(printf '%b' "$_esc" 2>/dev/null)"; then
        export "${_orig_name}=${_decoded}"
    fi
    unset "$_hex_name"
done
unset _hex_name _orig_name _hex_value _esc _decoded

# ─── Operator-declared vLLM source patches (M6, shared single/MN lane) ──────
# Resolve `VLLM_PATCHES` (space-separated "src:target:sha256" triplets) ONCE,
# before env.<uuid> is written, so every launch flavor gets consistent mounts:
#   - single-node compose: VLLM_PATCH_SRC_VOLS / VLLM_PATCH_TGT_VOLS scalars
#     interpolated by serve-model.yaml (first patch; recipes needing more than
#     one target on the compose lane must extend the yaml mounts list),
#   - multi-node Ray branch: every patch appended into _mn_vllm_args via the
#     _VLLM_PATCH_MOUNTS array consumed below.
# Each entry is sha256-verified on the control node, fail-closed.
_VLLM_PATCH_MOUNTS=()
_apply_vllm_patches() {
    [[ -n "${VLLM_PATCHES:-}" ]] || return 0
    local _p_src _p_tgt _p_sha _actual
    for _patch_spec in ${VLLM_PATCHES}; do
        IFS=':' read -r _p_src _p_tgt _p_sha <<<"${_patch_spec}"
        if [[ -z "${_p_src}" || -z "${_p_tgt}" ]]; then
            echo "[rivault] FAIL: malformed patch entry: ${_patch_spec} (need src:target:sha256)"; exit 1
        fi
        if [[ ! -f "${_p_src}" ]]; then
            echo "[rivault] FAIL: patch source missing: ${_p_src}"; exit 1
        fi
        if [[ "${_p_tgt}" != /usr/local/lib/* && "${_p_tgt}" != /venv/* && "${_p_tgt}" != /opt/* ]]; then
            echo "[rivault] FAIL: patch target outside allowed library roots: ${_p_tgt}"; exit 1
        fi
        if [[ "${_p_sha}" =~ ^[0-9a-f]{64}$ ]]; then
            _actual="$(sha256sum "${_p_src}" 2>/dev/null | awk '{print $1}')"
            if [[ "${_actual}" != "${_p_sha}" ]]; then
                echo "[rivault] FAIL: sha256 mismatch for ${_p_src}: got ${_actual}, expected ${_p_sha}"; exit 1
            fi
        elif [[ -n "${_p_sha}" ]]; then
            echo "[rivault] FAIL: invalid patch sha provided for ${_p_src}: ${_p_sha}"; exit 1
        fi
        echo "[rivault] Patch: verified ${_p_src} -> ${_p_tgt} (sha=${_p_sha})"
        _VLLM_PATCH_MOUNTS+=( -v "${_p_src}:${_p_tgt}:ro" )
        if [[ -z "${VLLM_PATCH_SRC_VOLS:-}" ]]; then
            export VLLM_PATCH_SRC_VOLS="${_p_src}"
            export VLLM_PATCH_TGT_VOLS="${_p_tgt}"
        fi
    done
}
_apply_vllm_patches

load_site_env_defaults() {
    local python_bin
    local rendered_exports
    local loader_err

    python_bin="$(command -v python3 || true)"
    [[ -n "$python_bin" ]] || return 0
    loader_err="$(mktemp "${TMPDIR:-/tmp}/rivault-site-env.XXXXXX" 2>/dev/null)" || loader_err=/dev/null

    rendered_exports="$({
        PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
            UMRS_SITE_CONFIG="${UMRS_SITE_CONFIG:-}" \
            "$python_bin" - <<'PY'
import os
import shlex

from umrs.orchestrator.site_config import load_site_config

try:
    path = os.environ.get("UMRS_SITE_CONFIG") or None
    cfg = load_site_config(path)
except FileNotFoundError:
    raise SystemExit(0)

present = {key for key, value in os.environ.items() if value}
partition = (
    os.environ.get("SLURM_JOB_PARTITION") or os.environ.get("SLURM_PARTITION") or ""
).split(",")[0].strip()
# Site defaults first, then the partition profile (more specific) over them.
# Neither overrides a value the job was submitted with (ADR-008 no-overwrite),
# so pool-roster / request env always wins over site.yaml.
layers = [cfg.to_env()]
if partition:
    layers.append(cfg.partition_env(partition))
for layer in layers:
    for key, value in sorted(layer.items()):
        if key in present:
            continue
        print(f"export {key}={shlex.quote(str(value))}")
PY
    } 2>"${loader_err}")" || {
        # Never silent (2026-11-05): on rccs this loader failed on every job
        # (python3 there has no psycopg2, which umrs.orchestrator imports), so
        # no site or partition-profile default ever reached the wrapper.
        echo "[rivault] WARNING: site.yaml/partition-profile env defaults NOT applied; the loader failed: $(tail -n 1 "${loader_err}" 2>/dev/null)" >&2
        if [[ "${loader_err}" != /dev/null ]]; then rm -f "${loader_err}"; fi
        return 0
    }
    if [[ "${loader_err}" != /dev/null ]]; then rm -f "${loader_err}"; fi

    if [[ -n "$rendered_exports" ]]; then
        eval "$rendered_exports"
    fi
}

load_site_env_defaults

mask_secret_state() {
    if [[ -n "${1:-}" ]]; then
        printf '%s' '<set>'
    else
        printf '%s' '<unset>'
    fi
}

# ─── Bounded compose-up ─────────────────────────────────────────────────────
# Live finding (2026-09-07, rccs exit-stack): `podman-compose up` wedged
# silently for ~7 h on a crashed-stack signature instead of exiting nonzero;
# only an operator kill ended it. Every `up` now rides timeout(1) with a
# named diagnostic; RIVAULT_COMPOSE_UP_TIMEOUT_SEC overrides the bound.
RIVAULT_COMPOSE_UP_TIMEOUT_SEC="${RIVAULT_COMPOSE_UP_TIMEOUT_SEC:-180}"
_rivault_compose_up() {
    local out rc
    out="$(timeout "${RIVAULT_COMPOSE_UP_TIMEOUT_SEC}" "$@" 2>&1)"
    rc=$?
    printf '%s\n' "${out}"
    if [[ ${rc} -eq 124 ]]; then
        echo "[rivault] ERROR: compose up exceeded ${RIVAULT_COMPOSE_UP_TIMEOUT_SEC}s — wedged (killed); check stack state" >&2
    fi
    return "${rc}"
}

# ─── Task 4: assert-offline — fail fast if offline invariants violated ──────
# Establish the batch-shell offline posture BEFORE asserting: these vars are
# passed to podman via -e later, but the assert runs at batch-shell scope where
# they would otherwise be unset (regression: every provision died in ~10s).
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
_assert_offline_invariants() {
    local failed=0
    for _var in TRANSFORMERS_OFFLINE HF_HUB_OFFLINE; do
        if [ "${!_var:-0}" != "1" ]; then
            echo "FAIL: ${_var}=${!_var:-not set} (expected 1)"
            failed=1
        fi
    done
    for _var in http_proxy HTTP_PROXY https_proxy HTTPS_PROXY; do
        if [ -n "${!_var:-}" ]; then
            echo "FAIL: ${_var} is set — proxy forbidden in offline mode"
            failed=1
        fi
    done
    if [ "$failed" -ne 0 ]; then
        echo "FAIL: offline invariants violated. Refusing to start inference."
        exit 1
    fi
    echo "OK: offline invariants satisfied."
}
_assert_offline_invariants

# ADR-045 D1: job-private podman configuration. This wrapper used to write
# ~/.config/containers/storage.conf with THIS job's runroot. $HOME is shared
# across nodes on RCCS (and most HPC sites), so every job start repointed the
# still-running jobs' podman state; their teardown then failed and left the
# networks/containers behind that eventually exhausted the fixed subnets
# (jobs 379190/379193/379194, 2026-09-07). The graphroot and the network
# config dir are node-local and shared across this user's jobs (image cache);
# the runroot follows the job's XDG_RUNTIME_DIR (podman's rootless default and
# the only place it honours) and the state database is re-pinned to it when it
# still names a dead job's dir and nothing is running. Only the conf files are
# per job; podman reads them via CONTAINERS_STORAGE_CONF / CONTAINERS_CONF.
# site.yaml runtime.storage_root / network_config_dir / cgroup_manager arrive
# as RIVAULT_STORAGE_ROOT / RIVAULT_NETWORK_CONFIG_DIR / RIVAULT_CGROUP_MANAGER.
rivault_venue_prepare "${SLURM_JOB_ID:-$$}" "${RIVAULT_CGROUP_MANAGER:-cgroupfs}" \
    || { echo "[rivault] FATAL: cannot prepare the job-private podman configuration"; exit 1; }

# Chroot isolation (user-NS GID mapping gap on compute nodes)
export BUILDAH_ISOLATION=chroot
export CONTAINERS_BUILDAH_ISOLATION=chroot

uuid=$(cat /proc/sys/kernel/random/uuid)

# Job-scoped names prevent cross-job collisions on shared nodes.
RIVAULT_COMPOSE_PROJECT="${RIVAULT_COMPOSE_PROJECT:-rivault-${SLURM_JOB_ID:-$uuid}}"
RIVAULT_EXIT_PROJECT="${RIVAULT_EXIT_PROJECT:-exit-${SLURM_JOB_ID:-$uuid}}"
RIVAULT_NETWORK_NAME="${RIVAULT_NETWORK_NAME:-genai-private-net-${SLURM_JOB_ID:-$uuid}}"
export RIVAULT_COMPOSE_PROJECT RIVAULT_EXIT_PROJECT RIVAULT_NETWORK_NAME

prepare_mcp_mount_overlay() {
    [[ -n "${RIVAULT_MCP_MOUNTS_JSON:-}" ]] || return 0

    local overlay="./runtime-mounts/${uuid}/mcp-servers"
    mkdir -p "$overlay"

    MCP_MOUNT_OVERLAY="$overlay" python3 - <<'PY'
import json
import os
import shutil
from pathlib import Path

root = Path(os.environ["MCP_MOUNT_OVERLAY"]).resolve()
mounts = json.loads(os.environ.get("RIVAULT_MCP_MOUNTS_JSON", "[]"))
for mount in mounts:
    source = Path(str(mount.get("source", ""))).expanduser().resolve()
    target = str(mount.get("target", "/mcp-servers")).strip() or "/mcp-servers"
    if not source.exists():
        raise SystemExit(f"MCP mount source does not exist: {source}")
    normalized_target = target.rstrip("/") or "/"
    if normalized_target != "/mcp-servers" and not normalized_target.startswith("/mcp-servers/"):
        raise SystemExit(f"MCP mount target escapes /mcp-servers: {target}")
    relative = normalized_target.removeprefix("/mcp-servers").strip("/") or source.name
    destination = (root / relative).resolve()
    if root not in (destination, *destination.parents):
        raise SystemExit(f"MCP mount target escapes /mcp-servers: {target}")
    if destination.exists() or destination.is_symlink():
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination, symlinks=True)
    else:
        shutil.copy2(source, destination)
PY
    export MCP_SERVERS_PATH="$overlay"
}

prepare_mcp_mount_overlay

# ─── Derive vLLM model-path variables from orchestrator env ──────────────────
# VLLM_MODEL_PATH (host filesystem path) is set by the orchestrator when it
# provisions an endpoint for a registered model.  When absent, fall back to the
# legacy HuggingFace-cache layout.
_vllm_host_model_path="${VLLM_HOST_MODEL_PATH:-${VLLM_MODEL_PATH:-}}"
if [[ -z "$_vllm_host_model_path" ]]; then
    _hf_cache="${VLLM_PATH_TO_HUGGINGFACE:-./models/vllm/huggingface}"
    _model_id="${VLLM_MODEL:-Qwen/Qwen3-0.6B}"
    _vllm_host_model_path="${_hf_cache}/hub/models--$(echo "$_model_id" | sed 's|/|--|g')/snapshots"
fi

# ─── Resolve through HuggingFace cache snapshots layout ──────────────────────
# HF cache stores model weights under snapshots/<commit-hash>/.  If the
# resolved path ends in a "snapshots" directory, or doesn't contain
# config.json directly, descend into the first subdirectory that does.
# This fixes "Invalid repository ID or local directory" errors from vLLM.
_resolve_model_dir() {
    local dir="$1"
    # Already contains config.json → use as-is
    if [[ -f "${dir}/config.json" || -f "${dir}/params.json" ]]; then
        echo "$dir"
        return
    fi
    # Look for config.json one level down (snapshots/<hash>/ or named subdir)
    local candidate
    for candidate in "${dir}"/*/; do
        [[ -d "$candidate" ]] || continue
        if [[ -f "${candidate}config.json" || -f "${candidate}params.json" ]]; then
            # Remove trailing slash
            echo "${candidate%/}"
            return
        fi
    done
    # Fallback: return original (let vLLM produce a clear error)
    echo "$dir"
}

if [[ -d "$_vllm_host_model_path" ]]; then
    _vllm_host_model_path="$(_resolve_model_dir "$_vllm_host_model_path")"
fi

# ─── Handle HF cache symlinks ────────────────────────────────────────────────
# HF cache snapshot directories contain symlinks like config.json → ../../blobs/xxx.
# If we bind-mount only the snapshot dir, symlinks break inside the container.
# Detect this case and mount the full HF model directory instead, adjusting
# the container model path to the correct subdirectory.
_vllm_host_mount_path="${_vllm_host_model_path}"
_vllm_container_model_subdir=""
if [[ -L "${_vllm_host_model_path}/config.json" || -L "${_vllm_host_model_path}/params.json" ]]; then
    # Symlinks detected — need to mount the parent model dir (includes blobs/)
    # Path structure: .../hub/models--org--name/snapshots/<hash>
    _model_root="${_vllm_host_model_path}"
    # Walk up until we find the blobs/ sibling directory
    while [[ "$_model_root" != "/" && ! -d "${_model_root}/blobs" ]]; do
        _model_root="$(dirname "$_model_root")"
    done
    if [[ -d "${_model_root}/blobs" ]]; then
        # Compute relative path from model root to snapshot
        _rel_path="${_vllm_host_model_path#${_model_root}/}"
        _vllm_host_mount_path="${_model_root}"
        _vllm_container_model_subdir="/${_rel_path}"
    fi
fi
_vllm_mount_name="$(basename "$_vllm_host_mount_path")"
# VLLM_HOST_MODEL_PATH is the bind-mount source (may be model root or snapshot)
_vllm_host_model_path="${_vllm_host_mount_path}"
# VLLM_CONTAINER_MODEL_PATH is the bind-mount target in the container
_vllm_container_model_path="${VLLM_CONTAINER_MODEL_PATH:-/models/${_vllm_mount_name}}"
# VLLM_MODEL_REF is what vLLM --model receives (may include subdirectory)
_vllm_model_ref="${VLLM_MODEL_REF:-${_vllm_container_model_path}${_vllm_container_model_subdir}}"
_vllm_served_model_name="${VLLM_SERVED_MODEL_NAME:-${VLLM_MODEL:-Qwen/Qwen3-0.6B}}"

# ─── Resolve tokenizer path for GGUF / separate-tokenizer models ─────────────
# vLLM needs a real tokenizer directory when the model path is a GGUF file.
# If VLLM_TOKENIZER_HOST_PATH is provided, bind-mount it into the container.
# If VLLM_TOKENIZER_ARGS is not set but VLLM_TOKENIZER is, build the CLI arg.
_vllm_tokenizer_host_path="${VLLM_TOKENIZER_HOST_PATH:-}"
_vllm_tokenizer_container_path="${VLLM_TOKENIZER_CONTAINER_PATH:-/tokenizer}"
if [[ -z "$_vllm_tokenizer_host_path" && -n "${VLLM_TOKENIZER:-}" ]]; then
    if [[ "${VLLM_TOKENIZER}" == /* ]]; then
        _vllm_tokenizer_host_path="${VLLM_TOKENIZER}"
    else
        # Treat as a directory under the HF cache root
        _vllm_tokenizer_host_path="${VLLM_PATH_TO_HUGGINGFACE:-./models/vllm/huggingface}/hub/models--$(echo "$VLLM_TOKENIZER" | sed 's|/|--|g')/snapshots"
        if [[ -d "$_vllm_tokenizer_host_path" ]]; then
            _vllm_tokenizer_host_path="$(_resolve_model_dir "$_vllm_tokenizer_host_path")"
        fi
    fi
fi
# ─── Handle HF cache symlinks in tokenizer path (mirrors model path L220) ───
# HF cache snapshot dirs contain symlinks (tokenizer.json -> ../../blobs/xxx).
# Binding ONLY the snapshot dir drops the blobs/ sibling so symlinks break
# inside the container -> "Couldn't instantiate the backend tokenizer" (vLLM
# VllmConfig validation fails before model load). Mount the full HF model
# directory (includes blobs/) and point --tokenizer at the snapshot subdir.
_vllm_tokenizer_arg_path="${_vllm_tokenizer_container_path}"
if [[ -n "$_vllm_tokenizer_host_path" && -d "$_vllm_tokenizer_host_path" ]]; then
    if [[ -L "${_vllm_tokenizer_host_path}/tokenizer.json" || -L "${_vllm_tokenizer_host_path}/tokenizer_config.json" ]]; then
        _tok_model_root="${_vllm_tokenizer_host_path}"
        while [[ "$_tok_model_root" != "/" && ! -d "${_tok_model_root}/blobs" ]]; do
            _tok_model_root="$(dirname "$_tok_model_root")"
        done
        if [[ -d "${_tok_model_root}/blobs" ]]; then
            _tok_rel_path="${_vllm_tokenizer_host_path#${_tok_model_root}/}"
            _vllm_tokenizer_host_path="${_tok_model_root}"
            _vllm_tokenizer_arg_path="${_vllm_tokenizer_container_path}/${_tok_rel_path}"
        fi
    fi
fi
_vllm_tokenizer_args="${VLLM_TOKENIZER_ARGS:-}"
if [[ -z "$_vllm_tokenizer_args" && -n "${VLLM_TOKENIZER:-}" ]]; then
    _vllm_tokenizer_args=" --tokenizer=${_vllm_tokenizer_arg_path}"
fi
if [[ -n "${VLLM_TRUST_REMOTE_CODE:-}" ]]; then
    _vllm_tokenizer_args="${_vllm_tokenizer_args} --trust-remote-code"
fi
# NVFP4/quantized-MoE checkpoints (e.g. Qwen3.6-35B-A3B-NVFP4 on GB10) must pin a
# quant-aware fused-MoE backend. Otherwise vLLM auto-selects the "Unquantized MoE
# backend" for the experts, which registers no per-expert input_scale param and
# aborts weight-load with KeyError: '...experts.w2_input_scale'. `marlin` is the
# DGX Spark (GB10) NVFP4 MoE backend from the vLLM recipe.
if [[ -n "${VLLM_MOE_BACKEND:-}" ]]; then
    _vllm_tokenizer_args="${_vllm_tokenizer_args} --moe-backend ${VLLM_MOE_BACKEND}"
fi

# Merge the roster/pool-supplied VLLM_EXTRA_ARGS (arbitrary vLLM flags declared
# in an endpoint's env_vars, e.g. DSpark's --kv-cache-dtype)
# with the tokenizer/trust/moe flags derived above into ONE value that reaches
# BOTH launch paths:
#   • single-node: podman-compose interpolates ${VLLM_EXTRA_ARGS}; the process
#     env takes precedence over --env-file, so we export the merged value to
#     keep the compose interpolation and the env file in agreement.
#   • multi-node: `podman run --env-file env.<uuid>` does NOT inherit the job
#     shell env, so the merged value MUST be written into env.<uuid> (see the
#     VLLM_EXTRA_ARGS line in the heredoc below). Without this merge every
#     roster flag is silently dropped on the multi-node head/worker containers.
_roster_extra_args="${VLLM_EXTRA_ARGS:-}"
_vllm_extra_args="${_vllm_tokenizer_args}${_roster_extra_args:+ ${_roster_extra_args}}"
_vllm_extra_args="${_vllm_extra_args# }"   # strip a single leading space
export VLLM_EXTRA_ARGS="${_vllm_extra_args}"

NGINX_LITELLM_DOCKER_PORT="${LITELLM_PORT:-${NGINX_LITELLM_DOCKER_PORT:-$(shuf -i 1025-65535 -n 1)}}"
export NGINX_LITELLM_DOCKER_PORT

# H-1 launcher realpath re-check (2026-10-19): the host-side provision rules
# (orchestrator/caller_roots.py) resolve bind sources lexically at request
# time on the UMRS host. That misses two holes: a symlink or bind point the
# caller re-points AFTER approval (TOCTOU), and path layouts that exist only
# on this node. When the provision wrote RIVAULT_CALLER_ROOTS_JSON into the
# launch env (non-admin seams), resolve every bind source with realpath and
# fail closed on any escape — before the env file or any bind argument is
# emitted. Empty value ⇒ legacy/admin path (no gate). Keep the bucket and
# the logic verbatim in sync with caller_mount_escapes.
_caller_roots_gate() {
    [[ -n "${RIVAULT_CALLER_ROOTS_JSON:-}" ]] || return 0

    RIVAULT_CALLER_ROOTS_JSON="${RIVAULT_CALLER_ROOTS_JSON}" \
    GATE_VLLM_MODEL_PATH="$_vllm_host_model_path" \
    GATE_TOKENIZER_PATH="${_vllm_tokenizer_host_path:-}" \
    GATE_PATCH_SRC="${VLLM_PATCH_SRC_VOLS:-}" \
    GATE_PROJECT_DATA="${PROJECT_DATA_PATH:-}" \
    GATE_RAG_INDEX="${RAG_INDEX_PATH:-}" \
    GATE_SAM3="${SAM3_MODEL_PATH:-}" \
    GATE_HMAE="${HMAE_MODEL_PATH:-}" \
    GATE_VISION="${VISION_MODEL_PATH:-}" \
    GATE_USER_MODEL="${USER_MODEL_PATH:-}" \
    python3 - <<'PY'
import json
import os
import sys
from pathlib import Path

roots = [Path(p).expanduser().resolve() for p in json.loads(os.environ["RIVAULT_CALLER_ROOTS_JSON"])]
named = {
    "VLLM_HOST_MODEL_PATH": os.environ.get("GATE_VLLM_MODEL_PATH", ""),
    "VLLM_TOKENIZER_HOST_PATH": os.environ.get("GATE_TOKENIZER_PATH", ""),
    "VLLM_PATCH_SRC_VOLS": os.environ.get("GATE_PATCH_SRC", ""),
    "PROJECT_DATA_PATH": os.environ.get("GATE_PROJECT_DATA", ""),
    "RAG_INDEX_PATH": os.environ.get("GATE_RAG_INDEX", ""),
    "SAM3_MODEL_PATH": os.environ.get("GATE_SAM3", ""),
    "HMAE_MODEL_PATH": os.environ.get("GATE_HMAE", ""),
    "VISION_MODEL_PATH": os.environ.get("GATE_VISION", ""),
    "USER_MODEL_PATH": os.environ.get("GATE_USER_MODEL", ""),
}
violations = []
for name, source in named.items():
    if not source:
        continue
    resolved = Path(source).expanduser().resolve()
    if not any(root == resolved or root in resolved.parents for root in roots):
        violations.append(f"{name}={resolved}")
if violations:
    listed = "; ".join(violations)
    sys.stderr.write(
        f"[rivault] FAIL: bind source escapes caller mount roots ({listed}) — "
        "re-pointed after approval (TOCTOU) or a node-local alias. Roots: "
        + ", ".join(str(r) for r in roots)
        + "\n"
    )
    raise SystemExit(1)
PY
}

_caller_roots_gate

# Profiles must be resolved before writing env.${uuid}; several generated
# values, especially LiteLLM database settings, depend on active profiles.
RIVAULT_PROFILES=${RIVAULT_PROFILES:-"harness vllm"}
if [[ -n "${RIVAULT_EXTRA_PROFILES:-}" ]]; then
    for _extra_profile in $RIVAULT_EXTRA_PROFILES; do
        if [[ " ${RIVAULT_PROFILES} " != *" ${_extra_profile} "* ]]; then
            RIVAULT_PROFILES="${RIVAULT_PROFILES} ${_extra_profile}"
        fi
    done
fi

_litellm_db_profile_active=0
if [[ " ${RIVAULT_PROFILES} " == *" litellm-db "* ]]; then
    _litellm_db_profile_active=1
fi
_litellm_postgres_user="${LITELLM_POSTGRES_USER:-postgres}"
_litellm_postgres_password="${LITELLM_POSTGRES_PASSWORD:-litellm}"
_litellm_postgres_db="${LITELLM_POSTGRES_DB:-litellm}"
_litellm_database_url_default=""
if [[ "${_litellm_db_profile_active}" -eq 1 ]]; then
    _litellm_database_url_default="postgresql://${_litellm_postgres_user}:${_litellm_postgres_password}@ll-postgres:5432/${_litellm_postgres_db}"
fi
# The URL the env file below hands LiteLLM; the DB override passes it on
# only when it is non-empty (see DbOverride).
_litellm_database_url="${LITELLM_DATABASE_URL:-${_litellm_database_url_default}}"
_litellm_db_sql_migrations_default="false"
if [[ "${_litellm_db_profile_active}" -eq 1 ]]; then
    _litellm_db_sql_migrations_default="true"
fi
_litellm_db_sql_migrations="${LITELLM_DB_SQL_MIGRATIONS:-${_litellm_db_sql_migrations_default}}"
_litellm_disable_schema_update_default="true"
if [[ "${_litellm_db_sql_migrations}" != "true" && ( "${_litellm_db_profile_active}" -eq 1 || -n "${LITELLM_DATABASE_URL:-}" ) ]]; then
    _litellm_disable_schema_update_default="false"
fi

# Proxy resolution: point to egress-guard only when the 'egress' profile is
# active (i.e. egress-guard container will actually be running). When
# HTTPS_PROXY is set to a non-running service, aiohttp creates a default SSL
# context at session creation time and applies it to ALL connections including
# internal HTTP ones (LiteLLM → vLLM), causing spurious ssl:<SSLContext>
# ConnectionRefused errors on port 8000.
if [[ " ${RIVAULT_PROFILES} " == *" egress "* ]]; then
    _rivault_http_proxy="${RIVAULT_HTTP_PROXY:-http://egress-guard:8888}"
else
    _rivault_http_proxy="${RIVAULT_HTTP_PROXY:-}"   # empty → no proxy
fi
_rivault_https_proxy="${RIVAULT_HTTPS_PROXY:-${_rivault_http_proxy}}"

# Egress-guard audit log bind source must exist and be user-writable; the
# compose default /var/log/egress-guard is not creatable by rootless podman
# on compute nodes (statfs failure -> whole stack aborts). Per-job default,
# logged so support can find the audit trail for a given job. This must run
# in the SHELL (not the env heredoc) so the directory actually gets created.
EGRESS_AUDIT_LOG_PATH=${EGRESS_AUDIT_LOG_PATH:-/tmp/egress-audit-${SLURM_JOB_ID:-$uuid}}
export EGRESS_AUDIT_LOG_PATH
mkdir -p "${EGRESS_AUDIT_LOG_PATH}" || { echo "[rivault] FATAL: cannot create EGRESS_AUDIT_LOG_PATH='${EGRESS_AUDIT_LOG_PATH}'"; exit 1; }
echo "[rivault] egress audit log dir: ${EGRESS_AUDIT_LOG_PATH}"

# Vision publish port: the compose pins the static host-publish (default
# port value 3001) and bind failures surface only INSIDE the service start
# (Live class: 5 attempts died at bind on dgx-spark-1 — leftover rootlessport
# zombies from earlier attempts AND co-tenant stacks hold these ports).
# Probe up to 20 candidates here in the batch shell — never bind-fail
# silently. NOTE: this file is an UNQUOTED heredoc at the env render —
# backticks in comments execute as command substitution.
_bv_port="${BENTOML_VISION_DOCKER_PORT:-3001}"
_bv_base="${_bv_port}"
for _try in $(seq "${_bv_port}" $(( _bv_port + 20 ))); do
    if ! ss -tln 2>/dev/null | grep -qE ":${_try}\s"; then
        _bv_port="${_try}"
        break
    fi
done
if [[ "${_bv_port}" != "${_bv_base}" ]]; then
    echo "[rivault] vision publish port ${_bv_base} busy → ${_bv_port}"
fi
export BENTOML_VISION_DOCKER_PORT="${_bv_port}"

# LiteLLM image. Default: the floating main-stable tag every venue's GPU nodes
# already pull or stage. A venue that wants a fixed proxy pins it by digest in
# its site.yaml partition profile (litellm_image; bdrt pins the multi-arch
# index its nodes ran on 2026-10-22), which arrives here as LITELLM_IMAGE.
# Review F4 (2026-10-23): a digest default was verified only on bdrt, and a
# GPU node without that digest or registry access would not start LiteLLM.
# LITELLM_IMAGE (profile, roster or request) wins; LITELLM_DOCKER_TAG picks
# another tag of the default repository. Compose reads it from env.${uuid}.
if [[ -z "${LITELLM_IMAGE:-}" ]]; then
    LITELLM_IMAGE="ghcr.io/berriai/litellm-non_root:${LITELLM_DOCKER_TAG:-main-stable}"
fi
# MAX_REQUESTS_BEFORE_RESTART recycles a uvicorn worker after N requests. With
# one worker (NUM_WORKERS=1, the default) there is no supervisor to recycle it:
# the proxy itself exits ("Maximum request limit", exit 0) and nothing brings
# it back but the monitor (review F1, 2026-10-23). So the default is no limit
# for one worker and 10000 for several; an explicit value is kept.
if [[ -z "${LITELLM_MAX_REQUESTS_BEFORE_RESTART+set}" ]]; then
    if [[ "${LITELLM_CPU_LIMIT:-1}" =~ ^[0-9]+$ && "${LITELLM_CPU_LIMIT:-1}" -gt 1 ]]; then
        LITELLM_MAX_REQUESTS_BEFORE_RESTART=10000
    else
        LITELLM_MAX_REQUESTS_BEFORE_RESTART=""
    fi
fi

# TensorFold reads the batch-shell key while Compose reads env.${uuid}. Resolve
# and export it once here so both consumers use the same supplied/generated key.
VLLM_API_KEY="${VLLM_API_KEY:-$(openssl rand -hex 32)}"
export VLLM_API_KEY

# Owner-only from the start (2026-09-26): it carries the LiteLLM/vLLM keys, and
# the job dir sits on shared Lustre. Every reader is host-side (grep/sed,
# podman --env-file), so no container user needs to read it.
( umask 077 && : > "./env.${uuid}" )
cat <<EOF > "./env.${uuid}"
# ═══════════════════════════════════════════════════════════════════════════════
# Mini-RiVault environment file — generated per-job (UUID=${uuid})
# ═══════════════════════════════════════════════════════════════════════════════

# ─── 1. vLLM: LLM Model Identity & Paths ─────────────────────────────────────
# Which HuggingFace model ID to serve (used by vLLM --model flag)
VLLM_MODEL=${VLLM_MODEL:-Qwen/Qwen3-0.6B}
# Local HuggingFace hub cache directory (legacy layout fallback)
VLLM_PATH_TO_HUGGINGFACE=${VLLM_PATH_TO_HUGGINGFACE:-./models/vllm/huggingface}
# Resolved host path to the model weights directory
VLLM_HOST_MODEL_PATH=${_vllm_host_model_path}
# Mount target path inside the vLLM container
VLLM_CONTAINER_MODEL_PATH=${_vllm_container_model_path}
# Model reference passed to vLLM --model (container path or HF ID)
VLLM_MODEL_REF=${_vllm_model_ref}
# Name exposed via /v1/models endpoint (what clients see)
VLLM_SERVED_MODEL_NAME=${_vllm_served_model_name}
# Extra vLLM CLI arguments (e.g. " --tokenizer=/tokenizer" for GGUF). Emitted
# only when non-empty and appended to VLLM_MODEL_REF so no empty token is left
# in the podman-compose command string. Includes the merged roster
# VLLM_EXTRA_ARGS (see the merge block above) so multi-node podman-run
# containers — which read ONLY this file — receive the roster flags.
${_vllm_extra_args:+VLLM_EXTRA_ARGS=${_vllm_extra_args}}
# Structured speculative configuration is kept separate from VLLM_EXTRA_ARGS so
# JSON is passed to vLLM as one quoted argv value rather than shell-split words.
${VLLM_SPECULATIVE_CONFIG:+VLLM_SPECULATIVE_CONFIG=${VLLM_SPECULATIVE_CONFIG}}
# Host path bind-mounted as the tokenizer directory
VLLM_TOKENIZER_HOST_PATH=${_vllm_tokenizer_host_path:-/dev/null}
# Container path where the tokenizer directory is mounted
VLLM_TOKENIZER_CONTAINER_PATH=${_vllm_tokenizer_container_path:-/tokenizer}

# ─── 2. vLLM: Parallelism & Performance ──────────────────────────────────────
# Tensor parallelism degree (split layers across GPUs horizontally).
# Honor the standard VLLM_TENSOR_PARALLEL_SIZE name (set by rosters, site
# config, and the orchestrator) as a fallback — mirrors the Singularity defs
# (mini-rivault*.def) so a roster that pins VLLM_TENSOR_PARALLEL_SIZE=2 forms a
# cross-node TP group (TP=2/PP=1) instead of being mis-derived to across-node PP.
VLLM_TP=${VLLM_TP:-${VLLM_TENSOR_PARALLEL_SIZE:-1}}
# Pipeline parallelism degree (split layers across GPUs vertically; >1 for
# multi-node large-model inference via Slurm --nodes)
VLLM_PP=${VLLM_PP:-1}
# Number of Slurm nodes requested (>1 enables multi-node PP)
SLURM_NODES=${SLURM_NODES:-1}
# Distributed executor backend (set to 'ray' for multi-node PP)
VLLM_DISTRIBUTED_EXECUTOR_BACKEND=${VLLM_DISTRIBUTED_EXECUTOR_BACKEND:-}
# Ray cluster address (head_ip:port; set by multi-node bootstrap)
RAY_ADDRESS=${RAY_ADDRESS:-}
# Container image tag for the vLLM service
VLLM_DOCKER_TAG=${VLLM_DOCKER_TAG:-v0.20.0}
# Full vLLM image reference — computed here so the compose file
# does NOT need nested default substitution (podman-compose dotenv
# parser cannot handle ${X:-${Y:-z}}).  The image line in
# serve-model.yaml can then use the simple form:
#     image: ${VLLM_DOCKER_IMAGE:-docker.io/vllm/vllm-openai:v0.20.0}
# NOTE: ${VLLM_DOCKER_TAG} needs its own default HERE: this line is inside
# the env heredoc, where assignments are text only — the VLLM_DOCKER_TAG
# DEFAULT above is never applied to the shell value unless the tag was
# exported into the wrapper env (rosters/path exports). Without the inner
# default the ref renders with an EMPTY tag (image:...vllm-openai:... no
# tag) and podman-compose fails with "invalid reference format".
# (Do NOT put backquoted example text in this comment — this file is an
# UNQUOTED heredoc and backticks would be evaluated as command substitution
# on EVERY job run, spewing bogus errors from the .err log.)
VLLM_DOCKER_IMAGE=${VLLM_DOCKER_IMAGE:-docker.io/vllm/vllm-openai:${VLLM_DOCKER_TAG:-v0.20.0}}
# Fraction of GPU memory vLLM is allowed to use for KV-cache
VLLM_GPU_MEM_UTIL=${VLLM_GPU_MEM_UTIL:-0.95}
# Maximum context length (vLLM --max-model-len). Injected into the job env by
# the orchestrator (service.py sets it from request.max_model_len). MUST be
# written into this file so the multi-node podman-run container — which reads
# ONLY env.<uuid> and does NOT inherit the job shell env — serves at the
# requested context instead of silently defaulting to 4096. Without this line
# large-context clients (e.g. Copilot) overrun the 4096 window and the request
# fails upstream (nginx 500).
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-4096}
# Tool-call parsing strategy (hermes = Hermes-style function call format)
VLLM_TOOL_CALL_PARSER=${VLLM_TOOL_CALL_PARSER:-hermes}
# Reasoning parser for models that emit thinking/reasoning content
VLLM_REASONING_PARSER=${VLLM_REASONING_PARSER:-}
# Language-model-only mode for hybrid checkpoints whose recipe skips the
# vision tower (e.g. Qwen AgentWorld text lane on patched qwen3_5.py)
VLLM_LANGUAGE_MODEL_ONLY=${VLLM_LANGUAGE_MODEL_ONLY:-}
# Explicit KV cache size in bytes (skips vLLM free-memory probe)
VLLM_KV_CACHE_MEMORY_BYTES=${VLLM_KV_CACHE_MEMORY_BYTES:-}
# Decode batch size caps (throughput guardrails on memory-tight nodes)
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-}
VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS:-}
# Patch mounts for the single-node compose lane (absent = inert /dev/null stub)
${VLLM_PATCH_SRC_VOLS:+VLLM_PATCH_SRC_VOLS=${VLLM_PATCH_SRC_VOLS}}
${VLLM_PATCH_TGT_VOLS:+VLLM_PATCH_TGT_VOLS=${VLLM_PATCH_TGT_VOLS}}
# Trust remote code from the model repository
VLLM_TRUST_REMOTE_CODE=${VLLM_TRUST_REMOTE_CODE:-}
# Opt-in eager mode (empty = run WITH CUDA graphs, higher decode throughput).
# Consumed by the single-node compose command AND the multi-node head exec line.
# Models needing eager (DeepSeek-V4 NaN guard, GLM-5.2) set VLLM_ENFORCE_EAGER=1
# in their pool env_vars. Written here so the multi-node podman-run container —
# which does NOT inherit the job shell env — can see it.
VLLM_ENFORCE_EAGER=${VLLM_ENFORCE_EAGER:-}
# NCCL/RCCL shared-memory limits for multi-GPU collective comms
VLLM_NCCL_MEM_LIMIT=8G
VLLM_RCCL_MEM_LIMIT=8G
# LiteLLM worker processes (system tier with concurrent users: set 4-8;
# user/project tier single-user: keep at 1 for fast startup)
LITELLM_CPU_LIMIT=${LITELLM_CPU_LIMIT:-1}
# LiteLLM image reference (floating tag unless a profile pins it; see above)
LITELLM_IMAGE=${LITELLM_IMAGE}
# Requests before a LiteLLM worker restarts; empty = never (see above)
LITELLM_MAX_REQUESTS_BEFORE_RESTART=${LITELLM_MAX_REQUESTS_BEFORE_RESTART}

# ─── 3. Vision Models (BentoML service) ──────────────────────────────────────
# SAM3 (Segment Anything Model 2) — HuggingFace repo ID and local path
SAM3_MODEL=${SAM3_MODEL:-facebook/sam2-hiera-small}
VISION_MODEL_PATH=${VISION_MODEL_PATH:-./models/sam3}
SAM3_MODEL_PATH=${SAM3_MODEL_PATH:-./models/sam3}
# HMAE (Hierarchical Masked Autoencoder) — weights, config, checkpoint
HMAE_MODEL_PATH=${HMAE_MODEL_PATH:-./models/hmae}
HMAE_CONFIG_PATH=${HMAE_CONFIG_PATH:-./models/hmae/infer_hmae_vit_b.yaml}
HMAE_CHECKPOINT=${HMAE_CHECKPOINT:-./models/hmae/latest_checkpoint.pth}
# ADR-109 D-2: the sidecar's budget when co-served beside vLLM (empty = none)
MAX_VISION_MODELS=${MAX_VISION_MODELS:-3}
VISION_MAX_BATCH=${VISION_MAX_BATCH:-}
VISION_GPU_MEMORY_BUDGET_GIB=${VISION_GPU_MEMORY_BUDGET_GIB:-}
VISION_PYTORCH_CUDA_ALLOC_CONF=${VISION_PYTORCH_CUDA_ALLOC_CONF:-}

# ─── 4. Networking & Ports ────────────────────────────────────────────────────
# Published LiteLLM port on the host (clients connect here).
# R-1 (Phase 2k): prefer orchestrator-allocated LITELLM_PORT to avoid
# collision between concurrent jobs; fall back to random if unset.
NGINX_LITELLM_DOCKER_PORT=${NGINX_LITELLM_DOCKER_PORT}
# Published vision readiness port (the compose interpolation reads only
# this env file — ambient env never reaches it). Static host publish means
# at most ONE holder per node; recipes override this key when another stack
# already pins 3001 (live §6b-3: verdict attempts died at bind).
BENTOML_VISION_DOCKER_PORT=${BENTOML_VISION_DOCKER_PORT:-3001}
# First three octets of the private container subnet (genai-private-net)
PRIV_IP1TO3=${PRIV_IP1TO3:-192.168.4}
# DNS resolver for containers (podman uses host resolv.conf, not 127.0.0.11)
CONTAINER_RUNTIME_DNS=${CONTAINER_RUNTIME_DNS:-/etc/resolv.conf}
# S3/MinIO endpoint forwarded from login node via SSH tunnel
UMRS_S3_BUCKET_HOST=${UMRS_S3_BUCKET_HOST:-${SLURM_SUBMIT_HOST}}
UMRS_S3_BUCKET_PORT=${UMRS_S3_BUCKET_PORT:-9000}

# ─── 5. Authentication & Secrets ─────────────────────────────────────────────
# R-3 (Phase 2k): 256-bit entropy. LITELLM_SALT_KEY is per-job because
# LiteLLM Postgres is tmpfs-only; move to stable secret store if persisted.
LITELLM_SALT_KEY=${LITELLM_SALT_KEY:-$(openssl rand -hex 32)}
# LiteLLM proxy master key (Bearer token for /v1/* requests)
LITELLM_MASTER_KEY=${LITELLM_MASTER_KEY:-$(openssl rand -hex 32)}
# Internal vLLM API key (LiteLLM → vLLM backend auth)
VLLM_API_KEY=${VLLM_API_KEY:-$(openssl rand -hex 32)}
# MCP orchestrator API key (reserved for MCPO when re-enabled)
MCPO_API_KEY=${MCPO_API_KEY:-$(openssl rand -hex 32)}
# LiteLLM Postgres DSN — ll-postgres container provides the DB when
# the 'litellm-db' profile is active. Uses container hostname (ll-postgres)
# resolved via the genai-private-net overlay network.
LITELLM_POSTGRES_USER=${_litellm_postgres_user}
LITELLM_POSTGRES_PASSWORD=${_litellm_postgres_password}
LITELLM_POSTGRES_DB=${_litellm_postgres_db}
LITELLM_DATABASE_URL=${_litellm_database_url}
LITELLM_DISABLE_SCHEMA_UPDATE=${LITELLM_DISABLE_SCHEMA_UPDATE:-${_litellm_disable_schema_update_default}}
LITELLM_DB_SQL_MIGRATIONS=${_litellm_db_sql_migrations}

# ─── 6. EgressGuard & Proxy ──────────────────────────────────────────────────
# Proxy is set only when the 'egress' profile is active; empty otherwise.
# RIVAULT_* variants are canonical; HTTP_PROXY/http_proxy are conventional
# aliases consumed by curl, pip, etc. inside containers.
RIVAULT_HTTP_PROXY=${_rivault_http_proxy}
RIVAULT_HTTPS_PROXY=${_rivault_https_proxy}
RIVAULT_NO_PROXY=${RIVAULT_NO_PROXY:-localhost,127.0.0.1,::1,litellm,vllm,ll-postgres,coredns,nginx,egress-guard}
HTTP_PROXY=${HTTP_PROXY:-${_rivault_http_proxy}}
HTTPS_PROXY=${HTTPS_PROXY:-${_rivault_https_proxy}}
NO_PROXY=${NO_PROXY:-${RIVAULT_NO_PROXY:-localhost,127.0.0.1,::1,litellm,vllm,ll-postgres,coredns,nginx,egress-guard}}
http_proxy=${http_proxy:-${_rivault_http_proxy}}
https_proxy=${https_proxy:-${_rivault_https_proxy}}
no_proxy=${no_proxy:-${RIVAULT_NO_PROXY:-localhost,127.0.0.1,::1,litellm,vllm,ll-postgres,coredns,nginx,egress-guard}}
# Comma-separated domains allowed through egress-guard (empty = fully offline)
EGRESS_DOMAIN_ALLOWLIST=${EGRESS_DOMAIN_ALLOWLIST:-}
# In-stack egress-guard image + command (ADR-040, ADR-117 D10): site-declared
# (site.yaml network.egress_proxy_image / network.egress_proxy_command); core
# names neither. Empty = undeclared: the egress profile is refused below.
EGRESS_GUARD_IMAGE=${EGRESS_GUARD_IMAGE:-}
EGRESS_GUARD_COMMAND=${EGRESS_GUARD_COMMAND:-}
# Audit bind source for the egress-guard service (matches the shell-side
# default created before this heredoc; /var/log/egress-guard is not
# creatable by rootless podman on compute nodes).
EGRESS_AUDIT_LOG_PATH=${EGRESS_AUDIT_LOG_PATH:-/tmp/egress-audit-${SLURM_JOB_ID:-$uuid}}

# ─── 7. Multi-Tenancy & Instance Identity ────────────────────────────────────
# Deployment tier: system | project | user (controls isolation policy)
RIVAULT_TIER=${RIVAULT_TIER:-user}
# Unique instance ID for this mini-RiVault job
RIVAULT_INSTANCE_ID=${RIVAULT_INSTANCE_ID:-${uuid}}
# Owning project or user (for audit and resource scoping)
RIVAULT_OWNER_ID=${RIVAULT_OWNER_ID:-${PROJECT_ID:-unknown}}
# Active compose profiles for this mini-RiVault job
RIVAULT_PROFILES=${RIVAULT_PROFILES}
# Additional compose profiles to activate (space-separated)
RIVAULT_EXTRA_PROFILES=${RIVAULT_EXTRA_PROFILES:-}
# Private per-job container network (external). Written explicitly because
# podman-compose only expands ${RIVAULT_NETWORK_NAME} from THIS file — the
# shell-exported var never reaches the yaml substitution, so a missing line
# silently degrades the yaml's genai-private-net name to the literal default
# (which does not exist, by design per-job).
RIVAULT_NETWORK_NAME=${RIVAULT_NETWORK_NAME}

# ─── 8. Container Runtime ────────────────────────────────────────────────────
# Placeholder replaced by sed after network creation (actual subnet octet)
UUID=00000000-0000-0000-0000-000000000000
# User namespace mode for rootless podman (map container root to host user)
RIVAULT_USERNS_MODE=${RIVAULT_USERNS_MODE:-keep-id:uid=0,gid=0}

# ─── 9. User-Mounted Resources (MCP / RAG / Project Data) ────────────────────
# Host path to user-provided MCP server code (bind-mounted read-only)
MCP_SERVERS_PATH=${MCP_SERVERS_PATH:-/tmp/mcp-servers}
# Custom MCP runner image + command (ADR-117 D10): site-declared (site.yaml
# runtime.mcp_custom_image / runtime.mcp_custom_command); empty = undeclared,
# the custom-mcp profile is refused below.
MCP_CUSTOM_IMAGE=${MCP_CUSTOM_IMAGE:-}
MCP_CUSTOM_COMMAND=${MCP_CUSTOM_COMMAND:-}
# Host path to project datasets (bind-mounted read-only)
PROJECT_DATA_PATH=${PROJECT_DATA_PATH:-/tmp/project-data}
# Host path to pre-built RAG index (bind-mounted read-only)
RAG_INDEX_PATH=${RAG_INDEX_PATH:-/tmp/rag-index}
EOF

GPUoverride=()
_GPU_OVERRIDE_FILE=""
if [[ -n "${RIVAULT_GPU_OVERRIDE_FILE:-}" && -f "${RIVAULT_GPU_OVERRIDE_FILE}" ]]; then
    _GPU_OVERRIDE_FILE="${RIVAULT_GPU_OVERRIDE_FILE}"
    # Outer wrapper already validated GPU presence and generated the override;
    # trust it directly — nvidia-smi may be invisible inside the cgroup/userns
    # that the wrapper sets up.
    GPUoverride+=("--file" "${_GPU_OVERRIDE_FILE}")
    echo "[rivault] GPU override provided by wrapper: ${_GPU_OVERRIDE_FILE}"
elif rivault_write_gpu_override "${TMPDIR:-/tmp}/umrs-x_nvidia-override-${SLURM_JOB_ID:-$$}.yaml"; then
    # ADR-045 D4: generated from this host's /dev/nvidia* nodes and driver
    # libraries (any architecture, any GPU count); cleanup removes it again.
    _GPU_OVERRIDE_FILE="${TMPDIR:-/tmp}/umrs-x_nvidia-override-${SLURM_JOB_ID:-$$}.yaml"
    export RIVAULT_GPU_OVERRIDE_FILE="${_GPU_OVERRIDE_FILE}"
    export RIVAULT_GPU_OVERRIDE_GENERATED=1
    GPUoverride+=("--file" "${_GPU_OVERRIDE_FILE}")
    echo "[rivault] NVIDIA GPU detected via /dev/nvidia*; override generated: ${_GPU_OVERRIDE_FILE}"
elif /bin/nvidia-smi --list-gpus 2>/dev/null | /bin/grep -qi '^GPU 0:' ; then
    GPUoverride+=("--file" "./x_nvidia-override.yaml")
    echo "[rivault] NVIDIA GPU detected via nvidia-smi"
elif /bin/rocm-smi -i 2>/dev/null | /bin/grep -qi '^GPU\[0\]' ; then
    GPUoverride+=("--file" "./x_rocm-override.yaml")
    echo "[rivault] ROCm GPU detected via rocm-smi"
fi

# LiteLLM's DATABASE_URL comes from an override file, and only when a URL is
# set. An EMPTY DATABASE_URL makes the LiteLLM proxy exit at start
# ("unsupported scheme '<missing scheme>'"), leaving nginx answering 502 while
# vLLM serves (bdrt jobs 8218/8219, 2026-10-21). Without one it runs on the
# static config (litellm_fs/config.yaml: store_model_in_db False).
DbOverride=()
if [[ -n "${_litellm_database_url}" ]]; then
    DbOverride+=("--file" "./litellm-db-override.yaml")
fi

# Ensure podman-compose that can PARSE --profile (needed below).
#
# Capability-first gate, not a version gate: the dgx-spark distro shim prints
# the embedded podman version (4.9.3) as its own, yet its CLI is a 1.0.x shim
# that cannot parse --profile at runtime ("invalid choice 'harness'") — a
# pure version read silently false-passes there (live 2026-09-09 bdrt §6b-3).
# Fix: try the actual help output; on failure install a vendored
# podman-compose >= 1.2 into $HOME/venvs/pc-all (durable across jobs — the
# PATH prefix at the top of this script already prefers it).
_pc_ok=false
if command -v podman-compose >/dev/null 2>&1; then
    # `--profile` is a GLOBAL flag since podman-compose rewritten to 1.6
    # (top-level parser); test the root help, never the `up` subcommand's
    # — v1.6.0's `up --help` lists no profile entry even when the flag
    # works (rccs m0 disco probe 2026-09-17; the shim-test used to drive
    # everyone into the vendored-install loop for nothing).
    if podman-compose -h 2>/dev/null | grep -q -- '--profile'; then
        _pc_ok=true
    else
        echo "[rivault] podman-compose present but cannot parse --profile (shim?)"
    fi
fi
if ! $_pc_ok; then
    _pc_all_venv="$HOME/venvs/pc-all"
    echo "[rivault] Installing vendored podman-compose >= 1.2 into ${_pc_all_venv} ..."
    if [ -x "${_pc_all_venv}/bin/pip" ] && [ -x "${_pc_all_venv}/bin/podman-compose" ]; then
        export PATH="${_pc_all_venv}/bin:$PATH"
    else
        { python3 -m venv --system-site-packages "${_pc_all_venv}" && \
          "${_pc_all_venv}/bin/pip" install --quiet 'podman-compose>=1.2' && \
          export PATH="${_pc_all_venv}/bin:$PATH"; } 2>/dev/null || \
        pip3 install --quiet 'podman-compose>=1.2.0' 2>/dev/null || \
        pip3 install --user --quiet 'podman-compose>=1.2.0' 2>/dev/null || \
        { python3 -m venv --system-site-packages /tmp/pc-venv && /tmp/pc-venv/bin/pip install --quiet 'podman-compose>=1.2.0' && export PATH="/tmp/pc-venv/bin:$PATH"; }
    fi
    # Re-check capability, never trust exit codes alone (shim survives PATH).
    if command -v podman-compose >/dev/null 2>&1 && podman-compose -h 2>/dev/null | grep -q -- '--profile'; then
        _pc_ok=true
        echo "[rivault] podman-compose ok: $(command -v podman-compose)"
    fi
fi
if ! $_pc_ok; then
    echo "[rivault] FATAL: no --profile-capable podman-compose on PATH; abort before any state is mutated" >&2
    exit 1
fi

# fix some cgroup/podman stuff on some nodes — full systemd bootstrap
# from upstream reference. Needed on nodes where user session is not pre-started.
loginctl enable-linger $(whoami) 2>/dev/null || true
if [[ -n "${XDG_RUNTIME_DIR:-}" ]]; then
    mkdir -p "$XDG_RUNTIME_DIR"
    chmod 700 "$XDG_RUNTIME_DIR"
fi
# Only attempt systemd user session bootstrap when BOTH systemctl and systemd
# binaries exist. On ai-l40s / x86_64 nodes systemctl is present but systemd
# is not, causing "systemd: command not found" and leaving the podman socket
# non-existent. Setting DOCKER_HOST to a missing socket then causes
# podman-compose to fail with "External network does not exists".
if command -v systemctl >/dev/null 2>&1 && command -v systemd >/dev/null 2>&1; then
    systemd --user &
    # R-FastStart: 2 s is enough for the user session socket to appear;
    # the original 5 s was overly conservative.
    sleep 2
    systemctl --user daemon-reload 2>/dev/null || true
    systemctl --user enable --now podman.socket 2>/dev/null || true
    # Only export DOCKER_HOST when the socket was actually created
    _podman_sock="unix:///run/user/$(id -u)/podman/podman.sock"
    if [[ -S "/run/user/$(id -u)/podman/podman.sock" ]]; then
        export DOCKER_HOST="${_podman_sock}"
    fi
fi

echo "[rivault] Launch context:"
echo "[rivault]   site config: ${UMRS_SITE_CONFIG:-<none>}"
echo "[rivault]   profiles: ${RIVAULT_PROFILES:-harness vllm}"
echo "[rivault]   script dir: ${SCRIPT_DIR}"
echo "[rivault]   compose files: ./serve-model.yaml ; ./userdata-access.yaml"
echo "[rivault]   litellm port: ${NGINX_LITELLM_DOCKER_PORT:-auto}"
echo "[rivault]   litellm key: $(mask_secret_state "${LITELLM_MASTER_KEY:-}")"
echo "[rivault]   hf cache: ${VLLM_PATH_TO_HUGGINGFACE:-./models/vllm/huggingface}"
echo "[rivault]   sam3 path: ${SAM3_MODEL_PATH:-./models/sam3}"
echo "[rivault]   hmae path: ${HMAE_MODEL_PATH:-./models/hmae}"
echo "[rivault]   gpu override: ${_GPU_OVERRIDE_FILE:-embedded default}"

# ─── Recover corrupt rootless podman state ──────────────────────────────────
# When a prior Slurm job ends, its $XDG_RUNTIME_DIR is cleaned by Slurm but
# podman's GraphRoot in /var/tmp keeps stale pause-process references, causing
# "invalid internal status, try resetting the pause process" errors.
# Fix: stop stale systemd scopes, delete libpod state DB (not the overlays —
# those have UID-mapped files that rm can't remove), then migrate.
#
# RIVAULT_WRAPPER_CLEANUP=1 skips this block (an operator-run outer cleanup);
# the deploy shims no longer set it — recovery is this wrapper's job (ADR-045).
# NOTE (2026-08-12): `podman info` alone is NOT a reliable corruption probe —
# nodes return ok for info while filtered-list / create paths still die with
# "invalid internal status... pause process". Probe the exact compose-prone
# list call instead; treat its failure as corruption requiring repair.
if [[ "${RIVAULT_WRAPPER_CLEANUP:-0}" != "1" ]] && \
   { ! podman info >/dev/null 2>&1 || \
     ! podman ps --filter "label=io.podman.compose.project=rivault-probe" --format json >/dev/null 2>&1; }; then
    echo "[rivault] WARN: podman state corrupt — recovering..."
    _graph_parent="/var/tmp/podman_$(whoami)"
    # 1. Stop stale systemd scopes left by prior Slurm jobs
    for _scope in $(systemctl --user list-units --type=scope --no-legend 2>/dev/null \
                    | grep podman | awk '{print $1}'); do
        systemctl --user stop "$_scope" 2>/dev/null || true
    done
    # 2. Kill stale container runtime processes
    for _proc in conmon crun catatonit; do
        pids=$(pgrep -u "$(whoami)" -x "$_proc" 2>/dev/null || true)
        [ -n "$pids" ] && kill -9 $pids 2>/dev/null || true
    done
    # 3. Delete libpod state DB and container metadata (NOT overlays — they
    #    have UID-mapped files owned by sub-UIDs that plain rm can't remove)
    rm -rf "${_graph_parent}/storage/libpod" 2>/dev/null || true
    rm -rf "${_graph_parent}/storage/overlay-containers" 2>/dev/null || true
    rm -rf "${_graph_parent}/storage/networks" 2>/dev/null || true
    rm -rf "${_graph_parent}/storage/volumes" 2>/dev/null || true
    rm -f  "${_graph_parent}/storage/db.sql" 2>/dev/null || true
    rm -f  "${_graph_parent}/storage/defaultNetworkBackend" 2>/dev/null || true
    rm -f "/run/user/$(id -u)/systemd/transient/podman-pause-"*.scope 2>/dev/null || true
    systemctl --user daemon-reload 2>/dev/null || true
    # 3b. Clear /tmp/run-user-* runtime state (podman uses this on some nodes
    #     for container network and IPAM state outside XDG_RUNTIME_DIR)
    rm -rf "/tmp/run-user-$(id -u)/containers" 2>/dev/null || true
    rm -rf "/tmp/run-user-$(id -u)/libpod/tmp" 2>/dev/null || true
    # 4. Migrate to rebuild internal state
    podman system migrate 2>/dev/null || true
    sleep 1
    # Gate on the probe compose actually uses (filter+json); `podman info` can
    # report ok while later list/create paths still race the paused graph
    # (job 270430: recovered then 'invalid reference format').
    if podman info >/dev/null 2>&1 && \
       podman ps --filter "label=io.podman.compose.project=rivault-probe" --format json >/dev/null 2>&1; then
        echo "[rivault] Podman state recovered."
    else
        echo "[rivault] ERROR: podman recovery incomplete — trying full reset..."
        podman system reset --force 2>/dev/null || true
        sleep 2
        if ! podman info >/dev/null 2>&1 || \
           ! podman ps --filter "label=io.podman.compose.project=rivault-probe" --format json >/dev/null 2>&1; then
            echo "[rivault] FATAL: podman is unusable after full reset. Cannot proceed."
            exit 1
        fi
        echo "[rivault] Podman state recovered after full reset."
    fi
fi

# start
# Tear down any leftovers from previous jobs: remove all containers that are
# still connected to genai-private-net (handles unnamed/bracketed-name podman
# quirks), then remove the network itself so IPAM starts from a clean slate.
podman ps -qa --filter "network=${RIVAULT_NETWORK_NAME}" --format '{{.ID}}' 2>/dev/null | \
	xargs -r podman rm -f 2>/dev/null || true
podman ps -qa --filter "label=com.docker.compose.project=${RIVAULT_COMPOSE_PROJECT}" --format '{{.ID}}' 2>/dev/null | \
    xargs -r podman rm -f 2>/dev/null || true
podman ps -qa --filter "label=com.docker.compose.project=${RIVAULT_EXIT_PROJECT}" --format '{{.ID}}' 2>/dev/null | \
    xargs -r podman rm -f 2>/dev/null || true
podman network rm -f "${RIVAULT_NETWORK_NAME}" 2>/dev/null || true

# Verify the network is actually gone (belt-and-suspenders)
# When containers from a prior Slurm job are orphaned (crun state files gone
# after $XDG_RUNTIME_DIR cleanup), podman can't stop them normally.
# Fix: cleanup --rm clears metadata; pkill conmon kills any survivors.
if podman network exists "${RIVAULT_NETWORK_NAME}" 2>/dev/null; then
    echo "[rivault] WARN: ${RIVAULT_NETWORK_NAME} still exists; cleaning orphaned containers..."
	pkill -9 conmon 2>/dev/null || true
	sleep 1
	podman container cleanup --rm --all 2>/dev/null || true
	podman rm -af 2>/dev/null || true
    podman network rm -f "${RIVAULT_NETWORK_NAME}" 2>/dev/null || true
    if podman network exists "${RIVAULT_NETWORK_NAME}" 2>/dev/null; then
        echo "[rivault] ERROR: cannot remove ${RIVAULT_NETWORK_NAME}"; exit 1
	fi
fi

# ADR-045 D2: reap the private networks of jobs that no longer exist (their
# leftover containers go with them), then allocate this job's /24 from the
# site pool — PRIV_SUBNET_POOL (site.yaml network.private_subnet_pool, default
# 172.16.0.0/16), walked from a job-id-derived offset so concurrent jobs that
# share a network config view do not collide. An operator-pinned PRIV_IP1TO3 is
# tried first; podman's own allocator is the last resort. Every attempt's error
# is printed on failure (the old loop discarded them and printed one line).
# NOTE: do NOT use --internal here; rootful podman's conmon port-forwarder
# cannot relay data across an internal bridge (TCP connects but hangs).
# The published port (NGINX_LITELLM_DOCKER_PORT) must be reachable from the
# host so the SSH tunnel from the control-plane container can reach it.
rivault_net_gc "genai-private-net-" "${RIVAULT_NETWORK_NAME}"
if ! rivault_net_create "${RIVAULT_NETWORK_NAME}" "${PRIV_SUBNET_POOL:-172.16.0.0/16}" \
        "${SLURM_JOB_ID:-$uuid}" "${PRIV_IP1TO3:-}" "${PRIV_SUBNET_ATTEMPTS:-16}"; then
    echo "[rivault] ERROR: failed to create ${RIVAULT_NETWORK_NAME} (attempts and diagnostics above)"
    exit 1
fi
IP1TO3="${RIVAULT_NET_IP1TO3}"

# Verify network is visible to podman (catches netavark storage issues)
if ! podman network exists "${RIVAULT_NETWORK_NAME}" 2>/dev/null; then
	echo "[rivault] WARN: network exists check failed after create; running system migrate..."
	podman system migrate 2>/dev/null || true
    if ! podman network exists "${RIVAULT_NETWORK_NAME}" 2>/dev/null; then
        echo "[rivault] ERROR: ${RIVAULT_NETWORK_NAME} not visible after migrate"
		rivault_net_diagnostics
		exit 1
	fi
fi

# ─── SSH tunnel: forward the S3 API from login node to compute node ──────────
# The BentoML container reaches S3 via <UMRS_S3_TUNNEL_ALIAS>:19000
# (-> host-gateway:19000; the alias defaults to minio-host, ADR-055 naming
# follow-up). Bind to 0.0.0.0 so containers (via host-gateway) can reach it,
# and use port 19000 (BENTOML_S3_HOST_PORT; BENTOML_MINIO_HOST_PORT is the
# pre-ADR-055 name) as the local port.
UMRS_S3_TUNNEL_PORT=${UMRS_S3_TUNNEL_PORT:-9000}
UMRS_S3_TUNNEL_HOST=${UMRS_S3_TUNNEL_HOST:-${SLURM_SUBMIT_HOST:-localhost}}
_S3_LOCAL_PORT="${BENTOML_S3_HOST_PORT:-${BENTOML_MINIO_HOST_PORT:-19000}}"
_ssh_tunnel_pids=()

start_managed_ssh_tunnel() {
    local bind_spec="$1"
    local remote_host="$2"
    local ssh_pid

    ssh -nNT -L "$bind_spec" "$remote_host" \
        -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes \
        </dev/null >/dev/null 2>&1 &
    ssh_pid=$!

    sleep 1
    if kill -0 "$ssh_pid" 2>/dev/null; then
        _ssh_tunnel_pids+=("$ssh_pid")
        return 0
    fi

    wait "$ssh_pid"
    return $?
}

cleanup_ssh_tunnels() {
    local ssh_pid

    if [[ ${#_ssh_tunnel_pids[@]} -eq 0 ]]; then
        return 0
    fi

    for ssh_pid in "${_ssh_tunnel_pids[@]}"; do
        kill "$ssh_pid" 2>/dev/null || true
    done
    sleep 1
    for ssh_pid in "${_ssh_tunnel_pids[@]}"; do
        if kill -0 "$ssh_pid" 2>/dev/null; then
            kill -9 "$ssh_pid" 2>/dev/null || true
        fi
    done
    for ssh_pid in "${_ssh_tunnel_pids[@]}"; do
        wait "$ssh_pid" 2>/dev/null || true
    done
    _ssh_tunnel_pids=()
}

echo "[rivault] Setting up SSH tunnels for S3 access..."
# Tunnel 1: 0.0.0.0:19000 → login:9000 (for containers via host-gateway)
start_managed_ssh_tunnel "0.0.0.0:${_S3_LOCAL_PORT}:127.0.0.1:${UMRS_S3_TUNNEL_PORT}" "${UMRS_S3_TUNNEL_HOST}" \
    && echo "[rivault] SSH tunnel: 0.0.0.0:${_S3_LOCAL_PORT} → ${UMRS_S3_TUNNEL_HOST}:${UMRS_S3_TUNNEL_PORT} (for containers)" \
    || echo "[rivault] WARNING: SSH tunnel (container) to ${UMRS_S3_TUNNEL_HOST}:${UMRS_S3_TUNNEL_PORT} failed"
# Tunnel 2: localhost:9000 → login:9000 (for host-level presigned URL access)
start_managed_ssh_tunnel "127.0.0.1:${UMRS_S3_TUNNEL_PORT}:127.0.0.1:${UMRS_S3_TUNNEL_PORT}" "${UMRS_S3_TUNNEL_HOST}" \
    && echo "[rivault] SSH tunnel: localhost:${UMRS_S3_TUNNEL_PORT} → ${UMRS_S3_TUNNEL_HOST}:${UMRS_S3_TUNNEL_PORT} (for host)" \
    || echo "[rivault] WARNING: SSH tunnel (host) already bound or failed (OK if port ${UMRS_S3_TUNNEL_PORT} == ${_S3_LOCAL_PORT})"

# ─── Verify SSH tunnel liveness ─────────────────────────────────────────────
# Wait briefly then probe the forwarded port to catch silent tunnel failures
# early rather than discovering them on the first inference request.
# R-FastStart: 2 probes × 1 s instead of 3 × 2 s — saves up to 4 s while still
# providing a meaningful liveness signal before the stack launches.
_tunnel_ok=0
for _attempt in 1 2; do
    sleep 1
    if bash -c "echo > /dev/tcp/127.0.0.1/${_S3_LOCAL_PORT}" 2>/dev/null; then
        _tunnel_ok=1
        break
    fi
    echo "[rivault] SSH tunnel probe attempt ${_attempt}/2 failed, retrying..."
done
if [ "$_tunnel_ok" -eq 1 ]; then
    echo "[rivault] SSH tunnel verified: port ${_S3_LOCAL_PORT} is reachable"
else
    echo "[rivault] WARNING: SSH tunnel port ${_S3_LOCAL_PORT} not reachable after 3 probes."
    echo "[rivault]          S3/MinIO access may fail. Check tunnel host and login node."
fi

# SELinux context for bind-mounted dirs (safe no-op when SELinux is disabled)
for _sel_path in \
    "./nginx_fs/umrs.conf" \
    "./litellm_fs/config.yaml" \
    "./nginx_fs/out-conf.d/" \
    "./coredns_fs/" \
    "./bento/"; do
    [[ -e "$_sel_path" ]] && chcon -Rt svirt_sandbox_file_t "$_sel_path" 2>/dev/null || true
done

sed -i  -e "s@^\(PRIV_IP1TO3=\).*@\1${IP1TO3}@g" \
	-e "s@^\(UUID=\).*@\1${uuid}@g" \
	"./env.${uuid}" \
	|| { echo "[rivault] FATAL: failed to rewrite PRIV_IP1TO3/UUID in env.${uuid}"; exit 1; }

# R-4 (Phase 2k): every placeholder substitution below is REQUIRED for the
# downstream container to start. A silent grep miss (e.g. an env line missing
# a value) historically surfaces only when vLLM/LiteLLM fail to parse their
# config 2 minutes later. Validate substitution outputs before committing.
_substitute_required() {
    local label="$1" out="$2" placeholder="$3"
    if [[ ! -s "$out" ]]; then
        echo "[rivault] FATAL: ${label} substitution produced empty file (${out})"
        exit 1
    fi
    if grep -q "${placeholder}" "$out" 2>/dev/null; then
        echo "[rivault] FATAL: ${label} still contains unresolved placeholder '${placeholder}'"
        exit 1
    fi
}

if ! sed -e "s@UMRS_S3_BUCKET_PORT@$(/bin/grep '^UMRS_S3_BUCKET_PORT=' "./env.${uuid}" | awk -F'[=#\t ]+' '{print $2}')@g" \
    -e "s@UMRS_S3_BUCKET_HOST@$(/bin/grep '^UMRS_S3_BUCKET_HOST=' "./env.${uuid}" | awk -F'[=#\t ]+' '{print $2}')@g" \
	"./nginx_fs/out-nginx.conf" > "./nginx_fs/out-nginx.conf.${uuid}"; then
	echo "[rivault] FATAL: nginx out-nginx.conf substitution failed"; exit 1
fi
_substitute_required "out-nginx.conf" "./nginx_fs/out-nginx.conf.${uuid}" "UMRS_S3_BUCKET_PORT"
_substitute_required "out-nginx.conf" "./nginx_fs/out-nginx.conf.${uuid}" "UMRS_S3_BUCKET_HOST"

if ! sed -e "s@UMRS_S3_BUCKET_HOST@$(/bin/grep '^UMRS_S3_BUCKET_HOST=' "./env.${uuid}" | awk -F'[=#\t ]+' '{print $2}')@g" \
	-e "s@CONTAINER_RUNTIME_DNS@$(/bin/grep '^CONTAINER_RUNTIME_DNS=' "./env.${uuid}" | awk -F'[=#\t ]+' '{print $2}')@g" \
	"./coredns_fs/coredns.conf" > "./coredns_fs/coredns.conf.${uuid}"; then
	echo "[rivault] FATAL: coredns substitution failed"; exit 1
fi
_substitute_required "coredns.conf" "./coredns_fs/coredns.conf.${uuid}" "UMRS_S3_BUCKET_HOST"

# The LiteLLM provider prefix of the model. UMRS sends hosted_vllm for a
# reranker: LiteLLM has no rerank route for the openai provider (D-67).
# Owner: the service-model tier. End date 2027-06-30: by then all
# models use hosted_vllm or the provider is a field of the model's recipe.
_litellm_provider="${RIVAULT_LITELLM_PROVIDER:-openai}"
case "$_litellm_provider" in
    openai|hosted_vllm) ;;
    *) echo "[rivault] FATAL: RIVAULT_LITELLM_PROVIDER must be openai or hosted_vllm"; exit 1 ;;
esac
if ! sed -e "s@model: openai/@model: ${_litellm_provider}/@" \
	-e "s@VLLM_SERVED_MODEL_NAME_PLACEHOLDER@$(/bin/grep '^VLLM_SERVED_MODEL_NAME=' "./env.${uuid}" | awk -F'=' '{print $2}')@g" \
	-e "s@VLLM_MODEL_PLACEHOLDER@$(/bin/grep '^VLLM_MODEL=' "./env.${uuid}" | awk -F'=' '{print $2}')@g" \
	"./litellm_fs/config.yaml" > "./litellm_fs/config.yaml.${uuid}"; then
	echo "[rivault] FATAL: litellm config substitution failed"; exit 1
fi
_substitute_required "litellm/config.yaml" "./litellm_fs/config.yaml.${uuid}" "VLLM_SERVED_MODEL_NAME_PLACEHOLDER"
_substitute_required "litellm/config.yaml" "./litellm_fs/config.yaml.${uuid}" "VLLM_MODEL_PLACEHOLDER"

# Profiles to activate were resolved before env.${uuid} generation so profile
# dependent values stay consistent with the compose stack.
_profile_flags=""
for _p in $RIVAULT_PROFILES; do
	_profile_flags="${_profile_flags} --profile ${_p}"
done

# BEGIN serving-image refusals (ADR-040 D4, ADR-117 D10)
# ADR-040 D4: the egress profile must never start without a present proxy
# image. Refuse the launch here with a named error instead of bringing up a
# stack whose proxy service is silently absent.
# ADR-117 D10: the image and its command are site-declared; core has no
# default, so an undeclared one refuses by name.
# ADR-045 D3: present on the node -> archive on the shared filesystem
# (RIVAULT_IMAGE_ARCHIVE_DIR = site.yaml runtime.image_archive_dir, produced by
# deploy/<cluster>/stage_images.sh) -> registry pull -> refuse.
if [[ " ${RIVAULT_PROFILES} " == *" egress "* ]]; then
    if [[ -z "${EGRESS_GUARD_IMAGE:-}" || -z "${EGRESS_GUARD_COMMAND:-}" ]]; then
        echo "[rivault] FATAL: egress profile requested but this site declares no egress-guard image or command (site.yaml network.egress_proxy_image + network.egress_proxy_command / EGRESS_GUARD_IMAGE + EGRESS_GUARD_COMMAND; ADR-040 D4, ADR-117 D10); refusing to launch."
        exit 1
    fi
    _egress_guard_image="${EGRESS_GUARD_IMAGE}"
    if command -v podman >/dev/null 2>&1 && \
       ! rivault_ensure_image "${_egress_guard_image}" "${RIVAULT_IMAGE_ARCHIVE_DIR:-}" "${EGRESS_GUARD_IMAGE_ARCHIVE:-}"; then
        echo "[rivault] FATAL: egress profile requested but egress-guard image '${_egress_guard_image}' is not present on this node and cannot be pulled (ADR-040 D4); refusing to launch. Stage it with deploy/<cluster>/stage_images.sh (ADR-045 D3)."
        exit 1
    fi
fi
if [[ " ${RIVAULT_PROFILES} " == *" custom-mcp "* ]] && \
   [[ -z "${MCP_CUSTOM_IMAGE:-}" || -z "${MCP_CUSTOM_COMMAND:-}" ]]; then
    echo "[rivault] FATAL: custom-mcp profile requested but this site declares no custom MCP runner image or command (site.yaml runtime.mcp_custom_image + runtime.mcp_custom_command / MCP_CUSTOM_IMAGE + MCP_CUSTOM_COMMAND; ADR-117 D10); refusing to launch."
    exit 1
fi
# END serving-image refusals

# ADR-045 D3: the vision sidecar image travels the same way. Its archive keeps
# the convention the legacy deploy shim established (VISION_TARBALL base path
# + -<arch>.tar); when neither node store nor archive has it, build once here
# and save it back for the other nodes of this architecture.
if [[ " ${RIVAULT_PROFILES} " == *" vision-bentoml "* ]]; then
    _vision_image="${BENTOML_VISION_IMAGE:-umrs-vision:latest}"
    _vision_archive=""
    if [[ -n "${VISION_TARBALL:-}" ]]; then
        _vision_archive="${VISION_TARBALL%.tar}-$(rivault_arch_suffix).tar"
    fi
    if ! rivault_ensure_image "${_vision_image}" "${RIVAULT_IMAGE_ARCHIVE_DIR:-}" "${_vision_archive}"; then
        _vision_repo="${UMRS_REPO:-${REPO_ROOT}}"
        echo "[rivault] Building vision image ${_vision_image} on this node (first use on this venue; several minutes)..."
        if podman build -t "${_vision_image}" -f "${_vision_repo}/src/umrs/vision_service/Dockerfile" "${_vision_repo}"; then
            if [[ -n "${_vision_archive}" ]]; then
                mkdir -p "$(dirname "${_vision_archive}")"
                podman save "${_vision_image}" -o "${_vision_archive}.tmp" && mv "${_vision_archive}.tmp" "${_vision_archive}" \
                    && echo "[rivault] Vision image saved to ${_vision_archive}"
            fi
        else
            echo "[rivault] FATAL: vision image ${_vision_image} unavailable and the build failed"
            exit 1
        fi
    fi
fi

_cleanup_started=0
RIVAULT_CONTROL_DIR="${RIVAULT_CONTROL_DIR:-}"
RIVAULT_STOP_REQUEST_FILE=""
RAY_HEAD_PID=""
NATIVE_LLM_PID=""
WORKER_PIDS=()
if [[ -n "${RIVAULT_CONTROL_DIR}" && -n "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p "${RIVAULT_CONTROL_DIR}" 2>/dev/null || true
    RIVAULT_STOP_REQUEST_FILE="${RIVAULT_CONTROL_DIR%/}/stop-${SLURM_JOB_ID}.request"
fi

# ─── Ray post-mortem artifact preservation ───────────────────────────────────
# Multi-node Ray failures (GCS crash, raylet SIGSEGV, worker registration
# timeout) leave their ONLY evidence in the container's stdout and in
# /tmp/ray/session_*/logs (gcs_server.{out,err}, raylet.{out,err},
# dashboard.log, monitor.log, runtime_env*.log). The cleanup below removes
# those containers, so without archiving first every failure is undebuggable.
# This grabs the full Ray session tree + container logs from the head and every
# worker into JOB_INFO_DIR (next to slurm-<jobid>.out on shared storage) BEFORE
# teardown. Called only on genuine failures (see cleanup_stack), never on a
# clean exit or an operator-initiated stop.
_archive_ray_sessions() {
    [[ "${_MULTI_NODE:-0}" -eq 1 ]] || return 0
    local dest="${JOB_INFO_DIR:-${HOME}/.rivault/ray-sessions}"
    local jid="${SLURM_JOB_ID:-$$}"
    mkdir -p "${dest}" 2>/dev/null || return 0
    echo "[rivault] Preserving Ray post-mortem artifacts under ${dest} ..."

    # Head node: co-located Ray head + vLLM driver container. `podman cp` and
    # `podman logs` both work on a stopped-but-not-yet-removed container. All
    # commands are wrapped in `timeout` so a wedged node can never hang teardown.
    if podman container exists rivault-vllm-mn 2>/dev/null; then
        timeout 60 podman logs rivault-vllm-mn > "${dest%/}/ray-head-${jid}.log" 2>&1 || true
        local head_tar="${dest%/}/ray-head-session-${jid}.tar.gz"
        timeout 120 podman cp rivault-vllm-mn:/tmp/ray - 2>/dev/null | gzip > "${head_tar}" 2>/dev/null || true
        if tar tzf "${head_tar}" 2>/dev/null | grep -q .; then
            echo "[rivault]   head:   ${head_tar}"
        else
            rm -f "${head_tar}" 2>/dev/null || true
        fi
    fi

    # Worker nodes: one Ray worker container per remaining node, reached via srun.
    local i wnode wlog wtar
    for ((i=1; i<${#RAY_NODES[@]}; i++)); do
        wnode="${RAY_NODES[$i]}"
        wlog="${dest%/}/ray-worker-${wnode}-${jid}.log"
        timeout 90 srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap sh -c \
            'podman container exists rivault-ray-worker && podman logs rivault-ray-worker 2>&1' \
            > "${wlog}" 2>/dev/null || true
        [[ -s "${wlog}" ]] || rm -f "${wlog}" 2>/dev/null || true
        wtar="${dest%/}/ray-worker-${wnode}-session-${jid}.tar.gz"
        timeout 150 srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap sh -c \
            'podman container exists rivault-ray-worker && podman cp rivault-ray-worker:/tmp/ray - 2>/dev/null' \
            2>/dev/null | gzip > "${wtar}" 2>/dev/null || true
        if tar tzf "${wtar}" 2>/dev/null | grep -q .; then
            echo "[rivault]   worker ${wnode}: ${wtar}"
        else
            rm -f "${wtar}" 2>/dev/null || true
        fi
    done
    return 0
}

cleanup_stack() {
    local reason="${1:-exit}"
    local rc="${2:-0}"

    if [[ "${_cleanup_started}" -ne 0 ]]; then
        return
    fi
    _cleanup_started=1
    trap - EXIT TERM INT

    echo "[rivault] Cleaning up stack (${reason})..."
    # Preserve Ray post-mortem artifacts on genuine failures BEFORE tearing the
    # containers down. Skip on a clean exit (0) or operator-initiated stop
    # (INT=130, TERM=143) — those are not crashes and need no evidence.
    case "${rc}" in
        0|130|143) : ;;
        *) _archive_ray_sessions ;;
    esac
    # Stop Ray workers and head (multi-node only)
    if [[ ${#WORKER_PIDS[@]} -gt 0 ]]; then
        kill "${WORKER_PIDS[@]}" 2>/dev/null || true
    fi
    if [[ -n "${RAY_HEAD_PID}" ]]; then
        kill "${RAY_HEAD_PID}" 2>/dev/null || true
    fi
    if [[ -n "${NATIVE_LLM_PID}" ]]; then
        kill "${NATIVE_LLM_PID}" 2>/dev/null || true
    fi
    if [[ "${RIVAULT_NATIVE_LLM_RUNNER:-}" == "glm52-vllm-moet" && ${#RAY_NODES[@]} -gt 0 ]]; then
        # The worker raylet lives in the user systemd manager, outside every
        # step cgroup, so `ray stop` alone would leave the unit behind.
        if [[ -n "${GLM_RAY_UNIT:-}" && ${#RAY_NODES[@]} -gt 1 ]]; then
            srun --nodes=1 --ntasks=1 --nodelist="${RAY_NODES[1]}" --overlap \
                systemctl --user stop "${GLM_RAY_UNIT}.service" >/dev/null 2>&1 || true
        fi
        for wnode in "${RAY_NODES[@]}"; do
            srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap \
                "${VLLM_MOET_VENV}/bin/ray" stop --force >/dev/null 2>&1 || true
        done
    fi
    # TensorFold pair (ADR-106 D-8): both ranks and their memguards.
    if [[ "${RIVAULT_NATIVE_LLM_RUNNER:-}" == "tensorfold-dsv41" ]] && declare -F tensorfold_stop >/dev/null; then
        tensorfold_stop
    fi
    # SGLang multi-node ranks (sglang_runner.sh, 2026-11-12).
    if [[ "${RIVAULT_NATIVE_LLM_RUNNER:-}" == "sglang-mn" ]] && declare -F sglang_stop >/dev/null; then
        sglang_stop
    fi
    # Stop standalone multi-node vLLM (host-network container, not on the bridge)
    podman rm -f rivault-vllm-mn >/dev/null 2>&1 || true
    podman rm -f rivault-ray-head >/dev/null 2>&1 || true
    # Stop Ray worker containers on the remaining nodes (multi-node only)
    if [[ ${#RAY_NODES[@]} -gt 1 ]]; then
        for ((i=1; i<${#RAY_NODES[@]}; i++)); do
            srun --nodes=1 --ntasks=1 --nodelist="${RAY_NODES[$i]}" --overlap \
                podman rm -f rivault-ray-worker >/dev/null 2>&1 || true
        done
    fi
    cleanup_ssh_tunnels
    podman-compose --project-name "${RIVAULT_EXIT_PROJECT}" --in-pod false \
               --env-file "./env.${uuid}" \
               --file "./userdata-access.yaml" \
               down >/dev/null 2>&1 || true
    podman-compose --project-name "${RIVAULT_COMPOSE_PROJECT}" --in-pod false \
               --env-file "./env.${uuid}" \
               --file "./serve-model.yaml" ${GPUoverride[@]} ${DbOverride[@]} \
               down >/dev/null 2>&1 || true
    podman network rm -f "${RIVAULT_NETWORK_NAME}" >/dev/null 2>&1 || true
    # Clear /tmp/run-user-* runtime state left by podman
    rm -rf "/tmp/run-user-$(id -u)/containers" 2>/dev/null || true
    rm -rf "/tmp/run-user-$(id -u)/libpod/tmp" 2>/dev/null || true
    if [[ -n "${RIVAULT_STOP_REQUEST_FILE}" ]]; then
        rm -f "${RIVAULT_STOP_REQUEST_FILE}" >/dev/null 2>&1 || true
    fi
    if [[ "${RIVAULT_GPU_OVERRIDE_GENERATED:-0}" == "1" && -n "${RIVAULT_GPU_OVERRIDE_FILE:-}" ]]; then
        rm -f "${RIVAULT_GPU_OVERRIDE_FILE}" >/dev/null 2>&1 || true
    fi
    rm -f "./env.${uuid}" \
          "./nginx_fs/out-nginx.conf.${uuid}" \
          "./coredns_fs/coredns.conf.${uuid}" \
          "./litellm_fs/config.yaml.${uuid}" >/dev/null 2>&1 || true
    rm -rf "./runtime-litellm-migrations.${uuid}" >/dev/null 2>&1 || true
    return "$rc"
}

trap 'cleanup_stack "signal:TERM" 143; exit 143' TERM
trap 'cleanup_stack "signal:INT" 130; exit 130' INT
trap 'cleanup_stack "exit" "$?"' EXIT

run_litellm_db_sql_migrations() {
    if [[ "${_litellm_db_profile_active}" -ne 1 || "${_litellm_db_sql_migrations}" != "true" ]]; then
        return 0
    fi

    local migrations_dir="./runtime-litellm-migrations.${uuid}"
    local litellm_image="${LITELLM_IMAGE}"
    local postgres_image="docker.io/postgres:${POSTGRES_VERSION:-17}"
    local postgres_container_id=""
    local db_ready=0
    local applied_count=""

    echo "[rivault] Preparing LiteLLM DB schema using bundled SQL migrations..."
    rm -rf "${migrations_dir}" 2>/dev/null || true
    mkdir -p "${migrations_dir}"

    if ! _rivault_compose_up podman-compose --project-name "${RIVAULT_COMPOSE_PROJECT}" --in-pod false \
             --env-file "./env.${uuid}" \
             --file "./serve-model.yaml" \
             ${GPUoverride[@]} ${DbOverride[@]} \
             ${_profile_flags} \
             up --remove-orphans --detach ll-postgres; then
        echo "[rivault] ERROR: failed to start ll-postgres for LiteLLM DB migrations"
        return 1
    fi

    for _attempt in $(seq 1 60); do
        postgres_container_id="$(podman ps --filter "name=${RIVAULT_COMPOSE_PROJECT}_ll-postgres_1" --format '{{.ID}}' | head -1)"
        if [[ -n "${postgres_container_id}" ]] && \
           podman run --rm --network "container:${postgres_container_id}" \
               -e "PGPASSWORD=${_litellm_postgres_password}" \
               "${postgres_image}" \
               psql -h 127.0.0.1 -U "${_litellm_postgres_user}" -d "${_litellm_postgres_db}" \
                    -Atc 'select 1' >/dev/null 2>&1; then
            db_ready=1
            break
        fi
        sleep 2
    done
    if [[ "${db_ready}" -ne 1 ]]; then
        echo "[rivault] ERROR: ll-postgres did not become ready for LiteLLM DB migrations"
        return 1
    fi

    if ! podman run --rm --user 0:0 \
             -v "$(pwd)/${migrations_dir}:/out:rw" \
             --entrypoint sh \
             "${litellm_image}" \
             -lc 'set -e
for src in \
    /app/litellm-proxy-extras/litellm_proxy_extras/migrations \
    /usr/lib/python*/site-packages/litellm_proxy_extras/migrations; do
    if [ -d "$src" ]; then
        cp -R "$src" /out/migrations
        exit 0
    fi
done
echo "LiteLLM migrations directory not found in image" >&2
exit 42'; then
        echo "[rivault] ERROR: failed to extract LiteLLM SQL migrations from ${litellm_image}"
        return 1
    fi

    applied_count="$({
        podman run --rm --network "container:${postgres_container_id}" \
            -v "$(pwd)/${migrations_dir}/migrations:/migrations:ro" \
            -e "PGPASSWORD=${_litellm_postgres_password}" \
            -e "LITELLM_POSTGRES_USER=${_litellm_postgres_user}" \
            -e "LITELLM_POSTGRES_DB=${_litellm_postgres_db}" \
            "${postgres_image}" \
            sh -lc 'set -e
count=0
for file in /migrations/*/migration.sql; do
    [ -f "$file" ] || continue
    count=$((count + 1))
    psql -v ON_ERROR_STOP=1 \
         -h 127.0.0.1 \
         -U "$LITELLM_POSTGRES_USER" \
         -d "$LITELLM_POSTGRES_DB" \
         -f "$file" >/dev/null
done
printf "%s" "$count"'
    } 2>/dev/null)" || {
        echo "[rivault] ERROR: failed to apply LiteLLM SQL migrations"
        return 1
    }

    if [[ -z "${applied_count}" || "${applied_count}" -eq 0 ]]; then
        echo "[rivault] ERROR: no LiteLLM SQL migrations were applied"
        return 1
    fi
    echo "[rivault] LiteLLM DB schema initialized (${applied_count} SQL migrations)."
}

# ─── Native GLM-5.2 runner ───────────────────────────────────────────────────
start_native_glm52() {
    local node_count="${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}"
    local fabric_if="${VLLM_FABRIC_IFACE:-enp1s0f1np1}"
    local venv="${VLLM_MOET_VENV:?VLLM_MOET_VENV is required}"
    local repo="${VLLM_MOET_REPO:?VLLM_MOET_REPO is required}"
    local nccl_so="${VLLM_NCCL_SO_PATH:?VLLM_NCCL_SO_PATH is required}"
    local planes="${VLLM_MOE_W2_PREPACKED_DIR:?VLLM_MOE_W2_PREPACKED_DIR is required}"
    local required_partition="${VLLM_REQUIRED_PARTITION:-}"
    local model="${_vllm_host_model_path}"
    local head_ip worker_ip ray_common
    local -a native_extra_args=()

    [[ "${node_count}" -eq 2 ]] || {
        echo "[rivault] FATAL: glm52-vllm-moet requires exactly two nodes" >&2
        return 1
    }
    # The partition is deployment configuration, not a property of this runner:
    # any 2-node DGX-Spark partition works provided the fabric iface and the
    # per-node prerequisites below are present. Set VLLM_REQUIRED_PARTITION in
    # the provision roster to pin it; leave unset to accept any 2-node
    # partition. (Was hardcoded to `edge-double`, which blocked running GLM on
    # `spark-double` while laguna occupies `edge-double`.)
    if [[ -n "${required_partition}" && "${SLURM_JOB_PARTITION:-}" != "${required_partition}" ]]; then
        echo "[rivault] FATAL: glm52-vllm-moet pinned to ${required_partition}, got ${SLURM_JOB_PARTITION:-unset}" >&2
        return 1
    fi

    mapfile -t RAY_NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-}")
    [[ ${#RAY_NODES[@]} -eq 2 ]] || {
        echo "[rivault] FATAL: could not resolve both GLM nodes" >&2
        return 1
    }

    for wnode in "${RAY_NODES[@]}"; do
        # shellcheck disable=SC2016  # Positional parameters expand in remote bash.
        if ! srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap bash -c \
            'test -x "$1/bin/vllm" && test -x "$1/bin/ray" && test -f "$2/spark/purge-cache.py" && test -r "$3" && test -d "$4" && find "$4" -type f -print -quit | grep -q .' \
            _ "${venv}" "${repo}" "${nccl_so}" "${planes}"; then
            echo "[rivault] FATAL: native GLM prerequisites missing on ${wnode}" >&2
            return 1
        fi
    done
    [[ -f "${model}/config.json" ]] || {
        echo "[rivault] FATAL: GLM model config missing at ${model}" >&2
        return 1
    }

    head_ip="$(srun --nodes=1 --ntasks=1 --nodelist="${RAY_NODES[0]}" --overlap \
        ip -4 -o addr show dev "${fabric_if}" | awk '{sub(/\/.*/, "", $4); print $4; exit}')"
    worker_ip="$(srun --nodes=1 --ntasks=1 --nodelist="${RAY_NODES[1]}" --overlap \
        ip -4 -o addr show dev "${fabric_if}" | awk '{sub(/\/.*/, "", $4); print $4; exit}')"
    [[ -n "${head_ip}" && -n "${worker_ip}" ]] || {
        echo "[rivault] FATAL: cannot resolve ${fabric_if} addresses" >&2
        return 1
    }

    # FlashInfer resolves its JIT workspace to $FLASHINFER_WORKSPACE_BASE/.cache
    # /flashinfer/<ver>/<arch>. The default base is $HOME, which on bdrt is a
    # SHARED NFS home: both ranks then race on the same os.makedirs() and one of
    # them dies with FileNotFoundError on the freshly created directory (job
    # 3049). Give each rank a node-local base — no race, and JIT artifacts land
    # on local nvme instead of NFS.
    local flashinfer_base="${VLLM_FLASHINFER_WORKSPACE_BASE:-/var/tmp/umrs-glm52/flashinfer}"
    # GLM-5.2 needs FlashInfer's SM120 sparse-MLA decode kernel, and the
    # flashinfer-jit-cache cu130 AOT wheel has no aarch64 build — the kernel is
    # JIT-compiled on first use. Ray actors inherit the raylet's PATH, so both
    # raylets must see `nvcc` and `ninja` or the backend selector reports
    # "FLASHINFER_MLA_SPARSE_SM120 requires FlashInfer's sparse MLA decode API"
    # and no attention backend is left (job 3051). Same requirement is called
    # out in the vLLM-Moet spark RUNBOOK ("raylets from login shells").
    local cuda_home="${CUDA_HOME:-/usr/local/cuda}"
    local ray_path="${venv}/bin:${cuda_home}/bin:${PATH}"
    # DeepGEMM JIT-compiles its layout kernels into $VLLM_CACHE_ROOT/deep_gemm/
    # cache. The default root is $HOME/.cache/vllm — shared NFS again — and
    # DeepGEMM's C++ helper does check-then-create without tolerating EEXIST,
    # so both ranks racing there kill the engine with "Failed to make
    # directory: ... created: false, value: 17" (job 3052). Give each rank a
    # node-local root AND pre-create the leaf below, so no rank ever has to
    # win the mkdir.
    local vllm_cache_root="${VLLM_CACHE_ROOT_LOCAL:-/var/tmp/umrs-glm52/vllm-cache}"
    # The MoE-W2 (2-bit expert) hook MUST be in the RAYLET env, not just the
    # driver's. Ray workers inherit the raylet's environment and apply it OVER
    # the driver's, so exporting these after `ray start` (as this function used
    # to) leaves every Worker_TP with the hook disabled: Fp8MoEMethod then takes
    # the upstream modular-kernel branch and dies with "Fp8MoEMethod uses the
    # new modular kernel initialization logic. This function should not be
    # called." (job 3053). It also explains POOL-PRUNED never appearing — the
    # workers never saw the prepacked planes either. Both failures are recorded
    # in the vLLM-Moet handoff 01-tp2-cudagraph-nccl-replay-hang.md.
    # Only node-local truths go here: the planes dir is a per-node path holding
    # that rank's own TP2 planes, which is what the handoff requires.
    local moe_common="VLLM_MOE_W2=1 VLLM_MOE_W2_PLANES_MMAP=1 VLLM_MOE_W2_CUBIT_DIR=${repo}/kernels/cubins-sm120 VLLM_MOE_W2_DELTA_GB=${VLLM_MOE_W2_DELTA_GB:-0} VLLM_MOE_W2_PREPACKED_DIR=${planes}"
    ray_common="RAY_memory_monitor_refresh_ms=0 RAY_local_fs_capacity_threshold=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=${fabric_if} GLOO_SOCKET_IFNAME=${fabric_if} NCCL_GRAPH_MIXING_SUPPORT=1 VLLM_NCCL_SO_PATH=${nccl_so} MALLOC_MMAP_THRESHOLD_=65536 FLASHINFER_WORKSPACE_BASE=${flashinfer_base} VLLM_CACHE_ROOT=${vllm_cache_root} CUDA_HOME=${cuda_home} PATH=${ray_path} ${moe_common}"
    export FLASHINFER_WORKSPACE_BASE="${flashinfer_base}"
    export VLLM_CACHE_ROOT="${vllm_cache_root}"
    export CUDA_HOME="${cuda_home}"
    export PATH="${ray_path}"
    # Global (not local): the exit trap stops this unit from another function.
    GLM_RAY_UNIT="rivault-ray-worker-${SLURM_JOB_ID:-0}"
    echo "[rivault] Native GLM fabric: ${RAY_NODES[0]}=${head_ip}, ${RAY_NODES[1]}=${worker_ip}"

    for wnode in "${RAY_NODES[@]}"; do
        srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap \
            mkdir -p "${vllm_cache_root}/deep_gemm/cache" "${flashinfer_base}" >/dev/null 2>&1 || true
        srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap \
            "${venv}/bin/ray" stop --force >/dev/null 2>&1 || true
    done
    srun --nodes=1 --ntasks=1 --nodelist="${RAY_NODES[1]}" --overlap \
        systemctl --user stop "${GLM_RAY_UNIT}.service" >/dev/null 2>&1 || true

    # ── Ray head: started by the BATCH STEP itself, never via `srun` ─────────
    # ROOT CAUSE (job 3043, 2026-07-28): the head used to be launched as
    # `srun ... ray start --head`. `ray start` daemonizes and returns, so that
    # step COMPLETES immediately — and slurmstepd then tears down the step's
    # cgroup, taking the freshly daemonized GCS with it. The worker, starting
    # seconds later, hit "Failed to connect to GCS at 10.200.0.1:6379 within 5
    # seconds" and start_native_glm52 returned 1.
    # Slurm runs the batch script on the first node of the allocation, which is
    # exactly RAY_NODES[0], so the head can simply run here: the batch shell
    # lives for the whole job, and (per the container path's note below) batch
    # shells are also immune to this cluster's ~60 s srun-step killer.
    # Compare against SLURMD_NODENAME, not `hostname -s`: on this cluster the
    # Slurm node names (dgx-spark-N) differ from the hosts' own short hostnames
    # (spark-atom-N), and RAY_NODES holds Slurm node names.
    _batch_node="${SLURMD_NODENAME:-$(hostname -s)}"
    if [[ "${_batch_node}" != "${RAY_NODES[0]}" ]]; then
        echo "[rivault] FATAL: batch step on ${_batch_node}, expected head node ${RAY_NODES[0]}" >&2
        return 1
    fi
    env ${ray_common} VLLM_HOST_IP="${head_ip}" \
        "${venv}/bin/ray" start --head --node-ip-address="${head_ip}" --port=6379 \
        --num-gpus=1 --object-store-memory=2000000000 --include-dashboard=false || return 1

    # ── Ray worker: escape the step cgroup via the user systemd manager ──────
    # The worker cannot run in the batch step (wrong node) and cannot survive a
    # foreground `srun` step: this cluster SIGTERMs every running srun step of
    # this user's jobs on a ~60 s cadence (see the detached-container note in
    # the multi-node container path). The container path escapes by detaching
    # under libpod-conmon-*.scope; the native path has no container, so use the
    # same escape hatch directly — `systemd-run --user` starts the raylet under
    # the node's user systemd manager, outside the step cgroup. `--block` keeps
    # the unit alive as the raylet's supervisor. The srun step that calls
    # systemd-run returns immediately, so it is never around long enough to be
    # killed. Validated on dgx-spark-[0-1] (probe job 3044): both nodes stayed
    # registered with 2.0/2.0 GPU for 4 min, worker unit still `active`.
    local _setenv_flags=()
    for _kv in ${ray_common}; do _setenv_flags+=( "--setenv=${_kv}" ); done
    _setenv_flags+=( "--setenv=VLLM_HOST_IP=${worker_ip}" )
    srun --nodes=1 --ntasks=1 --nodelist="${RAY_NODES[1]}" --overlap \
        systemd-run --user --unit="${GLM_RAY_UNIT}" --collect "${_setenv_flags[@]}" \
        "${venv}/bin/ray" start --address="${head_ip}:6379" \
        --node-ip-address="${worker_ip}" --num-gpus=1 \
        --object-store-memory=2000000000 --block || return 1

    # Both ranks must be registered before `vllm serve` starts placing workers,
    # otherwise vLLM waits on GPUs that have not joined the cluster yet.
    local _ray_deadline=$(( SECONDS + ${VLLM_RAY_CLUSTER_TIMEOUT:-300} ))
    local _ray_gpus=""
    while (( SECONDS < _ray_deadline )); do
        _ray_gpus="$(env RAY_ADDRESS="${head_ip}:6379" "${venv}/bin/ray" status 2>/dev/null \
            | grep -oE '[0-9]+\.?[0-9]*/2\.0 GPU' | head -1)"
        [[ -n "${_ray_gpus}" ]] && break
        sleep 5
    done
    if [[ -z "${_ray_gpus}" ]]; then
        echo "[rivault] FATAL: Ray cluster did not reach 2 GPUs within ${VLLM_RAY_CLUSTER_TIMEOUT:-300}s" >&2
        env RAY_ADDRESS="${head_ip}:6379" "${venv}/bin/ray" status 2>&1 | head -20 >&2
        return 1
    fi
    echo "[rivault] Ray cluster ready: ${_ray_gpus}"

    RAY_ADDRESS="${head_ip}:6379"
    HEAD_IP="${head_ip}"
    export RAY_ADDRESS VLLM_HOST_IP="${head_ip}"
    export VLLM_MOE_W2=1 VLLM_MOE_W2_PLANES_MMAP=1
    export VLLM_MOE_W2_CUBIT_DIR="${repo}/kernels/cubins-sm120"
    export VLLM_MOE_W2_DELTA_GB="${VLLM_MOE_W2_DELTA_GB:-0}"
    export VLLM_MOE_W2_FADVISE_GLOB="${VLLM_MOE_W2_FADVISE_GLOB:-}"
    export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-65536}"

    srun --nodes=1 --ntasks=1 --nodelist="${RAY_NODES[0]}" --overlap \
        "${venv}/bin/python" "${repo}/spark/purge-cache.py" "$(dirname "${model}")" || true
    srun --nodes=1 --ntasks=1 --nodelist="${RAY_NODES[1]}" --overlap \
        "${venv}/bin/python" "${repo}/spark/purge-cache.py" "$(dirname "${model}")" || true

    # Use the RAW roster flags, not the merged VLLM_EXTRA_ARGS: the merge above
    # prepends container-only paths (e.g. `--tokenizer=/tokenizer`, a bind-mount
    # target that exists only inside the vLLM container). This runner executes a
    # bare host venv, where that path does not exist — job 3047 died with
    # HFValidationError: Repo id ... '/tokenizer'. GLM-5.2's tokenizer lives in
    # the model snapshot directory, so no --tokenizer flag is needed here.
    if [[ -n "${_roster_extra_args:-}" ]]; then
        read -r -a native_extra_args <<< "${_roster_extra_args}"
    fi
    # Tool/reasoning parsers: GLM-5.2 emits GLM-format tool calls and <think>
    # reasoning. Without parsers, tool calls leak as plain text and agent
    # clients stall (same failure class as Laguna/poolside_v1, job 2996).
    # Model-card recipe: --tool-call-parser glm47 --reasoning-parser glm45.
    "${venv}/bin/vllm" serve "${model}" \
        --served-model-name "${VLLM_SERVED_MODEL_NAME:-glm-5.2}" \
        --api-key "${VLLM_API_KEY}" --trust-remote-code \
        --distributed-executor-backend ray --tensor-parallel-size 2 \
        --kv-cache-dtype fp8 --max-model-len "${VLLM_MAX_MODEL_LEN:-98304}" \
        --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL:-0.85}" \
        --kv-cache-memory-bytes "${VLLM_KV_CACHE_MEMORY_BYTES:-10737418240}" \
        --max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS:-512}" \
        --max-num-seqs "${VLLM_MAX_NUM_SEQS:-2}" \
        --enable-auto-tool-choice \
        --tool-call-parser "${VLLM_TOOL_CALL_PARSER:-glm47}" \
        --reasoning-parser "${VLLM_REASONING_PARSER:-glm45}" \
        --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_K:-1}}" \
        --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"]}' \
        --host 0.0.0.0 --port 8000 "${native_extra_args[@]}" &
    NATIVE_LLM_PID=$!

    RIVAULT_PROFILES="$(echo "${RIVAULT_PROFILES}" | tr ' ' '\n' | grep -vxE 'vllm|vision-bentoml' | tr '\n' ' ')"
    _profile_flags=""
    for _p in ${RIVAULT_PROFILES}; do
        _profile_flags="${_profile_flags} --profile ${_p}"
    done
    sed -i "s@http://vllm:8000/v1@http://${HEAD_IP}:8000/v1@g" "./litellm_fs/config.yaml.${uuid}"
    echo "[rivault] LiteLLM repointed to native GLM at http://${HEAD_IP}:8000/v1"
}

# ─── Multi-node Ray cluster bootstrap ────────────────────────────────────────
# When Slurm allocates more than one node, bootstrap a Ray cluster across the
# allocation before starting the compose stack.  The vLLM container (in compose)
# then connects to the Ray cluster via --distributed-executor-backend ray and
# RAY_ADDRESS, allowing pipeline-parallel serving of models that exceed one
# node's GPU memory (e.g. GLM-5.2 223 GB across 2 × 128 GB GB10 nodes).
#
# Ray head runs in a --network host container on the head node; Ray workers run
# in --network host containers on the remaining nodes via srun.  The vLLM
# container (on the genai-private-net bridge) reaches the Ray head through the
# bridge gateway, which routes to the host's external IP.
_MULTI_NODE=0
if [[ "${RIVAULT_NATIVE_LLM_RUNNER:-}" == "glm52-vllm-moet" ]]; then
    _MULTI_NODE=1
    start_native_glm52 || exit 1
elif [[ "${RIVAULT_NATIVE_LLM_RUNNER:-}" == "tensorfold-dsv41" ]]; then
    # ADR-106 D-8: the TensorFold engine adapter (DeepSeek-V4.1-Flash-1017 on
    # two GB10). Both ranks run as detached rootless-podman containers; the
    # head rank is the engine the monitor below watches and respawns.
    _MULTI_NODE=1
    # shellcheck disable=SC1091  # shipped beside this wrapper
    source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/tensorfold_runner.sh"
    start_tensorfold || exit 1
    _launch_engine_mn() { tf_launch_ranks; }
    RIVAULT_PROFILES="$(echo "${RIVAULT_PROFILES}" | tr ' ' '\n' | grep -vxE 'vllm|vision-bentoml' | tr '\n' ' ')"
    _profile_flags=""
    for _p in ${RIVAULT_PROFILES}; do
        _profile_flags="${_profile_flags} --profile ${_p}"
    done
    tf_repoint_litellm "./litellm_fs/config.yaml.${uuid}"
elif [[ "${RIVAULT_NATIVE_LLM_RUNNER:-}" == "sglang-mn" ]]; then
    # SGLang across nodes without Ray (2026-11-12): DeepSeek-V4.1-Flash-1017
    # NVFP4 on ai-pro6000 (2 nodes x 2 RTX PRO 6000, TP=4). Rank 0 serves the
    # OpenAI API and is the engine the monitor below watches and respawns.
    _MULTI_NODE=1
    # shellcheck disable=SC1091  # shipped beside this wrapper
    source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/sglang_runner.sh"
    start_sglang_mn || exit 1
    _launch_engine_mn() { sg_launch_ranks; }
    RIVAULT_PROFILES="$(echo "${RIVAULT_PROFILES}" | tr ' ' '\n' | grep -vxE 'vllm|vision-bentoml' | tr '\n' ' ')"
    _profile_flags=""
    for _p in ${RIVAULT_PROFILES}; do
        _profile_flags="${_profile_flags} --profile ${_p}"
    done
    sg_repoint_litellm "./litellm_fs/config.yaml.${uuid}"
elif [[ "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}" -gt 1 ]]; then
    _MULTI_NODE=1
    echo "[rivault] Multi-node allocation: ${SLURM_JOB_NUM_NODES:-${SLURM_NNODES}} nodes"

    mapfile -t RAY_NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-}")
    HEAD_NODE="${RAY_NODES[0]:-$(hostname)}"
    HEAD_IP="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9]+\.' | head -1)"
    if [[ -z "${HEAD_IP}" ]]; then
        HEAD_IP="$(getent hosts "${HEAD_NODE}" | awk '{print $1; exit}')"
    fi
    if [[ -z "${HEAD_IP}" ]]; then
        echo "[rivault] FATAL: cannot determine head node IP for Ray bootstrap" >&2
        exit 1
    fi

    RAY_PORT=6379
    RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
    VLLM_IMAGE="${VLLM_DOCKER_IMAGE:-docker.io/vllm/vllm-openai:${VLLM_DOCKER_TAG:-v0.20.0}}"

    # ─── vLLM image preflight & pre-pull (2026-09-17 guard, ported from the
    # bdrt dual-Spark session) ────────────────────────────────────────────────
    # `podman run` does an implicit pull, but for large images (~11GB) this
    # race conditions the readiness probe. Pull first so `podman run` starts
    # immediately with a cached image.
    #
    # Guard classes (devel-bucketed by jobs 5191/5195 on bdrt):
    #   - 'localhost/*' images: staged on-node by compose/deploy or SIF archives
    #     and must NEVER be pulled from a registry — those tugs always fail, and
    #     silently swapping in the default cu130-nightly boots the WRONG engine
    #     build (job 5195 class). Preflight `podman image exists` and FATAL fast
    #     when absent — never substitute.
    #   - remote images: pull once with the same one-time swap allowed on pull
    #     failure (existing behavior preserved).
    echo "[rivault] Preflight: vLLM image ${VLLM_IMAGE}..."
    case "${VLLM_IMAGE}" in
        localhost/*|lcr.io/*)
            if podman image exists "${VLLM_IMAGE}"; then
                echo "[rivault] localhost image present (already staged)."
            else
                echo "[rivault] FATAL: '${VLLM_IMAGE}' is localhost-staged and missing on $(hostname)."
                echo "[rivault]        Load it first (compose/service-image or archive pull); automatic"
                echo "[rivault]        registry substitution is disabled for localhost/* images (booted"
                echo "[rivault]        the wrong engine silently, see jobs 5191/5195)."
                exit 1
            fi
            # Per-node preflight on multi-node launches: every worker's srun
            # podman run also assumes the image exists locally — it must be
            # staged there too, or we fail at worker spawn (96s-2m later) with
            # a different signature each time (the bdrt dual-Spark 5196 class).
            if [[ -n "${SLURM_JOB_NODELIST:-}" ]]; then
                local _mn_wnode
                for _mn_wnode in $(scontrol show hostnames "${SLURM_JOB_NODELIST}"); do
                    if ! srun --overlap --nodes=1 --ntasks=1 --nodelist="${_mn_wnode}" \
                            podman image exists "${VLLM_IMAGE}"; then
                        echo "[rivault] FATAL: '${VLLM_IMAGE}' missing on worker ${_mn_wnode} (localhost-staged)"
                        echo "[rivault]        image must be staged on EVERY node before launch (compose/deploy/archive)."
                        exit 1
                    fi
                done
            fi
            ;;
        *)
            podman pull "${VLLM_IMAGE}" >/dev/null 2>&1 || {
                echo "[rivault] WARN: vLLM image pull failed — attempting fallback tag..."
                podman pull "docker.io/vllm/vllm-openai:cu130-nightly-aarch64" >/dev/null 2>&1 || {
                    echo "[rivault] FATAL: could not pull vLLM image. Check network or image tag."
                    exit 1
                }
                VLLM_IMAGE="docker.io/vllm/vllm-openai:cu130-nightly-aarch64"
            }
            ;;
    esac
    echo "[rivault] vLLM image ready (${VLLM_IMAGE})."

    # Default the tensor-parallel degree in the SCRIPT's shell scope. The env
    # file heredoc's `VLLM_TP=${VLLM_TP:-1}` only substitutes into the file
    # text — it does NOT assign this shell variable. The multi-node head/worker
    # podman commands below interpolate `${VLLM_TP}` (vllm serve -tp) and
    # `${_gpus_per_node}` (ray start --num-gpus) directly via outer-shell
    # expansion, so an unset VLLM_TP produced empty flags and `ray start`
    # failed, so the GCS never bound and the whole stack timed out. Roster may
    # pin VLLM_TP (e.g. DSpark TP=2); the standard VLLM_TENSOR_PARALLEL_SIZE
    # name is honored as a fallback so a roster/site value forms a cross-node TP
    # group. Default is TP=1 (across-node PP).
    VLLM_TP="${VLLM_TP:-${VLLM_TENSOR_PARALLEL_SIZE:-1}}"

    # Physical GPUs per node. GB10 DGX-Spark nodes have exactly 1; other sites
    # override via VLLM_GPUS_PER_NODE. This is the actual device count each Ray
    # node advertises to the cluster (`ray start --num-gpus`) and is DISTINCT
    # from VLLM_TP. The previous code conflated the two (num-gpus=VLLM_TP,
    # want_gpus=VLLM_TP*nodes), which only holds when tensor-parallel stays
    # within a single node. A cross-node TP group (e.g. DSpark DeepSeek-V4:
    # TP=2 spanning 2 × 1-GPU nodes) needs num-gpus = real per-node count = 1,
    # and a total GPU target of gpus_per_node × nodes, NOT VLLM_TP × nodes.
    _gpus_per_node="${VLLM_GPUS_PER_NODE:-1}"
    _nodes="${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}"

    # Total real GPUs in the Ray cluster. vLLM places exactly TP × PP workers
    # onto them, so TP × PP MUST equal this count.
    _want_gpus=$(( _gpus_per_node * _nodes ))

    # Derive PP from the cluster size and the requested TP when the roster did
    # not pin it (PP = total_gpus / TP). One formula covers both topologies:
    #   • GLM-5.2 (TP unset → 1): PP = _want_gpus / 1 = nodes → across-node PP.
    #   • DSpark  (TP = 2):       PP = _want_gpus / 2 = 1     → cross-node TP group.
    # An explicit roster VLLM_PP > 1 is respected verbatim.
    if [[ "${VLLM_PP:-1}" -le 1 ]]; then
        if (( VLLM_TP <= 0 || _want_gpus % VLLM_TP != 0 )); then
            echo "[rivault] FATAL: cluster GPUs (${_want_gpus}) not divisible by VLLM_TP (${VLLM_TP})" >&2
            exit 1
        fi
        VLLM_PP=$(( _want_gpus / VLLM_TP ))
        echo "[rivault] Derived VLLM_PP=${VLLM_PP} (=${_want_gpus} GPUs / TP ${VLLM_TP})"
    fi

    # Invariant: TP × PP must exactly consume the cluster GPUs, else vLLM's
    # worker placement will hang waiting for GPUs that do not exist (or leave
    # GPUs idle).
    if (( VLLM_TP * VLLM_PP != _want_gpus )); then
        echo "[rivault] FATAL: TP×PP (${VLLM_TP}×${VLLM_PP}) != cluster GPUs (${_gpus_per_node}×${_nodes}=${_want_gpus})" >&2
        exit 1
    fi

    # Export Ray vars and persist them to the env file BEFORE launching the
    # head container (the co-located vLLM driver reads VLLM_PP / RAY_ADDRESS
    # from the env file).
    export VLLM_DISTRIBUTED_EXECUTOR_BACKEND=ray
    export RAY_ADDRESS="${RAY_ADDRESS}"
    export VLLM_PP
    cat >> "./env.${uuid}" <<RAYEOF

# ─── Multi-node Ray (auto-generated) ─────────────────────────────────────────
VLLM_DISTRIBUTED_EXECUTOR_BACKEND=${VLLM_DISTRIBUTED_EXECUTOR_BACKEND}
RAY_ADDRESS=${RAY_ADDRESS}
VLLM_PP=${VLLM_PP}
RAYEOF

    # Resolve vLLM host mounts / paths from the env file for the head container.
    # The vLLM driver MUST run in the SAME container as the Ray head: a driver
    # in a separate container cannot resolve its local Ray node (the Ray session
    # dir /tmp/ray is per-container), which fails with
    #   "No node info found matching attributes: ''".
    # Co-locating the driver with `ray start --head` shares the session, node
    # identity and Ray install, so ray.init() resolves the local node cleanly.
    _envval() { /bin/grep "^$1=" "./env.${uuid}" | head -1 | awk -F'=' '{print $2}'; }
    _mn_hf="$(_envval VLLM_PATH_TO_HUGGINGFACE)"
    _mn_model_host="$(_envval VLLM_HOST_MODEL_PATH)"
    _mn_model_ctr="$(_envval VLLM_CONTAINER_MODEL_PATH)"
    _mn_tok_host="$(_envval VLLM_TOKENIZER_HOST_PATH)"; _mn_tok_host="${_mn_tok_host:-/dev/null}"
    _mn_tok_ctr="$(_envval VLLM_TOKENIZER_CONTAINER_PATH)"; _mn_tok_ctr="${_mn_tok_ctr:-/tokenizer}"
    _mn_s3host="$(_envval UMRS_S3_BUCKET_HOST)"
    _mn_priv="$(_envval PRIV_IP1TO3)"; _mn_priv="${_mn_priv:-10.0.0}"
    _mn_nginxout="$(_envval NGINX_OUT_IP4)"; _mn_nginxout="${_mn_nginxout:-252}"
    # User-namespace mode MUST mirror the single-node compose (serve-model.yaml:
    # `userns_mode: ${RIVAULT_USERNS_MODE:-keep-id:uid=0,gid=0}`). The value is
    # RUNTIME-DEPENDENT: crun sites use keep-id (needed for Lustre), runc sites
    # (rccs-cloud GB10 DGX-Spark) use `host`. Injected from site.yaml as
    # RIVAULT_USERNS_MODE. Using the wrong mode is why the Ray worker actors
    # could NVML-detect the GPU yet fail to create a CUDA context.
    _mn_userns="$(_envval RIVAULT_USERNS_MODE)"; _mn_userns="${_mn_userns:-keep-id:uid=0,gid=0}"

    _mn_vllm_args=(
        # --- GPU device passthrough (identical to the single-node compose) ---
        --device /dev/nvidia0 --device /dev/nvidiactl
        --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools
        --device /dev/nvidia-caps/nvidia-cap1 --device /dev/nvidia-caps/nvidia-cap2
        # --- Container namespace/cap config (MUST match serve-model.yaml) ---
        # The single-node compose sets `userns_mode: ${RIVAULT_USERNS_MODE:-...}`
        # + `cap_add: sys_nice`. The userns value is RUNTIME-DEPENDENT (crun →
        # keep-id, runc/rccs-cloud → host). With the WRONG mode the rootless
        # container can QUERY the GPU via NVML (nvmlDeviceGetCount()>0) but
        # CANNOT create a CUDA *context*: the vLLM RayWorkerWrapper actors then
        # crash on their first device op (`torch.zeros(1, device=cuda)` in
        # cuda_communicator.py:75) with `CUDA error: unknown error`
        # (cudaErrorUnknown) on BOTH nodes — before any NCCL traffic. Mirroring
        # the single-node namespace/cap config is what lets CUDA-context
        # creation succeed in the Ray worker subprocess.
        --userns "${_mn_userns}"
        --cap-add SYS_NICE
        # NOTE: do NOT add `--ipc host` here — podman rejects combining a host
        # IPC namespace with `--shm-size` (see the `--shm-size` on the head
        # and worker `podman run` below), which the Ray object store relies on.
        -v "${_mn_hf}/:/root/.cache/huggingface:ro"
        -v "${_mn_hf}/modules/:/root/.cache/huggingface/modules/"
        -v "${_mn_model_host}:${_mn_model_ctr}:ro"
        -v /usr/lib/aarch64-linux-gnu/libcuda.so.1:/usr/lib/aarch64-linux-gnu/libcuda.so.1:ro
        -v /usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1:/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1:ro
        -v /usr/lib/aarch64-linux-gnu/libnvidia-ptxjitcompiler.so.1:/usr/lib/aarch64-linux-gnu/libnvidia-ptxjitcompiler.so.1:ro
        -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1
        # Match the single-node GPU override env exactly.
        -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility
        # Match single-node: point Triton straight at the bind-mounted driver
        # dir so it never needs the (unrefreshed) ldconfig cache to find libcuda.
        -e TRITON_LIBCUDA_PATH=/usr/lib/aarch64-linux-gnu
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
        -e CUDA_VISIBLE_DEVICES=0
        # Multi-node NCCL: disable the cuMem/VMM allocator (unstable on GB10
        # Grace-Blackwell) and surface init/transport diagnostics on next run.
        -e NCCL_CUMEM_ENABLE=0
        -e NCCL_DEBUG=INFO
        # GB10 has UNIFIED memory (GPU allocations + kernel page cache share the
        # same pool as host RAM). Two levers keep the ~94 GiB/node weight load
        # within the 121.63 GiB pool: (1) --object-store-memory=1073741824 (1GiB) on `ray start`
        # (below) caps the otherwise ~10 GB Ray plasma reservation, which is
        # unused in the PP path (weights load from disk, pipeline tensors go over
        # NCCL/GPU) and was the bulk of the head's non-torch overhead; (2) a small
        # /dev/shm (below). With those, steady + load-time usage stays well under
        # Ray's memory-monitor kill threshold, so we leave the monitor ENABLED
        # (fully disabling it let a node thrash into unresponsiveness under load).
        # 0.95 protects the node from a true runaway while tolerating the
        # reclaimable page-cache spike during the GGUF read.
        # NOTE: per-model overrides are possible via RAY_memory_usage_threshold
        # and RAY_memory_monitor_refresh_ms in the pool roster env_vars. A roster
        # value of RAY_memory_monitor_refresh_ms=0 disables the monitor entirely
        # (needed for large GGUF models where Lustre page cache pre-fills the pool).
        -e RAY_memory_usage_threshold="${RAY_memory_usage_threshold:-0.95}"
        # Default INFO: DEBUG makes gpu_model_runner emit 2 log records per
        # decode step per worker, serialized cross-node through Ray's log
        # forwarder — measurable per-token overhead at single-digit tok/s on
        # GB10. Override via pool env_vars VLLM_LOGGING_LEVEL=DEBUG only for
        # Ray-formation diagnostics.
        -e VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
    )
    # CRITICAL: only pass RAY_memory_monitor_refresh_ms when actually
    # overridden. `-e RAY_memory_monitor_refresh_ms=` (empty string, NOT
    # unset) makes Ray's native config parser SIGSEGV on `import ray` itself
    # (confirmed via reproduction 2026-07-20 on GB10 aarch64) — every downstream
    # `ray start --head`/`ray status` call then crashes silently (masked by the
    # `;`-joined shell sequence), so the GCS port never binds and the job hangs
    # until the outer TCP-probe timeout. Ray only accepts a real integer or no
    # env var at all — never an empty string.
    if [[ -n "${RAY_memory_monitor_refresh_ms:-}" ]]; then
        _mn_vllm_args+=( -e "RAY_memory_monitor_refresh_ms=${RAY_memory_monitor_refresh_ms}" )
    fi
    # Optional NCCL transport knobs (roster env_vars, forwarded only when set).
    # Added for GLM-5.2 on spark-double (job 2967): ncclCommInitRank died with
    # "unhandled system error" after NCCL detected bogus cross-node
    # "isAllCudaP2p 1" on the GB10 pair — NCCL_P2P_DISABLE=1 forces NET/Socket.
    #
    # MAX_JOBS caps ninja parallelism for on-the-fly kernel JIT. It MUST reach
    # the RAYLET environment, not just the driver: vLLM's RayWorkerWrapper
    # actors inherit the raylet's env, so setting it only on the serve process
    # leaves the remote rank compiling at nproc (20 on GB10) x ~3-4 GiB/process.
    # That burst exhausts the 119 GiB unified CPU+GPU pool and takes the node
    # (and the server) down mid-JIT. Because `_mn_vllm_args` is shared by BOTH
    # the head container (~L1622) and the worker container (~L1712, whose PID 1
    # is `ray start --block`), forwarding it here puts it on both raylets.
    # Required by the Laguna-M.1 NVFP4 dual-Spark TP2 recipe, whose NVFP4 MoE
    # kernels JIT for ~15 min on first start.
    # NCCL_IB_DISABLE (rccs 2026-11-06): the containers get no /dev/infiniband,
    # so a pair whose TCP fabric is firewalled runs NCCL over the mgmt NIC.
    for _mn_nccl_var in NCCL_P2P_DISABLE NCCL_SHM_DISABLE NCCL_SOCKET_IFNAME NCCL_NET NCCL_IB_DISABLE MAX_JOBS; do
        if [[ -n "${!_mn_nccl_var:-}" ]]; then
            _mn_vllm_args+=( -e "${_mn_nccl_var}=${!_mn_nccl_var}" )
        fi
    done
    # GCS-connectivity tolerance (roster env_vars can override the defaults).
    # ROOT CAUSE (jobs 2941-2944 laguna, 2946 hy3-nvfp4, 2026-07-24): during
    # multi-node weight load BOTH ranks stream 56-85 GB of shards from the
    # NFS-shared home over the SAME network path that carries Ray's GCS gRPC
    # traffic. The link saturates, the worker raylet loses its GCS channel, and
    # after Ray's default 60 s reconnect deadline
    # (gcs_rpc_server_reconnect_timeout_s) it SELF-TERMINATES: "Failed to
    # connect to GCS within 60 seconds ... The program will terminate"
    # (raylet.out, job 2946). `ray start --block` then SIGTERMs the remaining
    # components, so the GCS ledger records the node dying with
    # EXPECTED_TERMINATION "received SIGTERM" on the observed ~60-80 s cadence.
    # NOT model-specific (control job 2946, different model/image, failed
    # identically) and NOT memory (OOMKilled=false, monitor disabled, cap had
    # no effect). Defaults below let both sides ride out a multi-minute I/O
    # storm instead of collapsing the cluster:
    #   - reconnect deadline 60 s -> 600 s (covers the whole weight load)
    #   - GCS->raylet health check: period 3 s/timeout 10 s/5 fails (~35 s to
    #     drain) -> period 10 s/timeout 60 s/10 fails (~10 min tolerance).
    # Always real integers (never empty strings — see SIGSEGV note above).
    _mn_vllm_args+=(
        -e RAY_gcs_rpc_server_reconnect_timeout_s="${RAY_gcs_rpc_server_reconnect_timeout_s:-600}"
        -e RAY_health_check_initial_delay_ms="${RAY_health_check_initial_delay_ms:-30000}"
        -e RAY_health_check_period_ms="${RAY_health_check_period_ms:-10000}"
        -e RAY_health_check_timeout_ms="${RAY_health_check_timeout_ms:-60000}"
        -e RAY_health_check_failure_threshold="${RAY_health_check_failure_threshold:-10}"
    )
    # OPTIONAL cgroup memory cap for the head + worker Ray containers. On GB10
    # UNIFIED memory the weight-load page-cache spike (56.6 GiB FP8 shards read
    # from the bind-mounted HF cache) fills the shared 121 GiB pool. Without a
    # cap the node either trips Ray's memory monitor (SIGTERM node) or, with the
    # monitor disabled (RAY_memory_monitor_refresh_ms=0), thrashes into
    # unresponsiveness so the GCS health-check drains it — BOTH surface as the
    # worker node dying with EXPECTED_TERMINATION "received SIGTERM" ~80s in,
    # mid-load (confirmed job 2941/2943). The upstream recipe prevents this by
    # running each raylet as a systemd --user service with `-p MemoryMax=110G
    # -p MemorySwapMax=0`, which FORCES page-cache reclaim under the cap instead
    # of thrashing. Rootless podman on these nodes has the cgroup-v2 `memory`
    # controller delegated (verified `cgroup.controllers` = cpu memory pids), so
    # `--memory=<cap> --memory-swap=<cap>` (equal → swap disabled, matching
    # MemorySwapMax=0) reproduces that behaviour per container. Opt-in via the
    # roster env `RIVAULT_MN_MEMORY_CAP` (e.g. "110g"); unset → no cap (preserves
    # existing behaviour for other multi-node endpoints / non-GB10 nodes).
    # Rootless runc without cgroup delegation (rccs-cloud GB10, podman 4.9.3)
    # refuses ANY container limit ("rootless needs no limits + no cgrouppath";
    # 2026-11-03, jobs 454924/454939): a cap there kills the Ray worker, so it
    # is skipped with a note instead. crun sites (bdrt) keep it.
    if [[ -n "${RIVAULT_MN_MEMORY_CAP:-}" && "${RIVAULT_PARTITION_OCI_RUNTIME:-}" == "runc" ]]; then
        echo "[rivault] multi-node: RIVAULT_MN_MEMORY_CAP=${RIVAULT_MN_MEMORY_CAP} ignored on a runc partition (rootless runc cannot apply container limits)" >&2
    elif [[ -n "${RIVAULT_MN_MEMORY_CAP:-}" ]]; then
        _mn_vllm_args+=( --memory="${RIVAULT_MN_MEMORY_CAP}" --memory-swap="${RIVAULT_MN_MEMORY_CAP}" )
    fi
    if [[ "${_mn_tok_host}" != "/dev/null" ]]; then
        _mn_vllm_args+=( -v "${_mn_tok_host}:${_mn_tok_ctr}:ro" )
    fi
    # Optional roster-supplied vLLM source patch: bind-mount a patched copy of
    # vllm's laguna_dflash.py over the in-image module on head AND workers.
    # Needed for vLLM 0.25.1 + W4A16 compressed-tensors DFlash drafts:
    # CompressedTensorsConfig lacks get_cache_scale() (an FP8-only API), so the
    # unguarded call in DFlashLagunaModel.load_weights raises AttributeError on
    # the worker rank. The patched file lives on the shared home so ONE copy
    # serves every node; containers are recreated from the image each launch,
    # so an in-container edit would not survive a restart.
    if [[ -n "${VLLM_PATCH_LAGUNA_DFLASH:-}" ]]; then
        _mn_vllm_args+=( -v "${VLLM_PATCH_LAGUNA_DFLASH}:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/laguna_dflash.py:ro" )
    fi
    # Generalized operator-declared patches (M6): each entry of
    #   VLLM_PATCHES="src:target:sha256 [src2:target2:sha256...]"
    # is sha-verified on the CONTROL node (fail-closed) and then read-only
    # bind-mounted into the runtime container(s), replacing in-image modules.
    # Sources must live on the shared, pre-staged fs (validated by the recipe
    # loader + path policy; provenance is logged per mount below).
    if ((${#_VLLM_PATCH_MOUNTS[@]})); then
        # Resolved (and sha-verified) earlier by _apply_vllm_patches near the
        # top of the script — shared between this MN branch and the single-node
        # compose lane.
        _mn_vllm_args+=( "${_VLLM_PATCH_MOUNTS[@]}" )
    fi
    if [[ -n "${_mn_s3host}" ]]; then
        _mn_vllm_args+=( --add-host "${_mn_s3host}:${_mn_priv}.${_mn_nginxout}" )
    fi
    # GB10 pre-start reclaim (gb10_reclaim.py; rccs job 458139, 2026-11-05):
    # CUDA counts reclaimable Lustre cache as used (59.4 of 121.6 GiB free on
    # an idle ng-dgx-m node), so vLLM's --gpu-memory-utilization check refuses
    # the rank. A short CUDA allocation reclaims it (102.7 GiB free after).
    # Opt-in per roster entry; runs just before `vllm serve` (head) and
    # `ray start` (worker), and never blocks the launch.
    _mn_reclaim=""
    if [[ -n "${RIVAULT_MN_PRESTART_RECLAIM_GIB:-}" ]]; then
        _mn_vllm_args+=(
            -v "${SCRIPT_DIR}/gb10_reclaim.py:/opt/rivault/gb10_reclaim.py:ro"
            -e "RIVAULT_MN_PRESTART_RECLAIM_GIB=${RIVAULT_MN_PRESTART_RECLAIM_GIB}"
        )
        _mn_reclaim="{ python3 /opt/rivault/gb10_reclaim.py || true; } && "
    fi

    # Start the Ray head AND the co-located vLLM driver in one container.
    # Sequence inside the container: install Ray → start Ray head (daemonized,
    # no --block) → wait for every GPU (head + workers) to register → exec
    # `vllm serve` as a Ray driver on the local node.
    # Functionized so the monitor loop can rerun the exact same launch when the
    # engine wedges mid-job (`podman start` is NOT usable: rootless bind-mount
    # mountpoint leftovers make start fail with "directory not empty", so the
    # wedge recovery path is rm + recreate — same command as the initial one).
    _launch_engine_mn() {
        echo "[rivault] Starting Ray head + co-located vLLM on ${HEAD_NODE} (${HEAD_IP})..."
        podman rm -f rivault-vllm-mn >/dev/null 2>&1 || true
        # --security-opt seccomp=unconfined: the default podman seccomp profile
        # blocks a syscall Ray's native _raylet.so extension needs during module
        # init on GB10 (Grace aarch64) — without this, even `python3 -c "import ray"`
        # segfaults (SIGSEGV/exit 139), so `ray start --head` silently never binds
        # its GCS port (confirmed via reproduction 2026-07-20).
        podman run -d --name rivault-vllm-mn --network host --shm-size=4g \
            --security-opt seccomp=unconfined \
            --entrypoint /bin/sh \
            -e "LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu" \
            -e "TRITON_LIBCUDA_PATH=/usr/lib/aarch64-linux-gnu" \
            --env-file "./env.${uuid}" \
            "${_mn_vllm_args[@]}" \
            "${VLLM_IMAGE}" \
            -c 'export PATH=/usr/local/bin:$PATH; python3 -m pip install -q --no-index --find-links /root/.cache/huggingface/ray_aarch64_env/wheels ray 2>&1 | grep -v "^$\|already\|Requirement" || python3 -m pip install -q ray; ray start --head --node-ip-address="'"${HEAD_IP}"'" --port="'"${RAY_PORT}"'" --num-gpus="'"${_gpus_per_node}"'" --object-store-memory=1073741824 --include-dashboard=false; echo "[vllm-head] Ray head started; waiting for '"${_want_gpus}"' GPUs..."; i=0; while [ $i -lt 120 ]; do g=$(ray status 2>/dev/null | grep -oE "[0-9.]+/[0-9.]+ GPU" | head -1 | sed "s@.*/@@; s@ GPU@@; s@[.].*@@"); [ "${g:-0}" = "'"${_want_gpus}"'" ] && break; sleep 5; i=$((i+1)); done; echo "[vllm-head] GPUs=${g:-0}; launching vLLM"; '"${_mn_reclaim}"'exec vllm serve "$VLLM_MODEL_REF" $VLLM_EXTRA_ARGS ${VLLM_SPECULATIVE_CONFIG:+--speculative-config "$VLLM_SPECULATIVE_CONFIG"} --served-model-name "$VLLM_SERVED_MODEL_NAME" --api-key "$VLLM_API_KEY" -tp "$VLLM_TP" -pp "$VLLM_PP" --distributed-executor-backend ray --host 0.0.0.0 --port 8000 --max-model-len "${VLLM_MAX_MODEL_LEN:-4096}" --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL:-0.95}" ${VLLM_LANGUAGE_MODEL_ONLY:+--language-model-only} ${VLLM_KV_CACHE_MEMORY_BYTES:+--kv-cache-memory-bytes "$VLLM_KV_CACHE_MEMORY_BYTES"} ${VLLM_MAX_NUM_SEQS:+--max-num-seqs "$VLLM_MAX_NUM_SEQS"} ${VLLM_MAX_NUM_BATCHED_TOKENS:+--max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS"} ${VLLM_ENFORCE_EAGER:+--enforce-eager} --enable-auto-tool-choice --tool-call-parser "${VLLM_TOOL_CALL_PARSER:-hermes}" ${VLLM_REASONING_PARSER:+--reasoning-parser "$VLLM_REASONING_PARSER"}'
    }
    if ! _launch_engine_mn; then
        echo "[rivault] FATAL: failed to launch Ray head + vLLM container"
        exit 1
    fi
    RAY_HEAD_PID=""

    # Wait for the Ray head GCS to accept connections. Use a host-side TCP probe
    # (Ray is not baked into the image, so spinning an ephemeral container per
    # poll would reinstall Ray each time). The head container runs
    # `pip install ray` before `ray start`; installing ray + its deps (grpcio,
    # etc.) inside the egress-restricted container can take a couple of minutes
    # on a cold cache before the GCS port binds. Allow up to 600s (300 x 2s) so
    # a slow cold install cannot race the probe. NOTE: if `ray start --head`
    # itself fails (e.g. a bad `--num-gpus` value), GCS never binds and this
    # probe will exhaust the full window before FATAL — check the head
    # container's own logs for the `ray start` error in that case.
    # For multi-node allocations with large models (e.g. Step 148B), the Ray
    # worker registration itself takes longer, so extend to 1200s (600 x 2s).
    _ray_max_attempts=300
    _mn_node_count="${SLURM_JOB_NUM_NODES:-1}"
    if [[ "${_mn_node_count}" -ge 2 ]]; then
        _ray_max_attempts=600  # multi-node: up to 20 min for all workers to register
    fi
    _ray_ready=0
    for _ in $(seq 1 "${_ray_max_attempts}"); do
        if (exec 3<>"/dev/tcp/${HEAD_IP}/${RAY_PORT}") 2>/dev/null; then
            exec 3>&- 3<&- 2>/dev/null || true
            _ray_ready=1
            break
        fi
        sleep 2
    done
    if [[ "${_ray_ready}" -ne 1 ]]; then
        echo "[rivault] FATAL: Ray head did not become ready at ${RAY_ADDRESS} (tried ${_ray_max_attempts}x2s)" >&2
        exit 1
    fi

    # Worker launch mode (2026-11-03). `detached` (crun sites, bdrt): a short
    # step starts the container with -d and short steps poll it; the node's
    # user systemd adopts the container's pause process and conmon, and a
    # cluster step-killer there ends every step after ~60 s (2026-07-25).
    # `step` (runc sites, rccs-cloud): no user systemd session, so a detached
    # container's pause process dies with its short step (job 454955:
    # "invalid internal status"), but no step-killer either (probe job
    # 455210: an 11-min step survived and short steps saw its container). One
    # long-lived step per worker node then prepares the venue, resets the
    # pause process and runs the worker in the foreground for the job's life.
    # RIVAULT_MN_WORKER_MODE overrides; the default follows the OCI runtime.
    _mn_worker_mode="${RIVAULT_MN_WORKER_MODE:-}"
    if [[ -z "${_mn_worker_mode}" ]]; then
        _mn_worker_mode=detached
        [[ "${RIVAULT_PARTITION_OCI_RUNTIME:-}" == "runc" ]] && _mn_worker_mode=step
    fi
    echo "[rivault] Multi-node worker launch mode: ${_mn_worker_mode}"
    # The worker container's shell command (the NVML self-check, then Ray).
    _mn_worker_sh="export PATH=/usr/local/bin:\$PATH; python3 -m pip install -q --no-index --find-links /root/.cache/huggingface/ray_aarch64_env/wheels ray 2>/dev/null || python3 -m pip install -q ray; python3 -c 'import pynvml; pynvml.nvmlInit(); assert pynvml.nvmlDeviceGetCount() > 0' && ${_mn_reclaim}exec ray start --address='${RAY_ADDRESS}' --num-gpus='${_gpus_per_node}' --object-store-memory=1073741824 --block"

    # Start Ray workers on the remaining nodes (one task per node).
    for ((i=1; i<${#RAY_NODES[@]}; i++)); do
        wnode="${RAY_NODES[$i]}"
        echo "[rivault] Starting Ray worker on ${wnode}..."
        # Launch each worker inside a backgrounded retry subshell. `ray start
        # --block` runs for the life of the job; if the worker container exits
        # (e.g. a transient rootless-podman / GPU-access glitch on the node),
        # the loop relaunches it. This makes the cluster resilient to an
        # intermittent failure where a freshly-started worker container came up
        # WITHOUT working GPU access, so its RayWorkerWrapper actor saw
        # nvmlDeviceGetCount()==0 and raised
        #   "current platform  does not support ray".
        (
            # The head exported CONTAINERS_STORAGE_CONF / CONTAINERS_CONF pointing
            # at $XDG_RUNTIME_DIR/rivault-<job>/containers, and srun propagates the
            # whole job env to every worker step — but those conf files only
            # exist on the node where rivault_venue_prepare ran (the head). On the
            # worker node the very first podman call then dies with
            #   "stat /run/user/<uid>/rivault-<job>/containers/storage.conf: no such file or directory"
            # (bdrt job 4521, 2026-09-08). Recreate the SAME job-private conf
            # node-locally before any podman invocation. runroot follows
            # XDG_RUNTIME_DIR, so the worker uses its own node-local run dir;
            # runroot adoption is a no-op while any container runs on the node.
            if [[ "${_mn_worker_mode}" != "step" ]]; then
                srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap bash -c \
                    "source '${SCRIPT_DIR}/venue.sh' && rivault_venue_prepare '${SLURM_JOB_ID:-${uuid}}' '${RIVAULT_CGROUP_MANAGER:-cgroupfs}'" \
                    >/dev/null 2>&1 \
                    || echo "[rivault] WARN: worker venue prepare failed on ${wnode}; podman will use inherited paths" >&2
            fi
            for _wattempt in 1 2 3 4 5; do
              if [[ "${_mn_worker_mode}" == "step" ]]; then
                # One long-lived step owns the pause process and the worker
                # container; it returns when the worker exits, then the
                # post-mortem below runs and the loop relaunches it.
                _wcmd="$(printf '%q ' podman run --name rivault-ray-worker --replace --network host --shm-size=4g \
                    --security-opt seccomp=unconfined --entrypoint /bin/sh \
                    -e "LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu" \
                    -e "TRITON_LIBCUDA_PATH=/usr/lib/aarch64-linux-gnu" \
                    "${_mn_vllm_args[@]}" "${VLLM_IMAGE}" -c "${_mn_worker_sh}")"
                srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap bash -c \
                    "source '${SCRIPT_DIR}/venue.sh' && rivault_venue_prepare '${SLURM_JOB_ID:-${uuid}}' '${RIVAULT_CGROUP_MANAGER:-cgroupfs}' >/dev/null 2>&1; podman system migrate >/dev/null 2>&1; exec ${_wcmd}" \
                    || true
              else
                # Reset any stale rootless-podman pause process on the worker
                # node. A leftover pause process from a previous job makes every
                # podman invocation fail with: "invalid internal status, try
                # resetting the pause process with podman system migrate".
                srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap \
                    podman system migrate >/dev/null 2>&1 || true
                # Give the worker container the SAME GPU/CUDA/model access as the
                # head (`_mn_vllm_args`): vLLM's RayWorkerWrapper actors spawn
                # inside this container and need the nvidia-caps devices + CUDA
                # libs + the model mounted at the SAME container path as the head
                # for pipeline-stage weight loading. The NVML self-check before
                # `ray start` asserts the container can actually see the GPU:
                # `ray start --num-gpus` otherwise advertises a phantom GPU to
                # the head even when the container has no device access, which
                # passes the head GPU gate but crashes the vLLM worker later.
                #
                # DETACHED launch (-d) instead of a foreground `ray start
                # --block` step. REASON (2026-07-25, jobs 2941-2961 + bare
                # probe job 2962): something on this cluster signals SIGTERM to
                # every *running srun step* of this user's jobs on a ~60s
                # cadence (steps die at exact minute boundaries: "STEP ...
                # CANCELLED", `scancel --signal=TERM`-style: batch shells and
                # detached containers survive, only steps die). Confirmed NOT
                # ours: a minimal non-UMRS sleeper job's step was killed the
                # same way while its batch shell survived. A foreground worker
                # step therefore can never live longer than ~60s — the raylet
                # (container PID 1) got the TERM and Ray recorded the node
                # dying with EXPECTED_TERMINATION "received SIGTERM" mid
                # weight-load. Detaching moves the container under the node's
                # user systemd manager (libpod-conmon-*.scope — outside the
                # step cgroup), so it survives the step's death; we then watch
                # it with short-lived polling steps that the step-killer cannot
                # meaningfully disrupt (a killed poll is just retried).
                srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap \
                    podman run -d --name rivault-ray-worker --replace --network host --shm-size=4g \
                        --security-opt seccomp=unconfined \
                        --entrypoint /bin/sh \
                        -e "LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu" \
                        -e "TRITON_LIBCUDA_PATH=/usr/lib/aarch64-linux-gnu" \
                        "${_mn_vllm_args[@]}" \
                        "${VLLM_IMAGE}" \
                        -c "export PATH=/usr/local/bin:\$PATH; python3 -m pip install -q --no-index --find-links /root/.cache/huggingface/ray_aarch64_env/wheels ray 2>/dev/null || python3 -m pip install -q ray; python3 -c 'import pynvml; pynvml.nvmlInit(); assert pynvml.nvmlDeviceGetCount() > 0' && ${_mn_reclaim}exec ray start --address='${RAY_ADDRESS}' --num-gpus='${_gpus_per_node}' --object-store-memory=1073741824 --block"
                # Watch the detached container with short polling steps. Only
                # relaunch when it has verifiably exited; transient poll
                # failures (srun step killed by the cluster's step-killer, ssh
                # blips) are tolerated up to 3 consecutive misses.
                _wfails=0
                while :; do
                    sleep 20
                    _wstate="$(srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap \
                        podman inspect rivault-ray-worker --format '{{.State.Status}}' 2>/dev/null | tr -d '[:space:]')"
                    if [[ "${_wstate}" == "running" ]]; then
                        _wfails=0
                        continue
                    fi
                    if [[ "${_wstate}" == "exited" || "${_wstate}" == "stopped" ]]; then
                        break
                    fi
                    _wfails=$(( _wfails + 1 ))
                    if [[ ${_wfails} -ge 3 ]]; then
                        break
                    fi
                done
              fi
                # POST-MORTEM before --replace destroys the evidence: the dying
                # container's exit state, its last log lines, and the user
                # journal (who sent the SIGTERM — conmon/systemd scope teardown
                # shows up here). Needed because jobs 2941-2955 all lost the
                # original worker logs to the relaunch (2026-07-25).
                srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap bash -c \
                    'podman inspect rivault-ray-worker --format "exit={{.State.ExitCode}} oom={{.State.OOMKilled}} err={{.State.Error}} started={{.State.StartedAt}} finished={{.State.FinishedAt}}" 2>&1; echo "--- last container log lines ---"; podman logs --tail 40 rivault-ray-worker 2>&1 | tail -40; echo "--- user journal tail ---"; journalctl --user -n 40 --no-pager 2>&1 | tail -40' \
                    2>&1 | sed "s/^/[rivault][worker-postmortem:${wnode}] /" || true
                echo "[rivault] Ray worker on ${wnode} exited (attempt ${_wattempt}/5); relaunching in 5s..." >&2
                sleep 5
            done
            echo "[rivault] FATAL: Ray worker on ${wnode} failed to stay up after 5 attempts" >&2
        ) &
        WORKER_PIDS+=($!)
    done

    # Wait until Ray reports every GPU across the cluster (gpus_per_node × nodes).
    # Use `ray status` (a lightweight GCS query) rather than ray.init(), which
    # spins a full Ray driver + plasma store and can hang when /dev/shm is
    # small. The whole probe container is wrapped in a hard `timeout` so the
    # gate can never block the job indefinitely; if the count can't be
    # confirmed we warn and proceed (the co-located vLLM driver waits for the
    # GPUs itself and re-validates on ray.init).
    _have_gpus="$(timeout 200 podman run --rm --network host --shm-size=4g --security-opt seccomp=unconfined --entrypoint /bin/sh \
        "${VLLM_IMAGE}" -c "export PATH=/usr/local/bin:\$PATH; python3 -m pip install -q --no-index --find-links /root/.cache/huggingface/ray_aarch64_env/wheels ray 2>/dev/null || python3 -m pip install -q ray; i=0; while [ \$i -lt 30 ]; do g=\$(ray status --address='${RAY_ADDRESS}' 2>/dev/null | grep -oE '[0-9.]+/[0-9.]+ GPU' | head -1 | sed 's@.*/@@; s@ GPU@@; s@[.].*@@'); if [ \"\${g:-0}\" = \"${_want_gpus}\" ]; then echo \$g; break; fi; sleep 5; i=\$((i+1)); done; echo \${g:-0}" \
        2>/dev/null | tail -1)"
    _have_gpus="${_have_gpus:-0}"
    echo "[rivault] Ray cluster ready: ${_have_gpus}/${_want_gpus} GPUs"
    if [[ "${_have_gpus}" != "${_want_gpus}" ]]; then
        echo "[rivault] WARNING: Ray reported ${_have_gpus}/${_want_gpus} GPUs; gathering Ray cluster diagnostics before proceeding..."
        echo "[rivault] --- ray status (full) ---"
        timeout 60 podman exec rivault-vllm-mn ray status 2>&1 | sed 's@^@[rivault][ray-status] @' || true
        echo "[rivault] --- worker Ray container logs ---"
        for ((i=1; i<${#RAY_NODES[@]}; i++)); do
            wnode="${RAY_NODES[$i]}"
            echo "[rivault] worker ${wnode} rivault-ray-worker logs:"
            timeout 60 srun --nodes=1 --ntasks=1 --nodelist="${wnode}" --overlap \
                podman logs --tail 40 rivault-ray-worker 2>&1 | sed "s@^@[rivault][worker:${wnode}] @" || true
        done
        echo "[rivault] --- end diagnostics; proceeding — the co-located vLLM driver waits for GPUs itself. ---"
    fi

    # Confirm the head + vLLM container is still alive (it should be either
    # waiting for GPUs or already loading the model).
    sleep 3
    if ! podman ps --filter name=rivault-vllm-mn --format '{{.Names}}' 2>/dev/null | grep -q rivault-vllm-mn; then
        echo "[rivault] FATAL: Ray head + vLLM container exited immediately"
        podman logs --tail 60 rivault-vllm-mn 2>&1 | sed 's/^/[rivault]   /' || true
        exit 1
    fi
    echo "[rivault] Ray head + co-located vLLM container is running (model loading in background)."

    # Drop the bridged 'vllm' compose profile and repoint LiteLLM at the head IP.
    # Also drop 'vision-bentoml': a multi-node pipeline-parallel LLM consumes
    # every GPU across all allocated nodes (TP×PP == total GPUs), leaving none
    # for the BentoML vision service, so it cannot run in this topology.
    RIVAULT_PROFILES="$(echo "${RIVAULT_PROFILES}" | tr ' ' '\n' | grep -vxE 'vllm|vision-bentoml' | tr '\n' ' ')"
    echo "[rivault] Multi-node: dropped 'vllm' and 'vision-bentoml' profiles (GPUs fully used by PP LLM)."
    _profile_flags=""
    for _p in ${RIVAULT_PROFILES}; do
        _profile_flags="${_profile_flags} --profile ${_p}"
    done
    sed -i "s@http://vllm:8000/v1@http://${HEAD_IP}:8000/v1@g" "./litellm_fs/config.yaml.${uuid}" \
        || echo "[rivault] WARNING: failed to repoint LiteLLM api_base to head IP"
    echo "[rivault] LiteLLM repointed to co-located vLLM at http://${HEAD_IP}:8000/v1"
fi

if ! run_litellm_db_sql_migrations; then
    exit 1
fi

if ! _rivault_compose_up podman-compose --project-name "${RIVAULT_COMPOSE_PROJECT}" --in-pod false \
         --env-file "./env.${uuid}" \
         --file "./serve-model.yaml" ${GPUoverride[@]} ${DbOverride[@]} \
         ${_profile_flags} \
         up \
	       --remove-orphans --detach; then
	echo "[rivault] ERROR: failed to start rivault compose stack"
	exit 1
fi

if ! _rivault_compose_up podman-compose --project-name "${RIVAULT_EXIT_PROJECT}" --in-pod false \
         --env-file "./env.${uuid}" \
         --file "./userdata-access.yaml" \
         --profile harness \
         up \
	       --remove-orphans --detach; then
	echo "[rivault] ERROR: failed to start exit compose stack"
	exit 1
fi

# ─── Vision service readiness gate ──────────────────────────────────────────
# If vision-bentoml profile is active, wait for BentoML to actually be ready
# (port 3000 bound AND /readyz returning 200) before declaring the stack up.
# This catches cases where the container starts but the service fails to load.
if echo "${RIVAULT_PROFILES}" | grep -q "vision-bentoml"; then
    _BENTOML_IP="${PRIV_IP1TO3:-10.0.0}.${BENTOML_VISION_IP4:-35}"
    _VISION_READY=0
    _VISION_READY_URL=""
    _VISION_TIMEOUT=${RIVAULT_VISION_READY_TIMEOUT:-180}  # 3 min default
    _VISION_ELAPSED=0
    _VISION_READY_URLS=(
        "http://127.0.0.1:${BENTOML_VISION_DOCKER_PORT:-3001}/readyz"
        "http://127.0.0.1:${NGINX_LITELLM_DOCKER_PORT:-8001}/vision/readyz"
        "http://${_BENTOML_IP}:3000/readyz"
    )
    echo "[rivault] Waiting for BentoML vision service readiness (timeout=${_VISION_TIMEOUT}s)..."
    echo "[rivault] Readiness candidates: ${_VISION_READY_URLS[*]}"
    while [ "$_VISION_ELAPSED" -lt "$_VISION_TIMEOUT" ]; do
        # Check if container is still running
        if ! podman ps --filter "name=bentoml-vision" --format '{{.Names}}' 2>/dev/null | grep -q bentoml-vision; then
            echo "[rivault] WARNING: bentoml-vision container is not running. Checking restart..."
            sleep 5
            _VISION_ELAPSED=$(( _VISION_ELAPSED + 5 ))
            continue
        fi
        # Probe readiness endpoints through the published direct proxy first.
        # Some rootless podman setups do not route the host cleanly to the
        # private container IP, while the host-published 3001/8001 paths are
        # already what the launcher and clients use.
        for _url in "${_VISION_READY_URLS[@]}"; do
            if curl -fsS --connect-timeout 2 --max-time 5 -o /dev/null "${_url}" 2>/dev/null; then
                _VISION_READY=1
                _VISION_READY_URL="${_url}"
                break
            fi
        done
        if [ "$_VISION_READY" -eq 1 ]; then
            break
        fi
        sleep 5
        _VISION_ELAPSED=$(( _VISION_ELAPSED + 5 ))
    done
    if [ "$_VISION_READY" -eq 1 ]; then
        echo "[rivault] BentoML vision service is READY via ${_VISION_READY_URL} (took ~${_VISION_ELAPSED}s)"
    else
        echo "[rivault] ERROR: BentoML vision service did NOT become ready within ${_VISION_TIMEOUT}s"
        echo "[rivault]        Checked endpoints: ${_VISION_READY_URLS[*]}"
        echo "[rivault]        Container logs (last 50 lines):"
        podman logs --tail 50 rivault_bentoml-vision_1 2>&1 | sed 's/^/[rivault]          /' || true
        # R-5 (Phase 2k): fail the Slurm job rather than letting the registry
        # advertise a half-up stack. The cleanup trap will tear down the
        # compose stack; UMRS durable retry will create a new attempt.
        if [[ "${RIVAULT_VISION_STRICT:-1}" == "1" ]]; then
            echo "[rivault]        RIVAULT_VISION_STRICT=1 → exiting non-zero so UMRS retries cleanly."
            exit 2
        else
            echo "[rivault]        RIVAULT_VISION_STRICT=0 → continuing; vision routes will return 503."
        fi
    fi
fi

# Keep job alive while containers are running; exit on idle timeout (safety net).
# Slurm cancellation or an explicit signal should now run the cleanup trap
# above so the compose stack is torn down promptly.

# Publish endpoint location for the front's reconciler (2026-08-12 P1 fix):
# the historical deployed wrapper variant wrote rivault-job-<slurmjob>.info on
# the shared jobs dir; the canonical wrapper lost that writer — the front
# reads this file to learn node:port:model-path and marks the endpoint
# `starting -> ready`. Without it, provisions stall forever at `provisioning`.
RIVAULT_JOB_TIMEOUT=${RIVAULT_JOB_TIMEOUT:-0}     # 0 = infinite; override via sbatch --export
INTERVAL=${RIVAULT_JOB_POLL_INTERVAL:-5}
ELAPSED=0
_JOB_INFO_DIR_EFF="${JOB_INFO_DIR:-${RIVAULT_WRAPPER_DIR}/jobs}"
if [[ -n "${SLURM_JOB_ID:-}" && -n "${_JOB_INFO_DIR_EFF}" && -d "${_JOB_INFO_DIR_EFF}" ]]; then
    {
        echo "RIVAULT_STATUS=running"
        echo "RIVAULT_NODE=$(hostname -f 2>/dev/null || hostname)"
        # The port the front calls: a vision job serves on its own port, not
        # on that of the LiteLLM proxy beside it.
        echo "RIVAULT_LITELLM_PORT=${RIVAULT_SERVICE_PORT:-${NGINX_LITELLM_DOCKER_PORT}}"
        echo "RIVAULT_VLLM_PORT=8000"
        echo "RIVAULT_MODEL_PATH=${VLLM_HOST_MODEL_PATH:-${VLLM_MODEL_PATH:-}}"
        # WP-12 venue leg: first-ready emission at VENUE time (never by the control
        # plane — its timestamp must be the wrapper's, so the span end-stamp is the
        # venue's own first-ready wall-clock, not a server's observed flip).
        # G-P1-4 fine class note: this wrapper has no health-wait between its
        # compose-up return and this write — venue-side stack_up == first_ready
        # here, so no second venue stamp exists without inventing meaning; the
        # stack_up → READY delta is instead a CONTROL-plane window owned by the
        # provision poll loop (attributed on the gateway/span, not here).
        echo "RIVAULT_FIRST_READY_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } > "${_JOB_INFO_DIR_EFF}/rivault-job-${SLURM_JOB_ID}.info.tmp" \
        && mv "${_JOB_INFO_DIR_EFF}/rivault-job-${SLURM_JOB_ID}.info.tmp" \
             "${_JOB_INFO_DIR_EFF}/rivault-job-${SLURM_JOB_ID}.info" \
        && echo "[rivault] Published endpoint info file for job ${SLURM_JOB_ID}"
fi
echo "[rivault] Stack is up. Monitoring containers (timeout=${RIVAULT_JOB_TIMEOUT}s, infinite=${RIVAULT_JOB_TIMEOUT==0})..."
# Engine-death respawn (wedge-class recovery):
# The engine container (multi-node head: rivault-vllm-mn; single-node: rivault-<jid>_vllm_1)
# can exit cleanly (exit 0) on EngineDeadError-style RPC timeouts in vLLM
# while litellm/nginx/postgres stay alive. Without a respawn the whole
# registration ends up zombie-red until an operator reprovisions (12-20 min).
# Monitor level: detect the engine stopped, then rm + recreate it via the same
# launch path as the initial bring-up (`podman start` does not work here —
# rootless bind-mount mountpoint leftovers fail with "directory not empty"),
# bounded to RIVAULT_ENGINE_RESPAWN_MAX so a persistently fatal engine doesn't
# restart-storm. Exit 125 when the budget is exhausted so the durable retry
# layer retakes a fresh allocation.
RIVAULT_ENGINE_RESPAWN_MAX=${RIVAULT_ENGINE_RESPAWN_MAX:-3}
RIVAULT_ENGINE_RESPAWN_SLEEP_SEC=${RIVAULT_ENGINE_RESPAWN_SLEEP_SEC:-30}
_ENGINE_RESPAWNS=0

# ADR-048 per-JOB budget ledger (2026-09-17): claim file keyed to
# ${UMRS_DURABLE_JOB_ID:-${SLURM_JOB_ID}} — the job lineage, never one attempt.
# Falls back to the legacy env counter only when flock/python3 are absent
# (named warn; respawn stays perfectly bounded by _ENGINE_RESPAWNS then).
_RIV_BUDGET_LIB="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")" 2>/dev/null \
    || printf '%s' "${BASH_SOURCE[0]}")" && pwd)/attempt_budget.sh"
_BUDGET_JOB_ID="${UMRS_DURABLE_JOB_ID:-${SLURM_JOB_ID:-unknown-job}}"
_BUDGET_VIA_LIB=false
if [[ -f "$_RIV_BUDGET_LIB" ]] && command -v flock >/dev/null 2>&1 \
    && command -v python3 >/dev/null 2>&1; then
    # shellcheck disable=SC1090
    source "$_RIV_BUDGET_LIB"
    budget_init "$_BUDGET_JOB_ID"
    budget_reap_lineage "$_BUDGET_JOB_ID"
    _BUDGET_VIA_LIB=true
    echo "[rivault] budget: per-job ledger on ${_BUDGET_JOB_ID} " \
        "($(budget_used_read "$_BUDGET_JOB_ID")/$(budget_total_read "$_BUDGET_JOB_ID") used)"
else
    echo "[rivault] budget: attempt attempt ledger env-only mode" \
        "(attempt_budget.sh missing, or flock/python3 absent; RIVAULT_ENGINE_RESPAWN_MAX=${RIVAULT_ENGINE_RESPAWN_MAX})"
fi
# Essential-sidecar health (2026-10-23, bdrt 8218/8219: LiteLLM exited at start,
# vLLM stayed up, nginx answered 502 for 30 h and the job never failed).
# LiteLLM and the nginx front are watched like the engine and respawned from
# the same per-job budget; see stack_health.sh for the two signals.
_RIV_HEALTH_LIB="$(dirname "$_RIV_BUDGET_LIB")/stack_health.sh"
_STACK_HEALTH=false
# The front is probed about once a minute, not every tick (review F1: every
# 5 s was 17,280 requests a day, each one counted by MAX_REQUESTS_BEFORE_RESTART).
export RIVAULT_FRONT_PROBE_EVERY_TICKS="${RIVAULT_FRONT_PROBE_EVERY_TICKS:-$(( INTERVAL > 0 ? (60 + INTERVAL - 1) / INTERVAL : 12 ))}"
if [[ -f "$_RIV_HEALTH_LIB" ]]; then
    # shellcheck disable=SC1090
    source "$_RIV_HEALTH_LIB"
    stack_health_init
    _STACK_HEALTH=true
    echo "[rivault] stack health: watching ${RIVAULT_ESSENTIAL_SIDECARS:-litellm nginx}" \
        "and the front on 127.0.0.1:${NGINX_LITELLM_DOCKER_PORT:-}${RIVAULT_FRONT_PROBE_PATH:-/health/liveliness}" \
        "every ${RIVAULT_FRONT_PROBE_EVERY_TICKS} ticks"
else
    echo "[rivault] stack health: WARNING ${_RIV_HEALTH_LIB} missing; only the engine is watched"
fi
RIVAULT_SIDECAR_RESPAWN_SLEEP_SEC=${RIVAULT_SIDECAR_RESPAWN_SLEEP_SEC:-5}
# Claim one respawn from the per-job budget (engine and sidecars share it), or
# mark the budget exhausted and exit 125 so the stack is torn down and the GPU
# released. $1 names what is being respawned, for the log.
_respawn_claim_or_exit() {
    local what="$1"
    if [ "$_BUDGET_VIA_LIB" = true ]; then
        if budget_claim_job "$_BUDGET_JOB_ID" "${UMRS_DURABLE_JOB_ID:-${SLURM_JOB_ID}}"; then
            _ENGINE_RESPAWNS=$(budget_used_read "$_BUDGET_JOB_ID")
            return 0
        fi
    elif [ "$_ENGINE_RESPAWNS" -lt "$RIVAULT_ENGINE_RESPAWN_MAX" ]; then
        _ENGINE_RESPAWNS=$(( _ENGINE_RESPAWNS + 1 ))
        return 0
    fi
    echo "[rivault] Respawn budget exhausted (${RIVAULT_ENGINE_RESPAWN_MAX} respawns) at ${what}; tearing down stack"
    if [ "$_BUDGET_VIA_LIB" = true ]; then
        budget_mark_exhausted "$_BUDGET_JOB_ID" "${SLURM_JOB_ID}"
    fi
    exit 125
}
# podman-compose recreate of one service of this stack, nothing else.
# _profile_flags is a flag string ("--profile a --profile b"), split on purpose.
_compose_recreate_service() {
    # shellcheck disable=SC2086
    podman-compose --project-name "${RIVAULT_COMPOSE_PROJECT}" --in-pod false \
        --env-file "./env.${uuid}" \
        --file "./serve-model.yaml" "${GPUoverride[@]}" "${DbOverride[@]}" \
        ${_profile_flags} \
        up --detach --no-deps "$1"
}
# The services to remove for a respawn of $1, dependents first (podman refuses
# to remove a container another one --requires: nginx on litellm, rag on vllm,
# bentoml-vision on nginx). Without stack_health.sh, just $1.
_compose_removal_order() {
    if declare -F stack_removal_order >/dev/null; then
        stack_removal_order "${RIVAULT_COMPOSE_PROJECT}" "$1"
    else
        printf '%s' "$1"
    fi
}
# Remove the services $1 names, dependents first, then recreate them in the
# reverse order. $2 labels the log lines. rc 1 when a recreate failed.
_compose_respawn_services() {
    local label="$2" svc ctr out recreate="" rc=0
    for svc in $(_compose_removal_order "$1"); do
        ctr="${RIVAULT_COMPOSE_PROJECT}_${svc}_1"
        if ! out="$(podman rm -f "$ctr" 2>&1)"; then
            echo "[rivault] could not remove ${ctr}: ${out}"
        fi
        recreate="${svc}${recreate:+ $recreate}"
    done
    for svc in $recreate; do
        if _compose_recreate_service "$svc" 2>&1; then
            echo "[rivault] ${label} respawn OK (${svc})"
        else
            echo "[rivault] ${label} respawn FAILED (${svc}); counting anyway"
            rc=1
        fi
    done
    return "$rc"
}
# Claim the respawn, or take it free when every exited sidecar ended by plan
# (uvicorn's max-requests exit; stack_restart_is_free bounds those per hour).
_sidecars_charge() {
    if stack_restart_is_free; then
        echo "[rivault] Sidecar planned restart (${STACK_HEALTH_REASON});" \
            "not charged to the respawn budget: ${STACK_HEALTH_RESPAWN}"
        return 0
    fi
    _respawn_claim_or_exit "sidecars (${STACK_HEALTH_REASON})"
    echo "[rivault] Sidecar unhealthy (${STACK_HEALTH_REASON}); respawn " \
        "${_ENGINE_RESPAWNS}/${RIVAULT_ENGINE_RESPAWN_MAX}: ${STACK_HEALTH_RESPAWN}"
}
# Respawn the sidecars stack_health_tick named. podman refuses to remove a
# container another one --requires (compose depends_on: nginx on litellm), so
# the dependents go first and come back last (stack_removal_order).
_sidecars_respawn() {
    local svc ctr
    _sidecars_charge
    sleep "$RIVAULT_SIDECAR_RESPAWN_SLEEP_SEC"
    for svc in $(_compose_removal_order "${STACK_HEALTH_RESPAWN}"); do
        ctr="${RIVAULT_COMPOSE_PROJECT}_${svc}_1"
        echo "[rivault] post-mortem for ${ctr}:"
        podman logs --tail 50 "$ctr" 2>&1 | sed 's/^/[rivault]   /' || true
    done
    _compose_respawn_services "${STACK_HEALTH_RESPAWN}" Sidecar || true
}
_engine_container_name() {
    if podman container exists rivault-vllm-mn 2>/dev/null; then
        echo "rivault-vllm-mn"
    elif podman container exists rivault-tf-r0 2>/dev/null; then
        echo "rivault-tf-r0"
    elif podman container exists rivault-sg-r0 2>/dev/null; then
        echo "rivault-sg-r0"
    elif podman container exists "rivault-${SLURM_JOB_ID}_vllm_1" 2>/dev/null; then
        echo "rivault-${SLURM_JOB_ID}_vllm_1"
    fi
}
_engine_is_dead() {
    local name="$1"
    [ -z "$name" ] && return 1
    podman container inspect "$name" --format '{{.State.Status}}' 2>/dev/null | grep -qE "^exited$"
}
# rm + recreate the engine container. `podman start` is NOT an option: rootless
# bind-mount mountpoint leftovers inside the overlay make start fail with
# "directory not empty" (verified live on job 3545 / spark-3). Recreate uses the
# same launch path as the initial stack bring-up, so the image/binds/env are
# identical; sibling sidecars (postgres/litellm/nginx/coredns) stay up and
# reconnect. Multi-node: rerun the functionized head launch; single-node: ask
# podman-compose to recreate the vllm service and what --requires it (the rag
# profile: rag depends_on vllm, so `podman rm -f` of vllm alone is refused
# and the recreate then hits the name in use), dependents removed first.
_engine_recreate() {
    local name="$1"
    if [ "$name" = "rivault-vllm-mn" ] || [ "$name" = "rivault-tf-r0" ] || [ "$name" = "rivault-sg-r0" ]; then
        # rivault-tf-r0: the TensorFold pair restarts as a pair (a lone rank
        # exits within ~15 s of losing its peer); tf_launch_ranks removes both.
        # rivault-sg-r0: SGLang's ranks restart together (sg_launch_ranks).
        podman rm -f "$name" >/dev/null 2>&1 || true
        _launch_engine_mn
    else
        _compose_respawn_services vllm Engine
    fi
}
_ENG_STOP_STREAK=${RIVAULT_ENGINE_ZERO_STREAK_TOLERANCE:-3}
_ZERO_STREAK=0
while [ "$RIVAULT_JOB_TIMEOUT" -eq 0 ] || [ "$ELAPSED" -lt "$RIVAULT_JOB_TIMEOUT" ]; do
    if [[ -n "${RIVAULT_STOP_REQUEST_FILE}" && -f "${RIVAULT_STOP_REQUEST_FILE}" ]]; then
        echo "[rivault] Graceful stop requested via ${RIVAULT_STOP_REQUEST_FILE}. Exiting monitor loop."
        exit 0
    fi
    # Singularity has no engine container for the podman checks below. Its
    # rank-0 srun process is the head's lifetime: once it exits (even with rc
    # 0), the peer cannot serve and the whole managed allocation must fail.
    # A live rank loading weights is not a failure; graceful stop is above.
    if [[ "${RIVAULT_NATIVE_LLM_RUNNER:-}" == "sglang-mn" && "${SG_RUNTIME:-podman}" == "singularity" ]] \
        && ! sg_rank0_alive; then
        echo "[rivault] FATAL: Singularity SGLang rank 0 exited; failing the managed allocation" >&2
        exit 125
    fi
    # Transient podman/storage stalls on the spark nodes can make a single
    # `podman ps` return empty/fail with rc!=0 even though every rivault
    # container is healthy (live evidence: jobs 3571/3572/3574 — litellm was
    # still answering 200 ~40s before the launcher's cleanup ripped the WHOLE
    # stack on ONE zero sample). Require consecutive zero-samples before
    # declaring the stack dead, and log the raw result on every failure so the
    # postmortem shows the actual podman-side error.
    _psout=$(podman ps -q --filter "network=${RIVAULT_NETWORK_NAME}" 2>&1); _psrc=$?
    if [ "$_psrc" -eq 0 ]; then
        RUNNING=$(echo "$_psout" | grep -v '^$' | wc -l)
    else
        RUNNING=0
    fi
    if [ "$RUNNING" -eq 0 ]; then
        _ZERO_STREAK=$(( _ZERO_STREAK + 1 ))
        echo "[rivault] monitor: podman ps returned zero containers " \
            "(streak ${_ZERO_STREAK}/${_ENG_STOP_STREAK}, rc=${_psrc}): ${_psout:0:300}"
        if [ "$_ZERO_STREAK" -ge "$_ENG_STOP_STREAK" ]; then
            echo "[rivault] All containers stopped. Exiting."
            break
        fi
    else
        _ZERO_STREAK=0
    fi
    # Engine-death check + bounded respawn. Skip when the launcher is already
    # mid-teardown via an external kill (stop-request path is checked above).
    _engine="$(_engine_container_name)"
    if [ -n "$_engine" ] && _engine_is_dead "$_engine"; then
        _respawn_claim_or_exit "engine ${_engine}"
        _exit=$(podman container inspect "$_engine" --format '{{.State.ExitCode}}' 2>/dev/null || echo "?")
        echo "[rivault] Engine dead ($_engine exit=${_exit}); respawn " \
            "${_ENGINE_RESPAWNS}/${RIVAULT_ENGINE_RESPAWN_MAX}, sleeps ${RIVAULT_ENGINE_RESPAWN_SLEEP_SEC}s"
        sleep "$RIVAULT_ENGINE_RESPAWN_SLEEP_SEC"
        echo "[rivault] post-mortem for dead engine ${_engine}:"
        # 25-tail API frames routinely hide the child (engine-core subprocess)
        # root cause — the APIServer abort shows up last in log order while the
        # real failure prints earlier. 200-tail at INFO level, plus full
        # --follow-style preceding tail when the wrapper is walltime-bounded.
        podman logs --tail 200 "$_engine" 2>&1 | sed 's/^/[rivault]   /' || true
        if _engine_recreate "$_engine" 2>&1; then
            echo "[rivault] Engine respawn OK ($_engine recreated; model reload in background)"
        else
            echo "[rivault] Engine respawn FAILED ($_engine); counting anyway"
        fi
    fi
    # Essential sidecars (LiteLLM, the nginx front): an exited one, or a front
    # that stays down, is respawned from the same budget (stack_health.sh).
    if [ "$_STACK_HEALTH" = true ] \
        && stack_health_tick "${RIVAULT_COMPOSE_PROJECT}" "${NGINX_LITELLM_DOCKER_PORT:-}"; then
        _sidecars_respawn
    fi
    sleep "$INTERVAL"
    ELAPSED=$(( ELAPSED + INTERVAL ))
done
if [ "$RIVAULT_JOB_TIMEOUT" -ne 0 ] && [ "$ELAPSED" -ge "$RIVAULT_JOB_TIMEOUT" ]; then
	echo "[rivault] Timeout ${RIVAULT_JOB_TIMEOUT}s reached. Exiting."
	exit 124
fi
