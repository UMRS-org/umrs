#!/bin/bash
# =============================================================================
# serve-vision.slurm: generic BentoML vision serving shim (podman, any arch)
# =============================================================================
# One endpoint job that runs only the BentoML vision service (SAM3 adapter by
# default) through the canonical mini-RiVault launcher
# src/umrs/mini-rivault-llm/serve-model.slurm, profiles "harness vision-bentoml".
# Adapted from the retired per-site podman vision wrapper; every site value now
# comes from the job env or the site config, never from this file.
#
# Selection (nothing selects this shim by default):
#   The serve path takes env["SLURM_WRAPPER_SCRIPT"] before the site-wide
#   extra.slurm_wrapper_script (remote_slurm_backend._get_wrapper_script). Set
#   it per model in the provision roster the front publishes through
#   UMRS_PROVISION_ROSTER: the roster entry's env_vars become the curated
#   serving plan's env (api/endpoints.py _plan_apply_env). _apply_vision_env
#   sets only the BentoML/offline env; it does not choose a wrapper.
#
# Inputs (job env first; the site config fills what the job did not set):
#   RIVAULT_DIR            mini-rivault-llm dir of the pinned UMRS checkout
#                          (derived from extra.code_repo_dir for this basename)
#   RIVAULT_WRAPPER_DIR    ops site dir holding site.yaml (set by the backend
#                          to this shim's directory unless the roster sets it)
#   BENTOML_VISION_IMAGE   runtime.vision_image (or the catalog container_image)
#   SAM3_MODEL_PATH        storage.sam3_model_path (staged SAM3 weights dir)
#   VISION_TARBALL         storage.vision_tarball; the launcher loads
#                          <base>-<arch>.tar (e.g. umrs-vision-arm64.tar), or
#   RIVAULT_IMAGE_ARCHIVE_DIR  runtime.image_archive_dir (one of the two)
# Missing input -> the job exits 1 before any container starts (fail closed).
# See deploy/templates/README.md "Vision serving shim" for the host legs.
# =============================================================================
#SBATCH --job-name=umrs-vision
#SBATCH --nodes=1
#SBATCH --time=4:00:00
#SBATCH --signal=B:TERM@120
set -uo pipefail

echo "=============================="
echo "SLURM JOB ID: ${SLURM_JOB_ID:-}"
echo "Allocated nodes: ${SLURM_NODELIST:-}"
echo "Running on node: $(hostname)"
echo "Fully qualified name: $(hostname -f)"
echo "=============================="

fatal() {
    echo "[vision-shim] FATAL: $*" >&2
    exit 1
}

# The control plane hex-encodes values outside the proxy-safe charset as
# <NAME>_HEX (remote_slurm_backend._hex_export_parts). Decode them here so the
# checks below see the real values; the canonical launcher then finds none.
decode_hex_exports() {
    local name orig esc value
    for name in $(compgen -v | grep -E '_HEX$' || true); do
        orig="${name%_HEX}"
        if esc="$(printf '%s' "${!name}" | sed 's/\(..\)/\\x\1/g')" \
            && value="$(printf '%b' "${esc}")"; then
            export "${orig}=${value}"
        fi
        unset "${name}"
    done
}

# Fill the vision inputs the job did not carry from the site config (the
# same loader contract as the canonical launcher; job env always wins).
load_vision_site_defaults() {
    local python_bin rendered
    python_bin="$(command -v python3 || true)"
    [[ -n "${python_bin}" ]] || return 0
    rendered="$(PYTHONPATH="${RIVAULT_DIR}/../..${PYTHONPATH:+:${PYTHONPATH}}" \
        "${python_bin}" - 2>/dev/null <<'PY'
import os
import shlex

from umrs.orchestrator.site_config import load_site_config

cfg = load_site_config(os.environ["UMRS_SITE_CONFIG"])
keys = ("BENTOML_VISION_IMAGE", "SAM3_MODEL_PATH", "VISION_TARBALL",
        "RIVAULT_IMAGE_ARCHIVE_DIR")
for key, value in sorted(cfg.to_env().items()):
    if key in keys and value and not os.environ.get(key):
        print(f"export {key}={shlex.quote(str(value))}")
PY
    )" || {
        echo "[vision-shim] WARNING: site config defaults not applied (loader failed)" >&2
        return 0
    }
    if [[ -n "${rendered}" ]]; then
        eval "${rendered}"
    fi
}

require_env() {
    local name="$1" hint="$2"
    [[ -n "${!name:-}" ]] || fatal "${name} is not set (${hint}); refusing to launch"
}

decode_hex_exports

WRAPPER_DIR="${RIVAULT_WRAPPER_DIR:-}"
if [[ -z "${WRAPPER_DIR}" ]]; then
    _self="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
    WRAPPER_DIR="$(cd "$(dirname "${_self}")" && pwd)"
fi
export UMRS_SITE_CONFIG="${UMRS_SITE_CONFIG:-${WRAPPER_DIR}/site.yaml}"
[[ -f "${UMRS_SITE_CONFIG}" ]] \
    || fatal "no site config at ${UMRS_SITE_CONFIG}; export RIVAULT_WRAPPER_DIR or UMRS_SITE_CONFIG"

require_env RIVAULT_DIR "set extra.code_repo_dir in site.yaml or RIVAULT_DIR in the roster env_vars"
[[ -f "${RIVAULT_DIR}/serve-model.slurm" ]] \
    || fatal "canonical launcher not found under RIVAULT_DIR=${RIVAULT_DIR}"
command -v podman >/dev/null 2>&1 || fatal "podman is not on PATH on $(hostname)"

load_vision_site_defaults

require_env BENTOML_VISION_IMAGE "site.yaml runtime.vision_image"
require_env SAM3_MODEL_PATH "site.yaml storage.sam3_model_path"
[[ -d "${SAM3_MODEL_PATH}" ]] || fatal "SAM3_MODEL_PATH=${SAM3_MODEL_PATH} is not a directory on $(hostname)"
if [[ -z "${VISION_TARBALL:-}" && -z "${RIVAULT_IMAGE_ARCHIVE_DIR:-}" ]]; then
    fatal "neither VISION_TARBALL (storage.vision_tarball) nor RIVAULT_IMAGE_ARCHIVE_DIR (runtime.image_archive_dir) is set; refusing to launch"
fi

# A vision endpoint serves BentoML only: never start vLLM next to it unless the
# job explicitly asked for a profile set (the server sends its catalog profiles
# as RIVAULT_EXTRA_PROFILES, which the launcher appends to this base).
export RIVAULT_PROFILES="${RIVAULT_PROFILES:-harness vision-bentoml}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

_real_home="$(getent passwd "$(id -un)" 2>/dev/null | cut -d: -f6)"
if [[ -n "${_real_home}" && "${_real_home}" != "${HOME:-}" ]]; then
    export HOME="${_real_home}"
fi
USER="$(id -un)"
export USER

# Same restricted env file contract as serve-model.slurm (harness profile).
if [[ -z "${LITELLM_MASTER_KEY:-}" && -f "${WRAPPER_DIR}/.env" ]]; then
    _key="$(awk -F= '$1 == "LITELLM_MASTER_KEY" {sub(/^[^=]*=/, ""); print; exit}' "${WRAPPER_DIR}/.env")"
    if [[ -n "${_key}" ]]; then
        export LITELLM_MASTER_KEY="${_key}"
    fi
    unset _key
fi

echo "[vision-shim] site config: ${UMRS_SITE_CONFIG}"
echo "[vision-shim] profiles: ${RIVAULT_PROFILES}"
echo "[vision-shim] vision image: ${BENTOML_VISION_IMAGE}"
echo "[vision-shim] sam3 path: ${SAM3_MODEL_PATH}"
echo "[vision-shim] image archive: ${VISION_TARBALL:-${RIVAULT_IMAGE_ARCHIVE_DIR}}"
echo "[vision-shim] launcher: ${RIVAULT_DIR}/serve-model.slurm"
cd "${RIVAULT_DIR}" || exit 1
exec bash --norc --noprofile ./serve-model.slurm "$@"
