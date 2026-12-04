#!/bin/bash
# Generic compute-side shim. Ops supplies the wrapper directory and code tree.
#SBATCH --job-name=umrs-rivault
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

WRAPPER_DIR="${RIVAULT_WRAPPER_DIR:-}"
if [[ -z "${WRAPPER_DIR}" ]]; then
    _self="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
    WRAPPER_DIR="$(cd "$(dirname "${_self}")" && pwd)"
fi
if [[ ! -f "${WRAPPER_DIR}/site.yaml" ]]; then
    echo "[shim] FATAL: no site.yaml in ${WRAPPER_DIR}; export RIVAULT_WRAPPER_DIR explicitly" >&2
    exit 1
fi
export UMRS_SITE_CONFIG="${UMRS_SITE_CONFIG:-${WRAPPER_DIR}/site.yaml}"
RIVAULT_DIR="${RIVAULT_DIR:-$(cd "${WRAPPER_DIR}/../../src/umrs/mini-rivault-llm" 2>/dev/null && pwd)}"
if [[ -z "${RIVAULT_DIR}" || ! -f "${RIVAULT_DIR}/serve-model.slurm" ]]; then
    echo "[shim] FATAL: canonical wrapper not found; set RIVAULT_DIR explicitly" >&2
    exit 1
fi

_real_home="$(getent passwd "$(id -un)" 2>/dev/null | cut -d: -f6)"
if [[ -n "${_real_home}" && "${_real_home}" != "${HOME:-}" ]]; then
    export HOME="${_real_home}"
fi
USER="$(id -un)"
export USER

# An operator may provide a restricted env file next to the external wrapper.
if [[ -z "${LITELLM_MASTER_KEY:-}" && -f "${WRAPPER_DIR}/.env" ]]; then
    _key="$(awk -F= '$1 == "LITELLM_MASTER_KEY" {sub(/^[^=]*=/, ""); print; exit}' "${WRAPPER_DIR}/.env")"
    if [[ -n "${_key}" ]]; then
        export LITELLM_MASTER_KEY="${_key}"
    fi
    unset _key
fi

echo "[shim] site config: ${UMRS_SITE_CONFIG}"
echo "[shim] wrapper: ${RIVAULT_DIR}/serve-model.slurm"
cd "${RIVAULT_DIR}" || exit 1
exec bash --norc --noprofile ./serve-model.slurm "$@"
