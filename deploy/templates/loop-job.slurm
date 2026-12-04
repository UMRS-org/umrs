#!/bin/bash
# Generic research-loop shim. Ops supplies the wrapper and pinned source tree.
#SBATCH --job-name=umrs-loop-job
#SBATCH --nodes=1
#SBATCH --time=2:00:00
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
    echo "[loop-job] FATAL: no site.yaml in ${WRAPPER_DIR}; export RIVAULT_WRAPPER_DIR" >&2
    exit 1
fi
export UMRS_SITE_CONFIG="${UMRS_SITE_CONFIG:-${WRAPPER_DIR}/site.yaml}"
R4_DIR="${UMRS_SRC_DIR:-${R4_DIR:-$(cd "${WRAPPER_DIR}/../../src/umrs" 2>/dev/null && pwd)}}"
UMRS_SRC_DIR="${R4_DIR}"
export R4_DIR UMRS_SRC_DIR
if [[ -z "${R4_DIR}" || ! -d "${R4_DIR}/knowledge" ]]; then
    echo "[loop-job] FATAL: set UMRS_SRC_DIR to the pinned src/umrs tree" >&2
    exit 1
fi

_real_home="$(getent passwd "$(id -un)" 2>/dev/null | cut -d: -f6)"
if [[ -n "${_real_home}" && "${_real_home}" != "${HOME:-}" ]]; then
    export HOME="${_real_home}"
fi
USER="$(id -un)"
export USER

echo "[loop-job] site config: ${UMRS_SITE_CONFIG}"
echo "[loop-job] umrs source: ${UMRS_SRC_DIR}"
cd "${UMRS_SRC_DIR}" || exit 1
exec bash --norc --noprofile "${UMRS_SRC_DIR}/knowledge/_cluster_loop_job.sh" "$@"
