#!/bin/bash
# Synthetic direct-runner defaults used only by the script contract test.
set -uo pipefail
: "${IMG:?set IMG}"
: "${TF_HF_CACHE:?set TF_HF_CACHE explicitly}"
: "${RIVAULT_WRAPPER_DIR:?set RIVAULT_WRAPPER_DIR explicitly}"
export TF_IMAGE="$IMG"
export TF_MIN_AVAIL_GIB=${TF_MIN_AVAIL_GIB:-96} TF_MIN_AVAIL_WAIT_S=120 TF_PRESTART_RECLAIM_GIB=64
export TF_RDMA=${TF_RDMA:-1} TF_MEMORY_RESERVE_GIB=${TF_MEMORY_RESERVE_GIB:-8}
