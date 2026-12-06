#!/usr/bin/env bash
# =============================================================================
# One-time server setup for UMRS on an HPC login node.
# =============================================================================
# Creates a Python virtual environment, installs server dependencies, and
# links the Slurm wrapper script to the expected config path.
#
# Run this ONCE after cloning the repo or after major dependency changes.
#
# Shared implementation — invoke through a cluster shim:
#   cd deploy/<cluster>
#   ./setup_server.sh
#
# After setup, use ./start.sh to launch the server.
# =============================================================================
set -euo pipefail

# shellcheck source=/dev/null # Resolved from this script's directory, not the caller's cwd.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cluster-context.sh"
cd "$UMRS_CLUSTER_DIR"

SCRIPT_DIR="$(pwd)"
REPO_ROOT="$(cd ../.. && pwd)"
SRC_DIR="${REPO_ROOT}/src"
VENV_DIR="${SCRIPT_DIR}/.venv"
UMRS_CONFIG_DIR="${HOME}/.config/umrs"
RIVAULT_DATA_DIR="${UMRS_CONFIG_DIR}/rivault_data"
# R4 front deployments use this shared setup through their cluster shims.
# Core-only is a deliberate opt-out (UMRS_EXTENSIONS=), never directory auto-detection.
UMRS_EXTENSIONS="${UMRS_EXTENSIONS-r4}"

log()  { echo "[setup] $*"; }
die()  { echo "[setup] ERROR: $*" >&2; exit 1; }

case "${UMRS_EXTENSIONS}" in
    r4|"") ;;
    *) die "UMRS_EXTENSIONS must be 'r4' or explicitly empty for core-only setup." ;;
esac

ensure_symlink() {
    local target="$1"
    local link="$2"
    local label="$3"

    if [[ -L "$link" ]]; then
        log "Updating ${label} symlink: ${link} → ${target}"
        ln -sf "$target" "$link"
    elif [[ -e "$link" ]]; then
        log "WARNING: ${link} exists but is not a symlink — backing up."
        mv "$link" "${link}.bak.$(date +%s)"
        ln -s "$target" "$link"
    else
        log "Creating ${label} symlink: ${link} → ${target}"
        ln -s "$target" "$link"
    fi
}

# ─── Guard: must run on a Linux host ─────────────────────────────────────────
if [[ "$(uname -s)" != "Linux" ]]; then
    die "setup_server.sh must be run on the ${UMRS_CLUSTER} login node (Linux), not on $(uname -s)."
fi

[[ -f "${SRC_DIR}/pyproject.toml" ]] || die "Cannot find ${SRC_DIR}/pyproject.toml — is the repo intact?"

# ─── Find suitable Python (3.10+) ───────────────────────────────────────────
PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3.10; do
    if command -v "$candidate" &>/dev/null; then
        PYTHON="$candidate"
        break
    fi
done
if [[ -z "$PYTHON" ]]; then
    # Fall back to python3 if it's 3.10+
    PY_VER=$(python3 -c 'import sys; print(sys.version_info.minor)' 2>/dev/null || echo 0)
    if [[ "$PY_VER" -ge 10 ]]; then
        PYTHON=python3
    else
        die "Python 3.10+ required but not found. Available: $(python3 --version 2>&1)"
    fi
fi
log "Using $($PYTHON --version 2>&1)"

# ─── Create virtual environment ──────────────────────────────────────────────
if [[ -d "$VENV_DIR" ]]; then
    log "Virtual environment already exists at ${VENV_DIR}"
    log "  To rebuild: rm -rf ${VENV_DIR} && ./setup_server.sh"
    ACTIVATE_FILE="${VENV_DIR}/bin/activate"
    if [[ -f "$ACTIVATE_FILE" ]] && ! grep -Fq "VIRTUAL_ENV=\"${VENV_DIR}\"" "$ACTIVATE_FILE"; then
        OLD_VENV_DIR="$(sed -n 's/^VIRTUAL_ENV=["'"'"']\{0,1\}\([^"'"'"']*\)["'"'"']\{0,1\}$/\1/p' "$ACTIVATE_FILE" | head -1)"
        if [[ -n "$OLD_VENV_DIR" && "$OLD_VENV_DIR" != "$VENV_DIR" ]]; then
            log "Repairing relocated virtualenv paths: ${OLD_VENV_DIR} -> ${VENV_DIR}"
            find "${VENV_DIR}/bin" -type f -exec sed -i "s|${OLD_VENV_DIR}|${VENV_DIR}|g" {} +
            if [[ -f "${VENV_DIR}/pyvenv.cfg" ]]; then
                sed -i "s|${OLD_VENV_DIR}|${VENV_DIR}|g" "${VENV_DIR}/pyvenv.cfg"
            fi
        fi
    fi
else
    log "Creating virtual environment at ${VENV_DIR} ..."
    "$PYTHON" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# ─── Upgrade pip ─────────────────────────────────────────────────────────────
log "Upgrading pip..."
pip install --quiet --upgrade pip

# ─── Install PyTorch (CPU-only — optional fallback) ──────────────────────────
# All production inference (embeddings, vision, LLMs, custom models) runs on
# GPU compute nodes via Slurm.  CPU-only torch is installed as an optional
# fallback for debugging or when GPU nodes are unavailable.  It enables local
# sentence-transformers mode if model_type is set to TransformerEncoder or
# SentenceTransformer instead of the default rivault://openai:// scheme.
log "Installing PyTorch (CPU-only, optional fallback) ..."
pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu

# ─── Install server requirements ─────────────────────────────────────────────
log "Installing server dependencies from ${SRC_DIR}/requirements.txt ..."
# Some packages (torch, torchvision) are already installed above;
# pip will skip them if the version satisfies the requirement.
pip install --quiet -r "${SRC_DIR}/requirements.txt"

# ─── Install local packages in dependency order ─────────────────────────────
# Never resolve an unpublished local project from a package index. Core needs
# only protocol/ and src/; the R4 path adds its siblings explicitly.
PROTOCOL_DIR="${REPO_ROOT}/protocol"
[[ -f "${PROTOCOL_DIR}/pyproject.toml" ]] \
    || die "umrs-protocol not found at ${PROTOCOL_DIR} (incomplete umrs checkout)."
log "Installing umrs-protocol (editable) from ${PROTOCOL_DIR} ..."
pip install --quiet -e "${PROTOCOL_DIR}"

if [[ "${UMRS_EXTENSIONS}" == "r4" ]]; then
    R4_CONTRACTS_DIR="${R4_CONTRACTS_DIR:-${REPO_ROOT}/../r4-contracts}"
    R4_MCP_DIR="${R4_MCP_DIR:-${REPO_ROOT}/../mcp-servers}"
    UMRS_R4_DIR="${UMRS_R4_DIR:-${REPO_ROOT}/packages/umrs-r4}"
    [[ -f "${R4_CONTRACTS_DIR}/pyproject.toml" ]] \
        || die "r4-contracts not found at ${R4_CONTRACTS_DIR}; set R4_CONTRACTS_DIR to the superproject's r4-contracts."
    [[ -f "${R4_MCP_DIR}/pyproject.toml" ]] \
        || die "r4-mcp not found at ${R4_MCP_DIR}; set R4_MCP_DIR to the superproject's mcp-servers."
    [[ -f "${UMRS_R4_DIR}/pyproject.toml" ]] \
        || die "umrs-r4 not found at ${UMRS_R4_DIR} (incomplete umrs checkout)."
    log "Installing R4 contracts and MCP support from local paths ..."
    pip install --quiet -e "${R4_CONTRACTS_DIR}"
    pip install --quiet -e "${R4_MCP_DIR}"
fi

# ─── Install umrs package in editable mode ───────────────────────────────────
log "Installing umrs package (editable mode) ..."
pip install --quiet -e "${SRC_DIR}"

if [[ "${UMRS_EXTENSIONS}" == "r4" ]]; then
    log "Installing the R4 extension from ${UMRS_R4_DIR} ..."
    pip install --quiet -e "${UMRS_R4_DIR}"
fi
pip check

# ─── Verify key imports ─────────────────────────────────────────────────────
log "Verifying installation..."
python3 -c "
import umrs_protocol; print('  umrs-protocol OK')
import umrs; print(f'  umrs package OK ({umrs.__file__})')
import torch; print(f'  torch {torch.__version__} (CUDA: {torch.cuda.is_available()})')
from sentence_transformers import SentenceTransformer; print('  sentence-transformers OK')
from umrs.orchestrator.site_config import load_site_config
cfg = load_site_config(r'${SCRIPT_DIR}/site.yaml'); print(f'  site config OK ({cfg.name})')
" || die "Import verification failed — check the installation."
if [[ "${UMRS_EXTENSIONS}" == "r4" ]]; then
    UMRS_EXTENSIONS=r4 python3 -c "
from importlib import metadata
points = metadata.entry_points().select(group='umrs.extensions', name='r4')
assert len(points) == 1, points
from umrs.extensions import load_extensions
ctx = load_extensions()
assert ctx.active == ['r4'], ctx.active
import r4_contracts, r4_mcp, umrs_r4
print('  R4 extension entry point is unique and loads')
" || die "R4 extension import or entry-point verification failed."
fi

# ─── Link canonical deployment files into ~/.config/umrs/ ──────────────────
# rivault_launcher.py (via config.py) looks for the wrapper at:
#   ~/.config/umrs/rivault_data/serve-model.slurm
# SiteConfig also looks in ~/.config/umrs/site.yaml when no explicit path is set.
mkdir -p "$UMRS_CONFIG_DIR" "$RIVAULT_DATA_DIR"

SLURM_TARGET="${SCRIPT_DIR}/serve-model.slurm"
SLURM_LINK="${RIVAULT_DATA_DIR}/serve-model.slurm"
SITE_CONFIG_TARGET="${SCRIPT_DIR}/site.yaml"
SITE_CONFIG_LINK="${UMRS_CONFIG_DIR}/site.yaml"

ensure_symlink "$SLURM_TARGET" "$SLURM_LINK" "Slurm wrapper"
ensure_symlink "$SITE_CONFIG_TARGET" "$SITE_CONFIG_LINK" "site config"

# ─── Install MinIO Client (mc) ───────────────────────────────────────────────
# Pure S3 CLI client kept for two support legs (ADR-055 fleet wave): (1) the
# minio backend adapter's admin plane when a host runs S3_BACKEND=minio
# (legacy rescue), (2) operator bucket tooling on any backend — SeaweedFS
# speaks the same SigV4 S3 API, so mc works against seaweedfs too.
MC_BIN="${VENV_DIR}/bin/mc"
if [[ -x "$MC_BIN" ]]; then
    log "MinIO Client (mc) already installed at ${MC_BIN}"
else
    log "Installing MinIO Client (mc) ..."
    ARCH="$(uname -m)"
    case "$ARCH" in
        x86_64)  MC_ARCH="amd64" ;;
        aarch64) MC_ARCH="arm64" ;;
        *)       die "Unsupported architecture for mc: ${ARCH}" ;;
    esac
    # dl.min.io died with the MinIO archive; mc still releases from GitHub.
    MC_TAG="RELEASE.2025-08-13T08-35-41Z"
    MC_URL="https://github.com/minio/mc/releases/download/${MC_TAG}/mc.linux-${MC_ARCH}.${MC_TAG}"
    if command -v curl &>/dev/null; then
        curl -fsSL "$MC_URL" -o "$MC_BIN"
    elif command -v wget &>/dev/null; then
        wget -q "$MC_URL" -O "$MC_BIN"
    else
        die "Neither curl nor wget found — cannot download mc."
    fi
    chmod +x "$MC_BIN"
    log "MinIO Client installed at ${MC_BIN}"
fi

# ─── Copy admin s3cfg (server needs it to create per-user credentials) ───────
mkdir -p "${HOME}/.config/umrs"
if [[ ! -f "${HOME}/.config/umrs/s3cfg" ]]; then
    log "Copying admin s3cfg to ~/.config/umrs/s3cfg"
    cp "${SCRIPT_DIR}/s3cfg" "${HOME}/.config/umrs/s3cfg"
elif ! diff -q "${SCRIPT_DIR}/s3cfg" "${HOME}/.config/umrs/s3cfg" >/dev/null 2>&1; then
    log "NOTE: ~/.config/umrs/s3cfg differs from ${SCRIPT_DIR}/s3cfg — keeping existing."
fi

# ─── .env setup ──────────────────────────────────────────────────────────────
if [[ ! -f "${SCRIPT_DIR}/.env" ]]; then
    log "Copying env.example to .env — edit it before starting."
    cp "${SCRIPT_DIR}/env.example" "${SCRIPT_DIR}/.env"
fi

# Persist the explicit selection across start.sh's .env import.
if grep -q '^UMRS_EXTENSIONS=' "${SCRIPT_DIR}/.env"; then
    sed -i "s/^UMRS_EXTENSIONS=.*/UMRS_EXTENSIONS=${UMRS_EXTENSIONS}/" "${SCRIPT_DIR}/.env"
else
    printf '\n# Explicit UMRS extension selection (empty = core only).\nUMRS_EXTENSIONS=%s\n' \
        "${UMRS_EXTENSIONS}" >> "${SCRIPT_DIR}/.env"
fi

# ─── Summary ─────────────────────────────────────────────────────────────────
echo ""
log "=== Server setup complete ==="
echo ""
echo "  Venv:       ${VENV_DIR}"
echo "  Slurm link: ${SLURM_LINK} → ${SLURM_TARGET}"
echo "  Site link:  ${SITE_CONFIG_LINK} → ${SITE_CONFIG_TARGET}"
echo "  Config:     ${SCRIPT_DIR}/conf_umrs.json"
echo ""
echo "Next steps:"
echo "  1. Edit .env if needed (passwords or local overrides)"
echo "  2. Start services:  ./start.sh"
echo "  3. From your Mac:   ./ssh_tunnel.sh"
echo "  4. Run demos:       cd demos && ./00_health_check.sh"
