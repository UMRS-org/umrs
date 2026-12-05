#!/usr/bin/env bash
# Generic UMRS front-end setup: local packages, isolated venv, external env.
# Operator inventory, endpoints, accounts and credentials come only from
# UMRS_FRONT_ENV_TEMPLATE (used when .env does not yet exist).
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Usage: ./setup.sh
Requires UMRS_FRONT_ENV_TEMPLATE=/path/to/operator.env when .env is absent.
The template is operator-owned; no cluster or credential defaults are embedded.
EOF
    exit 0
fi

SCRIPT_DIR="$(pwd)"
REPO_ROOT="$(cd ../.. && pwd)"
SRC_DIR="${REPO_ROOT}/src"
VENV_DIR="${SCRIPT_DIR}/.venv"
ENV_TEMPLATE="${UMRS_FRONT_ENV_TEMPLATE:-}"

export PATH="$HOME/.local/bin:$PATH"
log() { echo "[setup] $*"; }
die() { echo "[setup] ERROR: $*" >&2; exit 1; }

[[ "$(uname -s)" == "Linux" ]] || die "The front-end lifecycle requires Linux"
if [[ ! -f "${SCRIPT_DIR}/.env" ]]; then
    [[ -n "$ENV_TEMPLATE" ]] \
        || die "set UMRS_FRONT_ENV_TEMPLATE to the operator-owned env template"
    [[ -f "$ENV_TEMPLATE" ]] || die "env template not found: $ENV_TEMPLATE"
fi

command -v uv &>/dev/null \
    || die "uv not found — install it before running setup"
if [[ ! -d "$VENV_DIR" ]]; then
    log "Creating venv with Python 3.11..."
    uv venv --python 3.11 "$VENV_DIR"
fi
log "Activating venv..."
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# This existing front is explicitly R4-enabled. Install every unpublished local
# package in dependency order; core-only installs use protocol/ + src/ instead.
PROTOCOL_DIR="${REPO_ROOT}/protocol"
R4_CONTRACTS_DIR="${R4_CONTRACTS_DIR:-${REPO_ROOT}/../r4-contracts}"
R4_MCP_DIR="${R4_MCP_DIR:-${REPO_ROOT}/../mcp-servers}"
UMRS_R4_DIR="${UMRS_R4_DIR:-${REPO_ROOT}/packages/umrs-r4}"
[[ -f "${PROTOCOL_DIR}/pyproject.toml" ]] \
    || die "umrs-protocol not found at ${PROTOCOL_DIR} (incomplete umrs checkout)."
[[ -f "${R4_CONTRACTS_DIR}/pyproject.toml" ]] \
    || die "r4-contracts not found at ${R4_CONTRACTS_DIR}; set R4_CONTRACTS_DIR explicitly."
[[ -f "${R4_MCP_DIR}/pyproject.toml" ]] \
    || die "r4-mcp not found at ${R4_MCP_DIR}; set R4_MCP_DIR explicitly."
[[ -f "${UMRS_R4_DIR}/pyproject.toml" ]] \
    || die "umrs-r4 not found at ${UMRS_R4_DIR} (incomplete umrs checkout)."
log "Installing umrs-protocol from ${PROTOCOL_DIR}..."
uv pip install -e "${PROTOCOL_DIR}"
log "Installing R4 contracts and MCP support from local paths..."
uv pip install -e "${R4_CONTRACTS_DIR}"
uv pip install -e "${R4_MCP_DIR}"
log "Installing UMRS server dependencies..."
uv pip install -e "${SRC_DIR}[all]"
log "Installing the R4 extension from ${UMRS_R4_DIR}..."
uv pip install -e "${UMRS_R4_DIR}"

GATEWAY_REQ="${REPO_ROOT}/../gateway/requirements.txt"
if [[ -f "$GATEWAY_REQ" ]]; then
    log "Installing Gateway dependencies..."
    uv pip install -r "$GATEWAY_REQ"
fi
uv pip check
UMRS_EXTENSIONS=r4 python -c "
from importlib import metadata
points = metadata.entry_points().select(group='umrs.extensions', name='r4')
assert len(points) == 1, points
from umrs.extensions import load_extensions
ctx = load_extensions()
assert ctx.active == ['r4'], ctx.active
print('R4 extension entry point is unique and loads')
" || die "R4 extension entry-point verification failed."
mkdir -p "${SCRIPT_DIR}/logs" "${SCRIPT_DIR}/data"

if [[ ! -f "${SCRIPT_DIR}/.env" ]]; then
    log "Installing the operator-owned .env template..."
    cp "$ENV_TEMPLATE" "${SCRIPT_DIR}/.env"
    chmod 600 "${SCRIPT_DIR}/.env"
    log "*** Review .env before starting; no secrets were generated ***"
fi

# Existing fronts retain R4 behavior explicitly, including pre-existing .env.
if grep -q '^UMRS_EXTENSIONS=' "${SCRIPT_DIR}/.env"; then
    sed -i 's/^UMRS_EXTENSIONS=.*/UMRS_EXTENSIONS=r4/' "${SCRIPT_DIR}/.env"
else
    printf '\n# R4 runtime integration.\nUMRS_EXTENSIONS=r4\n' >> "${SCRIPT_DIR}/.env"
fi

log "Setup complete!"
log "  Venv:   ${VENV_DIR}"
log "  Python: $(python --version)"
log "Next: review .env and the external compose/config roots, then ./start.sh"
