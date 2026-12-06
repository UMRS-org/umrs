#!/usr/bin/env bash
# Client setup script for UMRS on local Mac.
# Copies client configs to ~/.config/umrs/ and installs the umrs package.
#
# Usage:
#   ./setup_client.sh

set -euo pipefail

# shellcheck source=/dev/null # Resolved from this script's directory, not the caller's cwd.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cluster-context.sh"

SCRIPT_DIR="$UMRS_CLUSTER_DIR"
CLIENT_DIR="${SCRIPT_DIR}/client"
CONFIG_DIR="${HOME}/.config/umrs"
PROFILE_NAME="$UMRS_CLIENT_PROFILE"

echo "=== UMRS Client Setup ==="

# Create config directories
mkdir -p "${CONFIG_DIR}/users" "${CONFIG_DIR}/connections"

# Copy config files
cp "${CLIENT_DIR}/conf_umrs.json" "${CONFIG_DIR}/conf_umrs.json"
# NOTE: Do NOT copy the admin s3cfg template to the client.  It contains
# placeholder values (SET_S3_ROOT_USER) and the auto-discovery logic in
# the client would pick it up and override the per-user s3cfg that the
# server provisioning creates (e.g. ~/.s3cfg_user1).  The user's s3cfg is
# written during the first `umrs reload` and does not need seeding.
cp "${CLIENT_DIR}/user1.json"     "${CONFIG_DIR}/users/user1.json"
cp "${CLIENT_DIR}/connections/${PROFILE_NAME}.json" "${CONFIG_DIR}/connections/${PROFILE_NAME}.json"
printf '%s\n' "${PROFILE_NAME}" > "${CONFIG_DIR}/current_connection_profile"

echo "Configs installed to ${CONFIG_DIR}/"
echo "  conf_umrs.json"
echo "  users/user1.json"
echo "  connections/${PROFILE_NAME}.json"
echo "  current_connection_profile (${PROFILE_NAME})"

# Install the core umrs package in editable mode. The only unpublished local
# dependency is umrs-protocol; an R4 checkout is neither needed nor inferred.
SRC_DIR="${SCRIPT_DIR}/../../src"
PROTOCOL_DIR="${SCRIPT_DIR}/../../protocol"
if [ -f "${SRC_DIR}/pyproject.toml" ]; then
    if [ ! -f "${PROTOCOL_DIR}/pyproject.toml" ]; then
        echo "ERROR: ${PROTOCOL_DIR}/pyproject.toml not found (incomplete umrs checkout)." >&2
        exit 1
    fi
    echo ""
    echo "Installing umrs-protocol from ${PROTOCOL_DIR} ..."
    uv pip install -e "${PROTOCOL_DIR}"
    echo "Installing umrs package from ${SRC_DIR} ..."
    uv pip install -e "${SRC_DIR}"
    uv pip check
    echo "umrs package installed."
else
    echo ""
    echo "WARNING: Could not find ${SRC_DIR}/pyproject.toml"
    echo "Install manually: uv pip install -e /path/to/umrs/src"
fi

echo ""
echo "=== Client setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Activate your Python environment if needed"
echo "  2. Inspect the selected connection:  umrs --output text profile show"
echo "  3. Start SSH tunnels:                ./ssh_tunnel.sh"
echo "  4. Verify connectivity:              umrs ping"
echo "  5. Run Demo 01:                      cd ../../demos/01_health_check && bash run_demo.sh"
