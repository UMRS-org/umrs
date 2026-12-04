#!/usr/bin/env bash
# Provision an explicit set of rosters through their respective R4 gateways.
# No site roster, gateway or account is built into this generic launcher.
set -euo pipefail

SCRIPT_NAME="$(basename "$0")"
DRY_RUN=false
ROSTERS=()

usage() {
    cat <<EOF
Usage:
  ${SCRIPT_NAME} [--dry-run] --roster GATEWAY_URL=ROSTER_PATH [--roster ...]
  ${SCRIPT_NAME} [--dry-run] [GATEWAY_URL=ROSTER_PATH ...]

Environment:
  UMRS_UP_ALL_ROSTERS  Newline-separated GATEWAY_URL=ROSTER_PATH entries.
                       Command-line entries are added after these entries.

Each roster is submitted as: R4_GATEWAY_URL=GATEWAY_URL r4 pool up ROSTER_PATH
EOF
}

fail() {
    echo "ERROR: $*" >&2
    exit 2
}

if [[ -n "${UMRS_UP_ALL_ROSTERS:-}" ]]; then
    while IFS= read -r entry || [[ -n "$entry" ]]; do
        [[ -n "$entry" ]] && ROSTERS+=("$entry")
    done <<<"${UMRS_UP_ALL_ROSTERS}"
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --roster)
            [[ $# -ge 2 ]] || fail "--roster needs GATEWAY_URL=ROSTER_PATH"
            ROSTERS+=("$2")
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do
                ROSTERS+=("$1")
                shift
            done
            ;;
        -*)
            fail "unknown option '$1' (use --help)"
            ;;
        *)
            ROSTERS+=("$1")
            shift
            ;;
    esac
done

[[ ${#ROSTERS[@]} -gt 0 ]] || {
    usage >&2
    fail "at least one explicit roster is required"
}

GATEWAYS=()
ROSTER_PATHS=()
for spec in "${ROSTERS[@]}"; do
    [[ "$spec" == *=* ]] || fail "invalid roster '$spec'; expected GATEWAY_URL=ROSTER_PATH"
    gateway="${spec%%=*}"
    roster="${spec#*=}"
    [[ -n "$gateway" && -n "$roster" && "$roster" != "$spec" ]] \
        || fail "invalid roster '$spec'; gateway and path are required"
    [[ "$gateway" == http://* || "$gateway" == https://* ]] \
        || fail "gateway must be an http(s) URL: '$gateway'"
    [[ -f "$roster" ]] || fail "roster not found: $roster"
    GATEWAYS+=("$gateway")
    ROSTER_PATHS+=("$roster")
done

PIDS=()
LABELS=()
R4_ARGS=(pool up)
$DRY_RUN && R4_ARGS+=(--dry-run)
for i in "${!ROSTER_PATHS[@]}"; do
    roster="${ROSTER_PATHS[$i]}"
    gateway="${GATEWAYS[$i]}"
    echo "▶ [$(basename "$roster")] provisioning through $gateway"
    R4_GATEWAY_URL="$gateway" r4 "${R4_ARGS[@]}" "$roster" &
    PIDS+=("$!")
    LABELS+=("$(basename "$roster")")
done

FAILED=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "✓ ${LABELS[$i]} provisioned"
    else
        status=$?
        echo "✗ ${LABELS[$i]} failed (exit=$status)" >&2
        FAILED=1
    fi
done
[[ "$FAILED" -eq 0 ]] || exit 1
