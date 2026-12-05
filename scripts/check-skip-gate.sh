#!/usr/bin/env bash
# Run the standalone UMRS JUnit skip gate from any working directory.

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
usage() {
    echo "Usage: $0 JUNIT.xml [BASELINE]" >&2
}

if [[ $# -lt 1 || $# -gt 2 ]]; then
    usage
    exit 2
fi

JUNIT=$1
BASELINE=${2:-"$ROOT/tests/allowed_skips.txt"}
PYTHON_BIN=${PYTHON:-python3}

if [[ ! -f "$JUNIT" ]]; then
    echo "skip gate: missing JUnit evidence: $JUNIT" >&2
    exit 1
fi
if [[ ! -f "$BASELINE" ]]; then
    echo "skip gate: missing explicit skip baseline: $BASELINE" >&2
    exit 1
fi

exec "$PYTHON_BIN" "$ROOT/scripts/skip_gate.py" "$JUNIT" "$BASELINE"
