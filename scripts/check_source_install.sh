#!/usr/bin/env bash
# Run the README's source-install command in a clean environment
# (UMRS-org/umrs#169).
#
# The command is read from Readme.md ("### Client only"), so the document
# and this check cannot drift. It runs in a fresh venv with its own HOME,
# XDG_CONFIG_HOME and uv cache: nothing the developer or an earlier CI step
# installed can satisfy a dependency the command forgot.
#
# Then: `uv pip check`, `umrs --help`, and the two distributions must have the
# versions of this checkout's pyproject files and import from protocol/ and
# src/ of this checkout (never a same-named package from an index).
#
# usage: scripts/check_source_install.sh [--print-command]
#   --print-command   print the command found in Readme.md and exit
# env:   SOURCE_INSTALL_SCRATCH  scratch directory (default: $RUNNER_TEMP or mktemp)
#        SOURCE_INSTALL_PYTHON   python for the venv (default: 3.11)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

readme_install_command() {
    awk '/^### Client only/ {found = 1} found && /^uv pip install / {print; exit}' \
        "$ROOT/Readme.md"
}

COMMAND="$(readme_install_command)"
if [ -z "$COMMAND" ]; then
    echo "no 'uv pip install' line under '### Client only' in Readme.md" >&2
    exit 1
fi
# Only editable installs of paths in this checkout, with optional extras:
# the line is evaluated below, so it must not be able to do anything else.
if ! printf '%s\n' "$COMMAND" | grep -Eq '^uv pip install( -e "?[A-Za-z0-9_./-]+(\[[A-Za-z0-9_,-]+\])?"?)+$'; then
    echo "unexpected install command in Readme.md: $COMMAND" >&2
    exit 1
fi
if [ "${1:-}" = "--print-command" ]; then
    printf '%s\n' "$COMMAND"
    exit 0
fi

SCRATCH="${SOURCE_INSTALL_SCRATCH:-${RUNNER_TEMP:-}}"
if [ -z "$SCRATCH" ]; then
    SCRATCH="$(mktemp -d)"
fi
SCRATCH="$SCRATCH/source-install"
rm -rf "$SCRATCH"
mkdir -p "$SCRATCH/home" "$SCRATCH/xdg" "$SCRATCH/uv-cache"

export HOME="$SCRATCH/home"
export XDG_CONFIG_HOME="$SCRATCH/xdg"
export UV_CACHE_DIR="$SCRATCH/uv-cache"
unset PYTHONPATH UMRS_CONFIG

cd "$ROOT"
uv venv -q --python "${SOURCE_INSTALL_PYTHON:-3.11}" "$SCRATCH/venv"
export VIRTUAL_ENV="$SCRATCH/venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"

echo "+ $COMMAND"
eval "$COMMAND"

echo "+ uv pip check"
uv pip check

echo "+ umrs --help"
umrs --help >"$SCRATCH/help.txt"
grep -q '^usage: umrs' "$SCRATCH/help.txt"

echo "+ versions and import locations"
python - "$ROOT" <<'PY'
import importlib
import pathlib
import sys
import tomllib
from importlib.metadata import version

root = pathlib.Path(sys.argv[1]).resolve()
CHECKS = (
    ("umrs-protocol", "protocol/pyproject.toml", "umrs_protocol", "protocol"),
    ("umrs", "src/pyproject.toml", "umrs", "src"),
)
for dist, pyproject, module, base in CHECKS:
    want = tomllib.loads((root / pyproject).read_text())["project"]["version"]
    got = version(dist)
    assert got == want, f"{dist}: installed {got}, this checkout has {want}"
    locations = [pathlib.Path(p).resolve() for p in importlib.import_module(module).__path__]
    outside = [str(p) for p in locations if not p.is_relative_to(root / base)]
    assert locations and not outside, f"{module} imports from outside {base}/: {outside}"
    print(f"{dist} {got} from {locations[0].relative_to(root)}")
PY

echo "source install OK"
