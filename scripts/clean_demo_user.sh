#!/usr/bin/env bash
# clean_demo_user.sh — OPERATOR-ONLY destructive cleanup of one demo user.
#
# Usage:
#   ./clean_demo_user.sh --local   # local files only; no server configuration needed
#   ./clean_demo_user.sh --server  # remote state only; all server inputs required
#   ./clean_demo_user.sh           # both; all server inputs required
#   DEMO_USER=other_user ./clean_demo_user.sh --local
#
# Server mode requires UMRS_CLEAN_REMOTE, UMRS_CLEAN_DEPLOY_DIR,
# UMRS_CLEAN_S3_ENDPOINT, UMRS_CLEAN_S3_ACCESS_KEY and
# UMRS_CLEAN_S3_SECRET_KEY. Supply them through the operator environment;
# there are deliberately no host, deployment or credential defaults here.
# This script is not part of generic code tests. Review targets before running.
set -euo pipefail

USER_TO_CLEAN="${DEMO_USER:-demo_user}"
REMOTE="${UMRS_CLEAN_REMOTE:-}"
DEPLOY_DIR="${UMRS_CLEAN_DEPLOY_DIR:-}"
S3_ENDPOINT="${UMRS_CLEAN_S3_ENDPOINT:-}"
S3_ACCESS_KEY="${UMRS_CLEAN_S3_ACCESS_KEY:-}"
S3_SECRET_KEY="${UMRS_CLEAN_S3_SECRET_KEY:-}"
S3_REGION="${UMRS_CLEAN_S3_REGION:-us-east-1}"

do_local=true
do_server=true
case "${1:-}" in
  --local)  do_server=false ;;
  --server) do_local=false  ;;
  --help|-h)
    sed -n '2,15p' "$0" | sed 's/^# //'
    exit 0
    ;;
  "") ;;
  *) echo "ERROR: unknown argument '$1'" >&2; exit 2 ;;
esac

[[ "$USER_TO_CLEAN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] \
    || { echo "ERROR: DEMO_USER has an unsupported username shape" >&2; exit 2; }

if $do_server; then
  missing=()
  for name in UMRS_CLEAN_REMOTE UMRS_CLEAN_DEPLOY_DIR UMRS_CLEAN_S3_ENDPOINT \
              UMRS_CLEAN_S3_ACCESS_KEY UMRS_CLEAN_S3_SECRET_KEY; do
    [[ -n "${!name-}" ]] || missing+=("$name")
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    printf 'ERROR: server cleanup requires: %s\n' "${missing[*]}" >&2
    exit 2
  fi
  [[ "$DEPLOY_DIR" == /* && "$DEPLOY_DIR" != *[!A-Za-z0-9_./-]* ]] \
      || { echo "ERROR: UMRS_CLEAN_DEPLOY_DIR must be a simple absolute path" >&2; exit 2; }
  [[ "$REMOTE" != *[!A-Za-z0-9_.@:-]* ]] \
      || { echo "ERROR: UMRS_CLEAN_REMOTE has an unsupported SSH target shape" >&2; exit 2; }
fi

bucket_prefix="$(printf '%s' "$USER_TO_CLEAN" | tr '[:upper:]' '[:lower:]' | tr '_' '-')."
green() { printf '\033[32m%s\033[0m\n' "$*"; }
dim()   { printf '\033[2m%s\033[0m\n' "$*"; }
bold()  { printf '\033[1m%s\033[0m\n' "$*"; }
# Local, quoted expansions are intentional: they become separate remote argv
# entries, while the Python source arrives unchanged on standard input.
# shellcheck disable=SC2029
remote_python() { ssh "$REMOTE" 'python3 - "$@"' _ "$@"; }

if $do_server; then
  bold "=== Server cleanup ($REMOTE) ==="
  echo "Removing user files and s3cfg..."
  remote_python "$DEPLOY_DIR" "$USER_TO_CLEAN" <<'PYEOF'
from pathlib import Path
import sys

deploy, username = sys.argv[1:3]
home_files = Path.home() / ".config" / "umrs"
paths = [Path(deploy) / "user_files", home_files / "user_files"]
files = [directory / f"{username}{suffix}" for directory in paths for suffix in (".json", ".client.json")]
files.append(home_files / f"s3cfg_{username}")
for path in files:
    try:
        path.unlink()
        print(f"  removed {path}")
    except FileNotFoundError:
        pass
PYEOF

  echo "Cleaning conf_umrs.json..."
  remote_python "$DEPLOY_DIR" "$USER_TO_CLEAN" <<'PYEOF'
import json
import sys

cfg_path = sys.argv[1] + "/conf_umrs.json"
username = sys.argv[2]
with open(cfg_path) as f:
    cfg = json.load(f)
before = list(cfg.get("users", []))
cfg["users"] = [u for u in before if username not in u]
if before != cfg["users"]:
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print("  removed from conf_umrs.json")
else:
    print("  not in conf_umrs.json (already clean)")
PYEOF

  echo "Deleting object-store buckets..."
  remote_python "$S3_ENDPOINT" "$S3_ACCESS_KEY" "$S3_SECRET_KEY" "$S3_REGION" "$bucket_prefix" <<'PYEOF'
import sys
import boto3

endpoint, access_key, secret_key, region, prefix = sys.argv[1:6]
s3 = boto3.client(
    's3',
    endpoint_url=endpoint,
    aws_access_key_id=access_key,
    aws_secret_access_key=secret_key,
    region_name=region,
)
buckets = s3.list_buckets()['Buckets']
targets = [b['Name'] for b in buckets if b['Name'].startswith(prefix)]
if not targets:
    print('  no buckets to delete')
for bname in targets:
    paginator = s3.get_paginator('list_objects_v2')
    for page in paginator.paginate(Bucket=bname):
        for obj in page.get('Contents', []):
            s3.delete_object(Bucket=bname, Key=obj['Key'])
    s3.delete_bucket(Bucket=bname)
    print('  deleted bucket %s' % bname)
PYEOF
  green "Server cleanup done."
fi

if $do_local; then
  bold "=== Local cleanup ==="
  cfg_dir="${XDG_CONFIG_HOME:-$HOME/.config}/umrs"
  for f in \
    "$cfg_dir/users/${USER_TO_CLEAN}.json" \
    "$cfg_dir/users/${USER_TO_CLEAN}.client.json" \
    "$cfg_dir/s3cfg_${USER_TO_CLEAN}"; do
    if [ -f "$f" ]; then
      rm -v "$f"
    else
      dim "  (not found: $f)"
    fi
  done
  pointer="$cfg_dir/current_user_config"
  if [ -f "$pointer" ] && grep -q "$USER_TO_CLEAN" "$pointer" 2>/dev/null; then
    rm -v "$pointer"
    echo "  (pointer reset — run 'umrs login' to re-authenticate)"
  fi
  green "Local cleanup done."
fi

echo ""
bold "Clean state for '$USER_TO_CLEAN'. To re-onboard:"
if $do_server; then
  echo "  1. Server: cd $DEPLOY_DIR && umrs-server admin user add $USER_TO_CLEAN --role user --slurm-account <SLURM_ACCOUNT>"
fi
echo "  2. Client: umrs login --host <HOST> --api-key <TOKEN>"
echo "  3. Add experiences: umrs config import <experience.json>"
echo "  4. Reload: umrs reload"
