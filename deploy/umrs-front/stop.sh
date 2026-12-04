#!/usr/bin/env bash
# Stop external-configured UMRS front-end services; infrastructure is optional.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    cat <<'EOF'
Usage: ./stop.sh [--server|--all|--clean]
Requires UMRS_FRONT_CLUSTERS=service-a,service-b,... and an explicit
UMRS_FRONT_COMPOSE_FILE (usually both from .env).
Container names are derived as umrs-server-<cluster>. No production inventory
is embedded. --clean still refuses bind-backed persistent volumes.
EOF
}
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
case "${1:-}" in ""|--server|--all|--clean) ;; *) usage >&2; exit 2 ;; esac

if [[ -z "${XDG_RUNTIME_DIR:-}" ]]; then
    XDG_RUNTIME_DIR="/run/user/$(id -u)"
    export XDG_RUNTIME_DIR
fi
SCRIPT_DIR="$(pwd)"
if [[ -f .env && ( -z "${UMRS_FRONT_COMPOSE_FILE:-}" || -z "${UMRS_FRONT_CLUSTERS:-}" ) ]]; then
    # Read only the two non-secret settings needed here; do not dump .env.
    mapfile -t _front_config < <(
        set +u
        # shellcheck source=/dev/null
        source .env
        printf '%s\n' "${UMRS_FRONT_COMPOSE_FILE:-}" "${UMRS_FRONT_CLUSTERS:-}" "end"
    )
    UMRS_FRONT_COMPOSE_FILE="${UMRS_FRONT_COMPOSE_FILE:-${_front_config[0]}}"
    UMRS_FRONT_CLUSTERS="${UMRS_FRONT_CLUSTERS:-${_front_config[1]}}"
fi
COMPOSE_FILE="${UMRS_FRONT_COMPOSE_FILE:?set UMRS_FRONT_COMPOSE_FILE explicitly}"
COMPOSE_ARGS=(--project-directory "$SCRIPT_DIR" -f "$COMPOSE_FILE")

if [[ -z "${UMRS_FRONT_CLUSTERS:-}" ]]; then
    echo "ERROR: set UMRS_FRONT_CLUSTERS to a comma-separated external cluster list" >&2
    exit 2
fi
SERVER_CONTAINERS=()
declare -A _seen_clusters=()
IFS=',' read -r -a _clusters <<<"${UMRS_FRONT_CLUSTERS}"
for cluster in "${_clusters[@]}"; do
    [[ "$cluster" =~ ^[a-z][a-z0-9-]*$ ]] || {
        echo "ERROR: invalid cluster service label '$cluster'" >&2
        exit 2
    }
    [[ -z "${_seen_clusters[$cluster]+set}" ]] || {
        echo "ERROR: duplicate cluster '$cluster' in UMRS_FRONT_CLUSTERS" >&2
        exit 2
    }
    _seen_clusters[$cluster]=1
    SERVER_CONTAINERS+=("umrs-server-${cluster}")
done
[[ ${#SERVER_CONTAINERS[@]} -gt 0 ]] || {
    echo "ERROR: UMRS_FRONT_CLUSTERS is empty" >&2
    exit 2
}

echo "Stopping UMRS server containers..."
if [[ -f "$COMPOSE_FILE" ]]; then
    podman compose "${COMPOSE_ARGS[@]}" stop "${SERVER_CONTAINERS[@]}" 2>/dev/null || true
    podman compose "${COMPOSE_ARGS[@]}" rm -f "${SERVER_CONTAINERS[@]}" 2>/dev/null || true
else
    podman stop "${SERVER_CONTAINERS[@]}" 2>/dev/null || true
    podman rm -f "${SERVER_CONTAINERS[@]}" 2>/dev/null || true
fi

# Stop legacy native PID-managed servers for declared clusters only.
for cluster in "${_clusters[@]}"; do
    pidfile="server-${cluster}.pid"
    [[ -f "$pidfile" ]] || continue
    pid="$(cat "$pidfile")"
    name="${pidfile%.pid}"
    if kill -0 "$pid" 2>/dev/null; then
        echo "  Stopping legacy $name (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
done

echo "  Stopping auxiliary containers..."
for container in umrs-rag umrs-docmodels; do
    podman stop "$container" 2>/dev/null || true
    podman rm -f "$container" 2>/dev/null || true
done
if [[ -f "rag-service.pid" ]]; then
    pid="$(cat "rag-service.pid")"
    if kill -0 "$pid" 2>/dev/null; then
        echo "  Stopping legacy native rag-service (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "rag-service.pid"
fi

if [[ "${1:-}" == "--server" ]]; then
    echo "Server-only stop — infrastructure containers and tunnels left running."
    exit 0
fi

echo "Stopping reverse tunnels..."
for cluster in "${_clusters[@]}"; do
    for tunnel_kind in s3 minio; do
        pidfile="${cluster}-${tunnel_kind}-reverse-tunnel.pid"
        [[ -f "$pidfile" ]] || continue
        pid="$(cat "$pidfile")"
        name="${pidfile%.pid}"
        if kill -0 "$pid" 2>/dev/null; then
            echo "  Stopping $name (PID $pid)..."
            kill "$pid" 2>/dev/null || true
            sleep 1
            kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
        fi
        rm -f "$pidfile"
    done
done

case "${1:-}" in
    --all)
        echo "Stopping infrastructure containers..."
        if [[ -f "$COMPOSE_FILE" ]]; then
            podman compose "${COMPOSE_ARGS[@]}" down 2>/dev/null || true
        else
            podman stop umrs-postgres umrs-seaweedfs umrs-minio 2>/dev/null || true
        fi
        ;;
    --clean)
        echo "Stopping all containers and removing volumes..."
        for volume in umrs_pg_data umrs_s3_data umrs_minio_data; do
            options="$(podman volume inspect "$volume" --format '{{.Options}}' 2>/dev/null || true)"
            if [[ "$options" == *device:* ]]; then
                echo "ERROR: volume '$volume' is bind-backed outside the podman store:" >&2
                echo "         $options" >&2
                echo "       Refusing --clean. Use --all or explicitly remove the backing data." >&2
                exit 1
            fi
        done
        if [[ -f "$COMPOSE_FILE" ]]; then
            podman compose "${COMPOSE_ARGS[@]}" down -v 2>/dev/null || true
        else
            podman stop umrs-postgres umrs-seaweedfs umrs-minio 2>/dev/null || true
            podman rm -f umrs-postgres umrs-seaweedfs umrs-minio 2>/dev/null || true
            podman volume rm umrs_pg_data umrs_s3_data umrs_minio_data 2>/dev/null || true
        fi
        ;;
    "")
        echo "Infrastructure containers left running (use --all to stop them too)"
        ;;
esac
echo "Done."
