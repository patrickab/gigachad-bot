#!/usr/bin/env bash
# Starts the backend with its PostgreSQL container and its C4, Jupyter and plugin services.
# Usage: run-backend.sh [--prod] [--tailscale]
#
# - Any one of them ending stops the rest and fails the script, only a stop by signal exits 0.
#   Development's PostgreSQL container keeps running
# - Needs POSTGRES_PASSWORD_DEV, with --prod POSTGRES_PASSWORD_PROD (~/.secrets)
# - A caller may set GIGACHAD_UVICORN_WORKERS (--prod), GIGACHAD_SESSION_OWNER_LOGIN and GIGACHAD_PERF_INSTANCE
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$root_dir/deploy/lib.sh"
profile=development
tailscale=false
postgres_started=false
backend_pid=''
c4_pid=''
jupyter_pid=''
plugins_pid=''

usage() {
    printf 'usage: %s [--prod] [--tailscale]\n' "${BASH_SOURCE[0]}" >&2
}

while (($#)); do
    case "$1" in
        --prod)
            profile=production
            ;;
        --tailscale)
            tailscale=true
            ;;
        *)
            usage
            exit 2
            ;;
    esac
    shift
done

if [[ "$profile" == production && "$tailscale" == true ]]; then
    printf '%s\n' '--tailscale is a development-only option' >&2
    exit 2
fi

project="gigachad-dev"
if [[ "$profile" == production ]]; then
    project="gigachad-prod"
fi
host="$(address "$profile" backend host)"
port="$(address "$profile" backend port)"
c4_host="$(address "$profile" c4 host)"
c4_port="$(address "$profile" c4 port)"
postgres_profile "$profile"

compose() {
    docker compose --project-directory "$root_dir" --project-name "$project" "$@"
}

postgres_is_running() {
    local services
    services="$(compose ps --status running --services)"
    [[ $'\n'"$services"$'\n' == *$'\npostgres\n'* ]]
}

# Development's stays up: previews and app slots keep their databases on it, and a quick restart would find it
# still running while the ended run stops it.
stop_postgres() {
    if [[ "$profile" == production && "$postgres_started" == true ]]; then
        printf 'Stopping PostgreSQL container for %s\n' "$profile"
        compose stop postgres || true
    fi
}

# Kills whole trees: a uvicorn worker hung in shutdown would otherwise keep its port.
stop_children() {
    local pid
    # The backend first: its shutdown may still use the others
    if [[ -n "$backend_pid" ]]; then
        stop_tree 10 "$backend_pid"
        wait "$backend_pid" 2>/dev/null || true
    fi
    local -a stops=()
    for pid in "$c4_pid" "$jupyter_pid" "$plugins_pid"; do
        [[ -n "$pid" ]] || continue
        stop_tree 10 "$pid" &
        stops+=($!)
    done
    ((${#stops[@]} == 0)) || wait "${stops[@]}" || true
    backend_pid=''
    c4_pid=''
    jupyter_pid=''
    plugins_pid=''
}

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    stop_children
    stop_postgres
    exit "$status"
}

interrupt() {
    stop_children
    exit 0
}

trap cleanup EXIT
trap interrupt INT TERM

# Prints the development database's URL, its password included when POSTGRES_PASSWORD_DEV is set.
# A subshell: postgres_profile must not move the running profile's pg_host and pg_port.
development_database_url() (
    postgres_profile development
    password="${!password_var:-}"
    # In the environment, not argv, which every user of the host can read.
    encoded_password="$(PASSWORD="$password" python3 -c 'import os, urllib.parse; print(urllib.parse.quote(os.environ["PASSWORD"], safe=""))')"
    printf 'postgresql://%s%s@%s:%s/gigachad' "$(whoami)" "${encoded_password:+:$encoded_password}" "$pg_host" "$pg_port"
)

cd "$root_dir"
load_secrets
source "$root_dir/deploy/load-env.sh"

POSTGRES_PASSWORD="${!password_var:-}"
if [[ -z "$POSTGRES_PASSWORD" ]]; then
    printf 'error: POSTGRES_PASSWORD_%s is required for the managed PostgreSQL container\n' "${profile^^}" >&2
    exit 1
fi
export POSTGRES_PASSWORD
export PGPASSWORD="$POSTGRES_PASSWORD"
export POSTGRES_USER="$(whoami)"
export POSTGRES_HOST="$pg_host"
export POSTGRES_PORT="$pg_port"
export GIGACHAD_DATABASE_URL="postgresql://${POSTGRES_USER}@${pg_host}:${pg_port}/gigachad"

# Previews never touch production's PostgreSQL: their databases are made on the development server.
if [[ "$profile" == production ]]; then
    if [[ -z "${POSTGRES_PASSWORD_DEV:-}" ]]; then
        printf 'warning: POSTGRES_PASSWORD_DEV is not set, previews with a database will fail to connect\n' >&2
    fi
    GIGACHAD_PREVIEW_DATABASE_URL="$(development_database_url)"
    export GIGACHAD_PREVIEW_DATABASE_URL
fi

# Production trusts the login Tailscale Serve injects; development, on loopback only, trusts headerless requests as the
# local user. Set explicitly so an inherited value can never relax production.
# GIGACHAD_SESSION_OWNER_LOGIN owns adopted terminal sessions: production never defaults it, without it none is adopted.
if [[ "$profile" == production ]]; then
    export GIGACHAD_ENV=production
else
    export GIGACHAD_ENV=development
    export GIGACHAD_DEV_USER="$(whoami)"
    export GIGACHAD_SESSION_OWNER_LOGIN="${GIGACHAD_SESSION_OWNER_LOGIN:-$GIGACHAD_DEV_USER}"
fi

postgres_up_pid=''
if ! postgres_is_running; then
    printf 'Starting PostgreSQL container for %s\n' "$profile"
    postgres_started=true
    compose up --detach --wait postgres &
    postgres_up_pid=$!
fi

# Production uses its reviewed environment and never regenerates locks
if [[ "$profile" == development ]]; then
    printf 'Installing backend dependencies\n'
    sync_python_deps
fi
# A unit started at boot has a bare PATH: the factory runners the backend starts need factory, bun, node and pi
export PATH="$root_dir/.venv/bin:$HOME/.local/share/mise/shims:$HOME/.local/bin:/home/linuxbrew/.linuxbrew/bin:$PATH"
# For PDF parsing, in the background and never stopped: the first install takes minutes and only those jobs need it
install_heavy_jobs_deps "$root_dir" || printf 'warning: the environment of PDF parsing was not installed: run in %s: uv sync --locked --project src/heavy_jobs\n' "$root_dir" >&2 &
# The host serves the UI at its own tailnet address: that page is as trusted as the listed ones
if [[ "$profile" == production && -n "${GIGACHAD_CORS_ORIGINS:-}" ]]; then
    tailnet_origin="$(machine_origin)"
    [[ -z "$tailnet_origin" ]] || export GIGACHAD_CORS_ORIGINS="$GIGACHAD_CORS_ORIGINS,$tailnet_origin"
fi
if ! command -v node >/dev/null; then
    printf 'error: node is not on PATH (%s); the C4 service cannot start\n' "$PATH" >&2
    exit 1
fi
# npm's former install would shadow the workspace's packages, and not every checkout has removed it
if [[ -e "$root_dir/src/c4/node_modules/.package-lock.json" ]]; then
    rm -rf "$root_dir/src/c4/node_modules"
fi
install_workspace_deps

export C4_SERVICE_URL="http://$c4_host:$c4_port"
printf 'Starting C4 service on %s\n' "$C4_SERVICE_URL"
C4_SERVICE_HOST="$c4_host" C4_SERVICE_PORT="$c4_port" node "$root_dir/src/c4/server.ts" &
c4_pid=$!
# The *_ready checks end the script when their service died during startup.
c4_ready() {
    curl -sf -o /dev/null "$C4_SERVICE_URL/health" && return 0
    if ! kill -0 "$c4_pid" 2>/dev/null; then
        printf 'error: the C4 service exited during startup\n' >&2
        c4_pid=''
        exit 1
    fi
    return 1
}

# Jupyter runs without reload: kernels outlive backend reloads.
# The sockets' folder is private, and not XDG_RUNTIME_DIR, which tmux and cron shells lack.
socket_dir="$HOME/.local/share/gigachad-bot/run"
mkdir -p "$socket_dir"
chmod 700 "$socket_dir"
export GIGACHAD_JUPYTER_SOCKET="$socket_dir/jupyter-$profile.sock"
printf 'Starting Jupyter service on %s\n' "$GIGACHAD_JUPYTER_SOCKET"
uvicorn backend.jupyter_service:app --app-dir "$root_dir/src" --uds "$GIGACHAD_JUPYTER_SOCKET" --no-access-log &
jupyter_pid=$!
jupyter_ready() {
    curl -sf -o /dev/null --unix-socket "$GIGACHAD_JUPYTER_SOCKET" http://jupyter-service/health && return 0
    if ! kill -0 "$jupyter_pid" 2>/dev/null; then
        printf 'error: the Jupyter service exited during startup\n' >&2
        jupyter_pid=''
        exit 1
    fi
    return 1
}

export GIGACHAD_PLUGINS_SOCKET="$socket_dir/plugins-$profile.sock"
printf 'Starting plugin service on %s\n' "$GIGACHAD_PLUGINS_SOCKET"
uvicorn backend.plugin_service:app --app-dir "$root_dir/src" --uds "$GIGACHAD_PLUGINS_SOCKET" --no-access-log --timeout-graceful-shutdown 3 &
plugins_pid=$!
plugins_ready() {
    curl -sf -o /dev/null --unix-socket "$GIGACHAD_PLUGINS_SOCKET" http://plugin-service/health && return 0
    if ! kill -0 "$plugins_pid" 2>/dev/null; then
        printf 'error: the plugin service exited during startup\n' >&2
        plugins_pid=''
        exit 1
    fi
    return 1
}

# A service that never gets healthy fails the unit: without it the backend answers its routes with errors
if ! wait_until 300 0.1 c4_ready; then
    printf 'error: the C4 service did not become healthy within 30s\n' >&2
    exit 1
fi
if ! wait_until 300 0.1 jupyter_ready; then
    printf 'error: the Jupyter service did not become healthy within 30s\n' >&2
    exit 1
fi
if ! wait_until 300 0.1 plugins_ready; then
    printf 'error: the plugin service did not become healthy within 30s\n' >&2
    exit 1
fi
if [[ -n "$postgres_up_pid" ]] && ! wait "$postgres_up_pid"; then
    printf 'error: the PostgreSQL container did not become healthy\n' >&2
    exit 1
fi

if [[ "$tailscale" == true ]]; then
    printf 'Configuring Tailnet-only HTTPS ingress\n'
    "$root_dir/deploy/tailscale-serve.sh" "$port"
fi

# Set only here: the services started above and what they run must not inherit it
perf_instance=dev
[[ "$profile" != production ]] || perf_instance=production
export GIGACHAD_PERF_INSTANCE="${GIGACHAD_PERF_INSTANCE:-$perf_instance}"

if [[ "$profile" == production ]]; then
    workers="${GIGACHAD_UVICORN_WORKERS:-2}"
    printf 'Starting production backend on http://%s:%s (%s workers)\n' "$host" "$port" "$workers"
    uvicorn src.backend.server:app --host "$host" --port "$port" --workers "$workers" &
else
    printf 'Starting development backend on http://%s:%s\n' "$host" "$port"
    # Only the Python packages: src/ also holds node_modules and build output.
    # Open websockets would hold a reload until the worker is killed, hence the shutdown timeout
    uvicorn src.backend.server:app --host "$host" --port "$port" --reload --reload-dir src/backend --reload-dir src/lib --timeout-graceful-shutdown 1 &
fi
backend_pid=$!

# Failing lets systemd's Restart=on-failure bring them all back together
wait -n "$backend_pid" "$c4_pid" "$jupyter_pid" "$plugins_pid" || true
if ! kill -0 "$backend_pid" 2>/dev/null; then
    status=0
    wait "$backend_pid" || status=$?
    backend_pid=''
    # uvicorn with several workers exits 0 also when their startup failed
    ((status != 0)) || status=1
    printf 'error: the backend exited; failing with status %s so it is restarted\n' "$status" >&2
    exit "$status"
fi
if ! kill -0 "$jupyter_pid" 2>/dev/null; then
    printf 'error: the Jupyter service exited; stopping the backend so it is restarted together\n' >&2
    jupyter_pid=''
    exit 1
fi
if ! kill -0 "$plugins_pid" 2>/dev/null; then
    printf 'error: the plugin service exited; stopping the backend so it is restarted together\n' >&2
    plugins_pid=''
    exit 1
fi
printf 'error: the C4 service exited; stopping the backend so it is restarted together\n' >&2
c4_pid=''
exit 1
