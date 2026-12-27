#!/usr/bin/env bash
# Starts the backend (development or --prod) with its PostgreSQL container, C4 service, Jupyter service and plugin service; any one
# ending stops the rest, except development's PostgreSQL container, which keeps running, and fails the script. Only a stop by
# signal exits 0. Used by run.sh and gigachad-bot.service.
# Also installs the environment of src/heavy_jobs, in the background: a failure is a warning.
# Sources deploy/lib.sh and deploy/load-env.sh.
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

# Only production's: the previews and app slots of either profile keep their databases on the development server, and
# a quick restart would find it still running while the ended run stops it.
stop_postgres() {
    if [[ "$profile" == production && "$postgres_started" == true ]]; then
        printf 'Stopping PostgreSQL container for %s\n' "$profile"
        compose stop postgres || true
    fi
}

# Asks each child to stop, and kills whatever is left of its tree after 10s. uvicorn's
# worker holds the port itself, and one hung in shutdown would otherwise keep it, with
# or without its reloader, until killed by hand.
stop_children() {
    local pid
    # The backend first, its shutdown may still use the others, which then stop side by side.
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

# Production sits behind Tailscale Serve, which injects the requesting login.
# Development binds loopback only, so headerless requests are trusted as the
# local user. Set explicitly so an inherited value can never relax production.
# The session sweep (src/lib/threads/factory_sessions.py) runs in both profiles and adopts settled terminal sessions.
# GIGACHAD_SESSION_OWNER_LOGIN is whose threads adopted sessions become. Development defaults it to the dev user;
# production passes through what its environment file sets and never defaults it: without it nothing is adopted there.
if [[ "$profile" == production ]]; then
    export GIGACHAD_ENV=production
else
    export GIGACHAD_ENV=development
    export GIGACHAD_DEV_USER="$(whoami)"
    export GIGACHAD_SESSION_OWNER_LOGIN="${GIGACHAD_SESSION_OWNER_LOGIN:-$GIGACHAD_DEV_USER}"
fi

# PostgreSQL comes up in the background while the services below start, the backend waits for it.
postgres_up_pid=''
if ! postgres_is_running; then
    printf 'Starting PostgreSQL container for %s\n' "$profile"
    postgres_started=true
    compose up --detach --wait postgres &
    postgres_up_pid=$!
fi

# Repair manifest/lock drift only in development, then install strictly from the lock.
# Production uses its reviewed deployment environment and never regenerates locks.
if [[ "$profile" == development ]]; then
    printf 'Installing backend dependencies\n'
    sync_python_deps
fi
# A user unit started at boot has systemd's bare PATH, without the mise shims node lives behind. The backend runs the
# factory CLI (src/lib/factory_client/factory_cli.py), whose runners inherit this PATH: it needs ~/.local/bin/factory, bun (linuxbrew)
# and pi (mise), as genai-host's unit gives them.
export PATH="$root_dir/.venv/bin:$HOME/.local/share/mise/shims:$HOME/.local/bin:/home/linuxbrew/.linuxbrew/bin:$PATH"
# The environment of PDF parsing and deep research. In the background and never stopped here: its first install downloads
# for minutes, and without it only those jobs fail.
install_heavy_jobs_deps "$root_dir" || printf 'warning: the environment of PDF parsing and deep research was not installed: run in %s: uv sync --locked --project src/heavy_jobs\n' "$root_dir" >&2 &
# The host serves the UI at its own tailnet address (src/backend/ui.py): that page is as trusted as the listed ones.
if [[ "$profile" == production && -n "${GIGACHAD_CORS_ORIGINS:-}" ]]; then
    tailnet_origin="$(machine_origin)"
    [[ -z "$tailnet_origin" ]] || export GIGACHAD_CORS_ORIGINS="$GIGACHAD_CORS_ORIGINS,$tailnet_origin"
fi
if ! command -v node >/dev/null; then
    printf 'error: node is not on PATH (%s); the C4 service cannot start\n' "$PATH" >&2
    exit 1
fi
# The C4 service's packages are the root workspace's. A checkout from before it joined still has npm's own copy (npm leaves
# .package-lock.json), which Node would take first.
if [[ -e "$root_dir/src/c4/node_modules/.package-lock.json" ]]; then
    rm -rf "$root_dir/src/c4/node_modules"
fi
install_workspace_deps

# The C4 service parses and edits LikeC4 sources for the architecture routes.
# Loopback only, stateless, owned by this script's lifetime.
export C4_SERVICE_URL="http://$c4_host:$c4_port"
printf 'Starting C4 service on %s\n' "$C4_SERVICE_URL"
C4_SERVICE_HOST="$c4_host" C4_SERVICE_PORT="$c4_port" node "$root_dir/src/c4/server.ts" &
c4_pid=$!
# True once the C4 service answers its health check, and exits when it died during startup.
c4_ready() {
    curl -sf -o /dev/null "$C4_SERVICE_URL/health" && return 0
    if ! kill -0 "$c4_pid" 2>/dev/null; then
        printf 'error: the C4 service exited during startup\n' >&2
        c4_pid=''
        exit 1
    fi
    return 1
}

# The Jupyter service runs the one Jupyter Server and the notebooks' kernels every backend worker shares
# (src/backend/jupyter_service.py). One process, no reload: kernels outlive backend reloads, not this script.
# Its Unix socket sits in a folder only this user can enter (XDG_RUNTIME_DIR is missing in tmux and cron shells).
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

# The plugin service runs the servers of the project plugins for every backend worker (src/backend/plugin_service.py),
# on a socket next to the Jupyter service's. One process, no reload.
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

# They start side by side and the backend waits for each: it answers 503 on every architecture route while the
# C4 service is down, so one that never gets healthy fails the unit.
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

# Which instance's performance records the backend writes. Only here: the services above and what they run must not inherit it.
perf_instance=dev
[[ "$profile" != production ]] || perf_instance=production
export GIGACHAD_PERF_INSTANCE="${GIGACHAD_PERF_INSTANCE:-$perf_instance}"

if [[ "$profile" == production ]]; then
    workers="${GIGACHAD_UVICORN_WORKERS:-2}"
    printf 'Starting production backend on http://%s:%s (%s workers)\n' "$host" "$port" "$workers"
    uvicorn src.backend.server:app --host "$host" --port "$port" --workers "$workers" &
else
    printf 'Starting development backend on http://%s:%s\n' "$host" "$port"
    # Watch only Python packages: src/ also holds frontend/ and c4/ with node_modules and .next build output.
    # Open websockets (editor file watches, terminals) would hold a reload until the worker is killed
    uvicorn src.backend.server:app --host "$host" --port "$port" --reload --reload-dir src/backend --reload-dir src/lib --timeout-graceful-shutdown 1 &
fi
backend_pid=$!

# Any process ending takes the others down with it and fails the script, so systemd's Restart=on-failure
# brings them all back instead of leaving a backend without its C4, Jupyter or plugin service.
wait -n "$backend_pid" "$c4_pid" "$jupyter_pid" "$plugins_pid" || true
if ! kill -0 "$backend_pid" 2>/dev/null; then
    status=0
    wait "$backend_pid" || status=$?
    backend_pid=''
    # uvicorn with several workers exits 0 also when their startup failed. A wanted stop never gets here, it ends in interrupt.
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
