#!/usr/bin/env bash
# Runs this checkout as one of the agent factory's warm preview slots (factory.yaml `preview_slot`).
#
# Usage, from the slot's checkout (never the main checkout):
#   scripts/preview-slot.sh start --port P --database NAME   frontend on 127.0.0.1:P, backend on P+1, until SIGTERM
#   scripts/preview-slot.sh db-create --database NAME         NAME becomes a fresh copy of the template, schema upgraded
#   scripts/preview-slot.sh db-drop --database NAME           drops NAME, connections forced off; absent is success
#   scripts/preview-slot.sh refresh-template                  copies production into the template (daily timer, by hand)
# Every failure ends with a one-line reason on stderr.
#
# Databases, all on the dev PostgreSQL (container gigachad-dev-postgres-1, started when stopped, never stopped):
# - The template `gigachad_slot_template` is production's `gigachad` (pg_dump, read-only, as dev-db-from-prod.sh),
#   restored into `gigachad_slot_template_next` and swapped in under the template lock
#   (`$XDG_STATE_HOME/gigachad-bot/preview-slot-template.lock`). db-create copies under the same lock, so it never sees
#   a missing or half-restored template; a failed refresh leaves the previous template in place
# - A slot database name must match ^[a-z0-9_]{1,40}$ and is never the dev database, postgres, template0/1 or a template
#
# Isolation of `start`: the slot never reaches the owner's dev instance, task previews or production.
# - Only ports P..P+9 on loopback; a block touching 2999, 8001 or 8100-8199 is refused
# - Backend and frontend start from an allowlisted environment (env -i), never the caller's or the env file's secrets
# - Every upstream URL the backend reads points at the dead port P+9 (pi-host, Ollama, LearnHarness, C4, preview gate);
#   MinerU and every provider key stay unset; Jupyter and C4 do not run, so those features answer 503
# - Every state, config, cache, memory and token path lives under `.preview-slot/` (gitignored, survives switches):
#   the backend's defaults would reach ~/Nextcloud, ~/.pi/memory_store, ~/.pi/agent and the dev token files
# - Still shared, as no variable moves them: the home directory itself (host-access login: terminal, files),
#   ~/git for clones and ~/.cache/gigachad/factory-images
#
# Packages come from the main checkout (first `git worktree list` entry): its .venv for Python, its
# src/frontend/node_modules reflink-copied in when missing or made for another package-lock.json, then
# `npm install` when this checkout's lock differs from the main checkout's.
# Works with deploy/lib.sh (stop_tree, load_secrets, postgres_profile), deploy/load-env.sh (the slot's login) and
# lib.db_schema (schema steps).
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root_dir/deploy/lib.sh"

DEV_CONTAINER=gigachad-dev-postgres-1
PROD_CONTAINER=gigachad-prod-postgres-1
TEMPLATE_DATABASE=gigachad_slot_template
TEMPLATE_NEXT_DATABASE=gigachad_slot_template_next
PROTECTED_DATABASES=(gigachad postgres template0 template1 "$TEMPLATE_DATABASE" "$TEMPLATE_NEXT_DATABASE")
DATABASE_NAME_PATTERN='^[a-z0-9_]{1,40}$'
LOCK_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/gigachad-bot"
TEMPLATE_LOCK="$LOCK_DIR/preview-slot-template.lock"
REFRESH_LOCK="$LOCK_DIR/preview-slot-refresh.lock"
TEMPLATE_LOCK_TIMEOUT_SECONDS=60
POSTGRES_READY_TRIES=60
SLOT_DIR="$root_dir/.preview-slot"
PORT_BLOCK_SIZE=10
DEAD_PORT_OFFSET=9
# The owner's dev frontend and backend, and the task previews, as first-last ranges.
RESERVED_PORT_RANGES=(2999-2999 8001-8001 8100-8199)
# Leaves the factory's 10 s between SIGTERM and SIGKILL some margin.
STOP_GRACE_SECONDS=7
FRONTEND_HEAP_MB=4096
postgres_user="$(whoami)"
# Sets pg_host, pg_port and password_var of the dev PostgreSQL.
postgres_profile development

fail() {
    printf 'preview-slot: %s\n' "$*" >&2
    exit 1
}

usage() {
    fail "usage: $0 start --port P --database NAME | db-create --database NAME | db-drop --database NAME | refresh-template"
}

dev_psql() {
    docker exec -e PGOPTIONS='-c client_min_messages=warning' "$DEV_CONTAINER" psql -U "$postgres_user" -d postgres -v ON_ERROR_STOP=1 -qtA "$@"
}

database_exists() {
    [[ "$(dev_psql -c "SELECT 1 FROM pg_database WHERE datname = '$1'")" == 1 ]]
}

validate_database_name() {
    local protected
    [[ "$1" =~ $DATABASE_NAME_PATTERN ]] || fail "database name '$1' does not match $DATABASE_NAME_PATTERN"
    for protected in "${PROTECTED_DATABASES[@]}"; do
        [[ "$1" != "$protected" ]] || fail "database name '$1' is reserved"
    done
}

validate_port_block() {
    [[ "$1" =~ ^[0-9]+$ ]] || fail "port '$1' is no number"
    local range first last block_last=$(($1 + PORT_BLOCK_SIZE - 1))
    ((block_last <= 65535 && $1 >= 1024)) || fail "port block $1-$block_last lies outside 1024-65535"
    for range in "${RESERVED_PORT_RANGES[@]}"; do
        first=${range%-*} last=${range#*-}
        ((block_last < first || $1 > last)) || fail "port block $1-$block_last overlaps reserved ports $range"
    done
}

ensure_dev_postgres() {
    local is_running
    is_running="$(docker inspect -f '{{.State.Running}}' "$DEV_CONTAINER" 2>/dev/null)" ||
        fail "container $DEV_CONTAINER does not exist: start the dev stack once (run-backend.sh)"
    [[ "$is_running" == true ]] || docker start "$DEV_CONTAINER" >/dev/null
    wait_until "$POSTGRES_READY_TRIES" 0.5 docker exec "$DEV_CONTAINER" pg_isready -q -U "$postgres_user" ||
        fail "the dev PostgreSQL in $DEV_CONTAINER does not accept connections"
}

# Runs "$@" holding the template lock, so a copy never meets a template swap.
with_template_lock() {
    mkdir -p "$LOCK_DIR"
    (
        flock -w "$TEMPLATE_LOCK_TIMEOUT_SECONDS" 9 || fail "template lock $TEMPLATE_LOCK is still held after ${TEMPLATE_LOCK_TIMEOUT_SECONDS}s"
        "$@"
    ) 9>"$TEMPLATE_LOCK"
}

dev_database_url() {
    printf 'postgresql://%s@%s:%s/%s' "$postgres_user" "$pg_host" "$pg_port" "$1"
}

dev_postgres_password() {
    load_secrets
    [[ -n "${!password_var:-}" ]] || fail "$password_var is missing from ~/.secrets"
    printf '%s' "${!password_var}"
}

main_checkout() {
    git -C "$root_dir" worktree list --porcelain | sed -n '1s/^worktree //p'
}

swap_in_template() {
    dev_psql -c "DROP DATABASE IF EXISTS $TEMPLATE_DATABASE WITH (FORCE)" \
        -c "ALTER DATABASE $TEMPLATE_NEXT_DATABASE RENAME TO $TEMPLATE_DATABASE"
}

drop_template_next() {
    dev_psql -c "DROP DATABASE IF EXISTS $TEMPLATE_NEXT_DATABASE WITH (FORCE)" || true
}

refresh_template() {
    local refresh_fd started=$SECONDS
    mkdir -p "$LOCK_DIR"
    exec {refresh_fd}>"$REFRESH_LOCK"
    flock -n "$refresh_fd" || fail "another refresh-template is running"
    ensure_dev_postgres
    dev_psql -c "DROP DATABASE IF EXISTS $TEMPLATE_NEXT_DATABASE WITH (FORCE)" -c "CREATE DATABASE $TEMPLATE_NEXT_DATABASE"
    trap drop_template_next EXIT
    docker exec "$PROD_CONTAINER" pg_dump -U "$postgres_user" -d gigachad -Fc |
        docker exec -i "$DEV_CONTAINER" pg_restore -U "$postgres_user" -d "$TEMPLATE_NEXT_DATABASE" --no-owner --exit-on-error ||
        fail "copying production into $TEMPLATE_NEXT_DATABASE failed, the previous template stays"
    # No session may connect to the template: CREATE DATABASE ... TEMPLATE refuses a template with connections.
    dev_psql -c "ALTER DATABASE $TEMPLATE_NEXT_DATABASE WITH ALLOW_CONNECTIONS false"
    with_template_lock swap_in_template
    trap - EXIT
    printf 'template %s refreshed in %ss\n' "$TEMPLATE_DATABASE" $((SECONDS - started))
}

copy_template() {
    database_exists "$TEMPLATE_DATABASE" ||
        fail "template $TEMPLATE_DATABASE does not exist yet: run scripts/preview-slot.sh refresh-template"
    # FILE_COPY copies the files instead of logging every page: seconds instead of minutes for the ~1.7 GB template.
    dev_psql -c "DROP DATABASE IF EXISTS $1 WITH (FORCE)" \
        -c "CREATE DATABASE $1 TEMPLATE $TEMPLATE_DATABASE STRATEGY FILE_COPY"
}

db_create() {
    local database=$1 started=$SECONDS python
    validate_database_name "$database"
    python="$(main_checkout)/.venv/bin/python"
    ensure_dev_postgres
    with_template_lock copy_template "$database"
    PGPASSWORD="$(dev_postgres_password)" PYTHONPATH="$root_dir/src" \
        "$python" -m lib.db_schema upgrade --database-url "$(dev_database_url "$database")" >/dev/null ||
        fail "schema upgrade of $database failed"
    printf 'database %s created in %ss\n' "$database" $((SECONDS - started))
}

db_drop() {
    validate_database_name "$1"
    ensure_dev_postgres
    dev_psql -c "DROP DATABASE IF EXISTS $1 WITH (FORCE)"
}

# Brings src/frontend/node_modules to this checkout's package-lock.json, from the main checkout's copy.
prepare_node_modules() {
    local main=$1
    local node_modules="$root_dir/src/frontend/node_modules"
    local lock="$root_dir/src/frontend/package-lock.json"
    local marker="$SLOT_DIR/node_modules.lock-sha256"
    local wanted stage
    mkdir -p "$SLOT_DIR"
    wanted="$(sha256sum <"$lock" | cut -d' ' -f1)"
    if [[ -d "$node_modules" && -f "$marker" && "$(<"$marker")" == "$wanted" ]]; then
        return 0
    fi
    rm -rf "$node_modules" "$marker"
    # Copied under a gitignored name first, so an interrupted copy never passes for a whole one.
    stage="$node_modules.partial"
    rm -rf "$stage"
    cp -a --reflink=auto "$main/src/frontend/node_modules" "$stage"
    mv "$stage" "$node_modules"
    if ! cmp -s "$lock" "$main/src/frontend/package-lock.json"; then
        (cd "$root_dir/src/frontend" && PATH="$main/.venv/bin:$PATH" npm install --no-save --ignore-scripts --prefer-offline --no-audit --no-fund) ||
            fail "npm install for this checkout's package-lock.json failed"
    fi
    printf '%s\n' "$wanted" >"$marker"
}

slot_login() {
    (
        source "$root_dir/deploy/load-env.sh"
        printf '%s' "${GIGACHAD_PREVIEW_SLOT_LOGIN:-$(whoami)}"
    )
}

backend_pid=''
frontend_pid=''

stop_children() {
    local pid
    local -a stoppers=()
    for pid in "$backend_pid" "$frontend_pid"; do
        [[ -n "$pid" ]] || continue
        stop_tree "$STOP_GRACE_SECONDS" "$pid" &
        stoppers+=("$!")
    done
    ((${#stoppers[@]} == 0)) || wait "${stoppers[@]}" 2>/dev/null || true
    backend_pid=''
    frontend_pid=''
}

start() {
    local port=$1 database=$2 main python login password dead_url
    validate_port_block "$port"
    validate_database_name "$database"
    main="$(main_checkout)"
    [[ "$main" != "$root_dir" ]] || fail "refusing to run a slot in the main checkout $main"
    python="$main/.venv/bin/python"
    [[ -x "$python" ]] || fail "$python is missing: the main checkout has no .venv"
    # A runner killed before its cleanup leaves e.g. uvicorn's worker holding a port: stop what this checkout left.
    free_orphaned_port "$port" "$root_dir"
    free_orphaned_port $((port + 1)) "$root_dir"
    ensure_dev_postgres
    prepare_node_modules "$main"
    login="$(slot_login)"
    password="$(dev_postgres_password)"
    dead_url="http://127.0.0.1:$((port + DEAD_PORT_OFFSET))"

    local state="$SLOT_DIR/state" config="$SLOT_DIR/config" cache="$SLOT_DIR/cache"
    mkdir -p "$state" "$config" "$cache" "$SLOT_DIR/data" "$SLOT_DIR/memory" "$SLOT_DIR/memory-store" \
        "$SLOT_DIR/jupyter" "$SLOT_DIR/pi-agent" "$SLOT_DIR/learnharness"
    local -a common_env=(
        "PATH=$main/.venv/bin:/usr/local/bin:/usr/bin:/bin" "HOME=$HOME" "USER=$USER" "LANG=${LANG:-C.UTF-8}"
        "XDG_STATE_HOME=$state" "XDG_CONFIG_HOME=$config" "XDG_CACHE_HOME=$cache"
    )
    local -a backend_env=(
        "${common_env[@]}"
        GIGACHAD_ENV=development "GIGACHAD_DEV_USER=$login"
        "GIGACHAD_DATABASE_URL=$(dev_database_url "$database")" "PGPASSWORD=$password"
        "GIGACHAD_PI_HOST_URL=$dead_url" "OLLAMA_BASE_URL=$dead_url" "GIGACHAD_LEARNHARNESS_URL=$dead_url"
        "C4_SERVICE_URL=$dead_url" "GIGACHAD_PREVIEW_URL=$dead_url"
        "GIGACHAD_BASE_DIR=$SLOT_DIR/data" "GIGACHAD_MEMORY_DIR=$SLOT_DIR/memory"
        "MEMORY_STORE_ROOT=$SLOT_DIR/memory-store" "PI_CODING_AGENT_DIR=$SLOT_DIR/pi-agent"
        "GIGACHAD_LEARNHARNESS_HOME=$SLOT_DIR/learnharness"
        "GIGACHAD_JUPYTER_HOME=$SLOT_DIR/jupyter" "GIGACHAD_JUPYTER_SOCKET=$SLOT_DIR/jupyter.sock"
        "PI_HOST_TOKEN_FILE=$SLOT_DIR/pi-host.token" "PI_GATEWAY_TOKEN_FILE=$SLOT_DIR/pi-gateway.token"
    )
    local -a frontend_env=(
        "${common_env[@]}"
        "NEXT_PUBLIC_API_BASE=http://127.0.0.1:$((port + 1))/api" NEXT_TELEMETRY_DISABLED=1
        "NODE_OPTIONS=--max-old-space-size=$FRONTEND_HEAP_MB"
    )

    trap 'stop_children; exit 0' TERM INT
    trap stop_children EXIT
    cd "$root_dir"
    # The lifespan applies schema steps, so a switch that adds one reloads the backend into an upgrade.
    env -i "${backend_env[@]}" "$python" -m uvicorn src.backend.server:app --host 127.0.0.1 --port $((port + 1)) \
        --reload --reload-dir src/backend --reload-dir src/lib --reload-dir db/schema --reload-include '*.sql' \
        --timeout-graceful-shutdown 3 &
    backend_pid=$!
    (cd src/frontend && exec env -i "${frontend_env[@]}" node_modules/.bin/next dev --turbopack -H 127.0.0.1 -p "$port") &
    frontend_pid=$!

    wait -n "$backend_pid" "$frontend_pid" || true
    local exited=frontend
    running "$backend_pid" || exited=backend
    # Stopped before the reason is printed, so their shutdown output never follows it.
    stop_children
    fail "the $exited exited, slot stopped"
}

# Reads `--database NAME` (and `--port P` for start) into the globals of the same name.
parse_options() {
    port='' database=''
    while (($#)); do
        case "$1" in
            --port) port=${2:-} ;;
            --database) database=${2:-} ;;
            *) usage ;;
        esac
        shift 2 || usage
    done
    [[ -n "$database" ]] || usage
}

command=${1:-}
(($#)) && shift
case "$command" in
    start)
        parse_options "$@"
        [[ -n "$port" ]] || usage
        start "$port" "$database"
        ;;
    db-create)
        parse_options "$@"
        db_create "$database"
        ;;
    db-drop)
        parse_options "$@"
        db_drop "$database"
        ;;
    refresh-template)
        (($# == 0)) || usage
        refresh_template
        ;;
    *) usage ;;
esac
