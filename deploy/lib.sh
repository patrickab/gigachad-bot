# Shared helpers for the launcher scripts. Source it, do not run it.

# Succeeds when host:port accepts a TCP connection.
port_open() {
    local host="${1%%:*}" port="${1##*:}"
    (exec 3<>"/dev/tcp/$host/$port") 2>/dev/null
}

# Runs `cmd` up to `tries` times, `interval` seconds apart, plus once more at the deadline.
# True as soon as it passes.
wait_until() {
    local tries=$1 interval=$2 attempt
    shift 2
    for ((attempt = 0; attempt < tries; attempt++)); do
        "$@" && return 0
        sleep "$interval"
    done
    "$@"
}

# Prints every descendant of `pid`, deepest first.
descendants() {
    local child
    for child in $(pgrep -P "$1" 2>/dev/null); do
        descendants "$child"
        printf '%s\n' "$child"
    done
}

# Whether `pid` still runs: an exited child its parent has not reaped yet (a zombie) does not.
running() {
    local state
    state=$(ps -o stat= -p "$1" 2>/dev/null) && [[ "$state" != Z* ]]
}

# Waits up to 2 seconds until none of `pids` runs: SIGKILL takes effect asynchronously. The bound keeps a
# process stuck in uninterruptible sleep from hanging the caller.
wait_until_not_running() {
    local pid tick
    for ((tick = 0; tick < 40; tick++)); do
        for pid in "$@"; do
            if running "$pid"; then sleep 0.05; continue 2; fi
        done
        return 0
    done
}

# Stops `pids`: TERM, up to `grace` seconds to exit, then KILL for the rest.
stop_processes() {
    local grace=$1 pid alive tick
    shift
    (($# > 0)) || return 0
    kill -TERM "$@" 2>/dev/null || true
    for ((tick = 0; tick < grace * 4; tick++)); do
        alive=()
        for pid in "$@"; do running "$pid" && alive+=("$pid"); done
        ((${#alive[@]} == 0)) && return 0
        sleep 0.25
    done
    kill -KILL "$@" 2>/dev/null || true
    wait_until_not_running "$@"
}

# Stops `pid` and its descendants: TERM to `pid`, up to `grace` seconds for the whole tree, then KILL for the rest.
stop_tree() {
    local grace=$1 pid tick
    local -a tree alive
    mapfile -t tree < <(descendants "$2"; printf '%s\n' "$2")
    kill -TERM "$2" 2>/dev/null || true
    for ((tick = 0; ; tick++)); do
        alive=()
        for pid in "${tree[@]}"; do running "$pid" && alive+=("$pid"); done
        ((${#alive[@]} == 0)) && return 0
        ((tick < grace * 4)) || break
        sleep 0.25
    done
    printf 'warning: %s did not stop within %ss, killing it\n' "${alive[*]}" "$grace" >&2
    kill -KILL "${alive[@]}" 2>/dev/null || true
    wait_until_not_running "${alive[@]}"
}

# Kills what listens on `port` when it was started from `dir` and no `run*.sh` launcher owns it any more:
# the leftovers of a run that was killed before its cleanup ran. A live stack's processes are left alone.
free_orphaned_port() {
    local port=$1 dir=$2 pid ancestor owned
    for pid in $(ss -Hltnp "sport = :$port" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u); do
        [[ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" == "$dir"* ]] || continue
        owned=false
        ancestor=$pid
        while ancestor=$(ps -o ppid= -p "$ancestor" 2>/dev/null | tr -d ' ') && ((ancestor > 1)); do
            if ps -o args= -p "$ancestor" | grep -qE '(^|[ /])run(-[a-z-]+)?\.sh( |$)'; then owned=true; break; fi
        done
        if [[ "$owned" == false ]]; then
            printf 'Stopping orphaned process %s on port %s\n' "$pid" "$port" >&2
            stop_tree 5 "$pid"
        fi
    done
}

# Repairs a stale development uv.lock, then runs `uv sync --locked` with the given options.
# run.sh syncs once and exports GIGACHAD_DEPS_SYNCED=1, so the scripts it starts skip
# their own sync, which would race it on the shared venv.
sync_python_deps() {
    if [[ -n "${GIGACHAD_DEPS_SYNCED:-}" ]]; then
        return 0
    fi
    local root
    root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    python3 "$root/src/backend/install_deps.py" python-lock "$root"
    uv --directory "$root" sync --locked "$@"
}

# Runs `npm ci` for src/frontend, which deletes and rewrites its node_modules. run.sh does it once up front and
# exports GIGACHAD_FRONTEND_DEPS_INSTALLED=1: LearnHarness's chat-ui pack (tsc from that node_modules) and the
# backend's reloader would otherwise run into the rewrite.
install_frontend_deps() {
    if [[ -n "${GIGACHAD_FRONTEND_DEPS_INSTALLED:-}" ]]; then
        return 0
    fi
    # The frontend imports the deepfocus-ambient submodule's source (src/frontend/packages/deepfocus-ambient)
    git -C "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" submodule update --init
    uv --directory "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" run --no-sync gigachad-install
}

# Packs @gigachad/chat-ui into directory $1 and prints the tarball path (node >= 24 on PATH).
pack_chat_ui() {
    (cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../src/frontend" && node packages/chat-ui/pack.mjs --out "$1")
}

# Installs the bun workspace of the repository root (pi-host and packages/*: one lockfile, one node_modules) when
# node_modules is missing or older than a manifest or the lockfile. pi-host's and the Pi engine's launchers both call
# it: a lock on the root package.json keeps two installs from running at once.
install_workspace_deps() {
    local root lock
    root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    exec {lock}<"$root/package.json"
    flock "$lock"
    if [[ ! -d "$root/node_modules" || "$root/pi-host/package.json" -nt "$root/node_modules" \
        || "$root/package.json" -nt "$root/node_modules" || "$root/bun.lock" -nt "$root/node_modules" ]]; then
        printf 'Installing workspace deps\n'
        (cd -- "$root" && bun install --frozen-lockfile)
        touch "$root/node_modules"
    fi
    exec {lock}<&-
}

# Exports PI_GATEWAY_URL and PI_GATEWAY_TOKEN for an agent engine (t3 or Pi), whose Pi children inherit them to reach
# pi-host's completion gateway like pi-host's own children: the gateway-only token from pi-host's token file, created
# there the way pi-host creates it when missing. As a unit (GIGACHAD_ENV_FILE set) the URL is production's always-on
# pi-host (8301), otherwise ${PI_HOST_PORT:-8300}. The token never enters argv or a log; a replaced one needs an engine
# restart.
export_pi_gateway_environment() {
    local state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/gigachad-bot"
    local token_file="${PI_GATEWAY_TOKEN_FILE:-$state_dir/pi-gateway.token}" port token
    if [[ -n ${GIGACHAD_ENV_FILE+x} ]]; then
        port="${PI_HOST_PORT:-8301}"
    else
        port="${PI_HOST_PORT:-8300}"
    fi
    if [[ ! -s "$token_file" ]]; then
        mkdir -p "$state_dir"
        # Exclusive and 0600 from the first byte, like pi-host's loadToken: whichever starts first creates it, the other reads it.
        (umask 077 && set -o noclobber && printf '%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')" >"$token_file") 2>/dev/null || true
    fi
    # pi-host may have created the file without writing it yet: give it a moment, like its loadToken
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        [[ -s "$token_file" ]] && break
        sleep 0.1
    done
    token="$(<"$token_file")"
    if [[ -z $token ]]; then
        printf 'The gateway token file %s is empty: delete it to create a new token\n' "$token_file" >&2
        return 1
    fi
    export PI_GATEWAY_URL="http://127.0.0.1:$port/v1"
    export PI_GATEWAY_TOKEN="$token"
}

# Loads ~/.secrets into the caller's shell when it exists.
load_secrets() {
    if [[ -f "$HOME/.secrets" ]]; then
        source "$HOME/.secrets"
    fi
}

# Sets pg_host, pg_port and password_var for the development or production PostgreSQL.
postgres_profile() {
    if [[ "$1" == production ]]; then
        pg_host=127.0.0.2 pg_port=5433 password_var=POSTGRES_PASSWORD_PROD
    else
        pg_host=127.0.0.1 pg_port=5432 password_var=POSTGRES_PASSWORD_DEV
    fi
}

# What the chat-ui tarball LearnHarness is built from is made of: only these change learn mode's build.
CHAT_UI_SHIPPED=(
    src/frontend/packages/chat-ui/package.json src/frontend/packages/chat-ui/pack.mjs
    src/frontend/packages/chat-ui/tsconfig.build.json src/frontend/packages/chat-ui/src/learn-protocol.ts
    src/frontend/packages/chat-ui/src/markdown.css src/frontend/packages/chat-ui/src/palette.css
    src/frontend/packages/chat-ui/src/fonts.css src/frontend/packages/chat-ui/src/fonts
)
# Paths whose change restarts learn mode.
LEARN_PATHS=(learnharness-overlay run-learnharness.sh "${CHAT_UI_SHIPPED[@]}")

# Succeeds when the repository path is one of LEARN_PATHS or lies under one.
is_learn_path() {
    local learn_path
    for learn_path in "${LEARN_PATHS[@]}"; do
        [[ $1 == "$learn_path" || $1 == "$learn_path"/* ]] && return 0
    done
    return 1
}

# Reads changed repository paths on stdin, prints each deploy area they need once, in the order
# backend, learn, pi-host. The one kind is `gigachad`.
# A path no rule names needs the backend (fail safe); frontend, docs and tests need nothing (Vercel builds).
deploy_areas() {
    local kind=$1 path backend=false learn=false pi_host=false factory=false
    if [[ $kind != gigachad ]]; then
        printf "deploy_areas: unknown kind %s, expected gigachad\n" "$kind" >&2
        return 2
    fi
    while IFS= read -r path; do
        [[ -z $path ]] && continue
        if is_learn_path "$path"; then
            learn=true
        elif [[ $path == packages/agent-factory/* ]]; then
            factory=true
        elif [[ $path == pi-host/* || $path == packages/* || $path == package.json || $path == bun.lock ]]; then
            pi_host=true
        elif ! is_push_only_path "$path"; then
            backend=true
        fi
    done
    [[ $backend == true ]] && echo backend
    [[ $learn == true ]] && echo learn
    [[ $pi_host == true ]] && echo pi-host
    [[ $factory == true ]] && echo factory
    return 0
}

# Succeeds for a path production does not run: pushing it is its whole deploy.
is_push_only_path() {
    case $1 in
        src/frontend/* | .docs/* | tests/* | factory/* | factory.yaml) return 0 ;;
    esac
    [[ $1 != */* && $1 == *.md ]]
}
