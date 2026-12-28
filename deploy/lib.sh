# Shared helpers for the launcher, deploy and check scripts. Source it, do not run it.

# Prints `<host>:<port>` of an entry in deploy/addresses.json, or its `host` or `port` alone. Fails on an unknown name.
# Usage: address <development|production|shared> <entry> [host|port]
address() {
    python3 - "$(dirname -- "${BASH_SOURCE[0]}")/addresses.json" "$@" <<'PYTHON'
import json
import sys

file, *names = sys.argv[1:]
if len(names) not in (2, 3) or names[2:] not in ([], ["host"], ["port"]):
    sys.exit("usage: address <development|production|shared> <entry> [host|port]")
section, entry, *part = names

with open(file, encoding="utf-8") as addresses_file:
    addresses = json.load(addresses_file)
if section not in ("development", "production", "shared") or entry not in addresses[section]:
    sys.exit(f"address: no entry {section} {entry} in {file}")

found = addresses[section][entry]
print(found[part[0]] if part else f"{found['host']}:{found['port']}")
PYTHON
}

# Prints this machine's own address in the tailnet, `https://<name>.<tailnet>`, nothing without a tailnet. Unreadable
# machine settings print only a warning to stderr and succeed: a service starts without them.
machine_origin() {
    local settings name tailnet
    settings="$(dirname -- "${BASH_SOURCE[0]}")/../scripts/machine-settings.sh"
    if ! name="$("$settings" get name)" || ! tailnet="$("$settings" get tailnet)"; then
        printf "warning: this machine's own address is not trusted until a restart, its settings cannot be read\n" >&2
        return 0
    fi
    [[ -z "$tailnet" ]] || printf 'https://%s.%s\n' "$name" "$tailnet"
}

state_dir() {
    printf '%s\n' "${XDG_STATE_HOME:-$HOME/.local/state}/gigachad-bot"
}

pi_agent_dir() {
    local folder="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"
    # Pi expands a leading `~` in the variable
    if [[ $folder == "~" || $folder == "~/"* ]]; then
        folder="$HOME${folder:1}"
    fi
    printf '%s\n' "$folder"
}

port_open() {
    local host="${1%%:*}" port="${1##*:}"
    (exec 3<>"/dev/tcp/$host/$port") 2>/dev/null
}

# Retries a command until it succeeds: wait_until <tries> <interval_seconds> <command...>
wait_until() {
    local tries=$1 interval_seconds=$2 attempt
    shift 2
    for ((attempt = 0; attempt < tries; attempt++)); do
        "$@" && return 0
        sleep "$interval_seconds"
    done
    "$@"
}

# Deepest first.
descendants() {
    ps -eo pid=,ppid= | awk -v root="$1" '
        { children[$2] = children[$2] " " $1 }
        function walk(pid, list, count, i) {
            count = split(children[pid], list, " ")
            for (i = 1; i <= count; i++) { walk(list[i]); print list[i] }
        }
        END { walk(root) }'
}

# A zombie (exited, not yet reaped) does not count as running.
running() {
    local stat
    { read -r stat <"/proc/$1/stat"; } 2>/dev/null || return 1
    stat=${stat##*) }  # the state follows the command name, which may hold spaces and brackets
    [[ "$stat" != Z* ]]
}

# SIGKILL takes effect asynchronously. Gives up after 2 s: a process in uninterruptible sleep must not hang the caller.
wait_until_not_running() {
    local pid tick
    for ((tick = 0; tick < 40; tick++)); do
        for pid in "$@"; do
            if running "$pid"; then sleep 0.05; continue 2; fi
        done
        return 0
    done
}

# TERM, then KILL for what still runs after the grace: stop_processes <grace_seconds> <pid...>
stop_processes() {
    local grace_seconds=$1 pid alive tick
    shift
    (($# > 0)) || return 0
    kill -TERM "$@" 2>/dev/null || true
    for ((tick = 0; tick < grace_seconds * 4; tick++)); do
        alive=()
        for pid in "$@"; do running "$pid" && alive+=("$pid"); done
        ((${#alive[@]} == 0)) && return 0
        sleep 0.25
    done
    kill -KILL "$@" 2>/dev/null || true
    wait_until_not_running "$@"
}

# TERM to the root alone, then KILL for what of its tree still runs after the grace: stop_tree <grace_seconds> <root_pid>
stop_tree() {
    local grace_seconds=$1 root_pid=$2 pid tick
    local -a tree alive
    mapfile -t tree < <(descendants "$root_pid"; printf '%s\n' "$root_pid")
    kill -TERM "$root_pid" 2>/dev/null || true
    for ((tick = 0; ; tick++)); do
        alive=()
        for pid in "${tree[@]}"; do running "$pid" && alive+=("$pid"); done
        ((${#alive[@]} == 0)) && return 0
        ((tick < grace_seconds * 4)) || break
        sleep 0.25
    done
    printf 'warning: %s did not stop within %ss, killing it\n' "${alive[*]}" "$grace_seconds" >&2
    kill -KILL "${alive[@]}" 2>/dev/null || true
    wait_until_not_running "${alive[@]}"
}

# Kills what listens on `port` when it was started from `dir` and no `run*.sh` launcher owns it any more.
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
# Does nothing under GIGACHAD_DEPS_SYNCED: the caller synced, and a second sync would race on the shared venv.
sync_python_deps() {
    if [[ -n "${GIGACHAD_DEPS_SYNCED:-}" ]]; then
        return 0
    fi
    local root
    root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    python3 "$root/src/backend/install_deps.py" python-lock "$root"
    uv --directory "$root" sync --locked "$@"
}

install_heavy_jobs_deps() {
    local checkout_root=$1
    (cd -- "$checkout_root" && uv sync --locked --project src/heavy_jobs)
}

# Installs src/frontend's packages unless they are current, under the packages.lock that copies of node_modules wait for.
install_frontend_deps() {
    local root
    root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    # The frontend imports the deepfocus-ambient submodule's source
    git -C "$root" submodule update --init
    flock "$(git -C "$root" rev-parse --absolute-git-dir)/packages.lock" uv --directory "$root" run --no-sync gigachad-install
}

# Runs an install into a checkout's node_modules under its packages.lock, which copies of them (factory.yaml) wait for.
# A worktree has its own lock: production's launchers never wait for the deploy that restarts them.
# Usage: hold_workspace_packages <root> <command...>
hold_workspace_packages() {
    local root=$1 git_folder
    shift
    # Nobody copies the packages of a checkout without git.
    if ! git_folder="$(git -C "$root" rev-parse --absolute-git-dir 2>/dev/null)"; then
        "$@"
        return
    fi
    flock "$git_folder/packages.lock" "$@"
}

# Installs the root's bun workspace when node_modules is missing or older than a manifest or the lockfile.
# Callers running at once install one after the other.
install_workspace_deps() {
    local root lock
    root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    exec {lock}<"$root/package.json"
    flock "$lock"
    if [[ ! -d "$root/node_modules" || "$root/genai-host/package.json" -nt "$root/node_modules" \
        || "$root/package.json" -nt "$root/node_modules" || "$root/bun.lock" -nt "$root/node_modules" ]]; then
        printf 'Installing workspace deps\n'
        (cd -- "$root" && hold_workspace_packages "$root" bun install --frozen-lockfile)
        touch "$root/node_modules"
    fi
    exec {lock}<&-
}

# Call it after deploy/load-env.sh, which leaves exported variables alone.
export_zettelkasten_root() {
    export ZK_ROOT="${ZK_ROOT:-$HOME/zettelkasten}"
}

# Exports PI_GATEWAY_URL and PI_GATEWAY_TOKEN for the Pi engine, whose Pi children inherit them to reach
# genai-host's completion gateway like genai-host's own children: the gateway-only token from genai-host's token file, created
# there the way genai-host creates it when missing. As a unit (GIGACHAD_ENV_FILE set) the URL is production's always-on
# genai-host, otherwise development's; GENAI_HOST_PORT overrides the port of either. The token never enters argv or a log; a
# replaced one needs an engine restart.
export_pi_gateway_environment() {
    local profile=development state_dir token_file host port token
    if [[ -n ${GIGACHAD_ENV_FILE+x} ]]; then
        profile=production
    fi
    host="$(address "$profile" genaiHost host)" || return
    port="${GENAI_HOST_PORT:-$(address "$profile" genaiHost port)}" || return
    state_dir="$(state_dir)"
    token_file="${PI_GATEWAY_TOKEN_FILE:-$state_dir/pi-gateway.token}"
    if [[ ! -s "$token_file" ]]; then
        mkdir -p "$state_dir"
        # Exclusive and 0600 from the first byte, like genai-host's loadToken: whichever starts first creates it, the other reads it.
        (umask 077 && set -o noclobber && printf '%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')" >"$token_file") 2>/dev/null || true
    fi
    # genai-host may have created the file without writing it yet: give it a moment, like its loadToken
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        [[ -s "$token_file" ]] && break
        sleep 0.1
    done
    token="$(<"$token_file")"
    if [[ -z $token ]]; then
        printf 'The gateway token file %s is empty: delete it to create a new token\n' "$token_file" >&2
        return 1
    fi
    export PI_GATEWAY_URL="http://$host:$port/v1"
    export PI_GATEWAY_TOKEN="$token"
}

load_secrets() {
    if [[ -f "$HOME/.secrets" ]]; then
        source "$HOME/.secrets"
    fi
}

# Sets pg_host, pg_port and password_var (the password's variable name): postgres_profile <development|production>
postgres_profile() {
    pg_host="$(address "$1" postgres host)" || return
    pg_port="$(address "$1" postgres port)" || return
    if [[ "$1" == production ]]; then
        password_var=POSTGRES_PASSWORD_PROD
    else
        password_var=POSTGRES_PASSWORD_DEV
    fi
}

# Reads changed repository paths on stdin, prints each deploy area they need once, in the order
# backend, genai-host, factory, frontend, heavy-jobs: deploy_areas gigachad
# A path no rule names needs the backend (fail safe); docs and tests need nothing.
deploy_areas() {
    local kind=$1 path backend=false genai_host=false factory=false frontend=false heavy_jobs=false
    if [[ $kind != gigachad ]]; then
        printf "deploy_areas: unknown kind %s, expected gigachad\n" "$kind" >&2
        return 2
    fi
    while IFS= read -r path; do
        [[ -z $path ]] && continue
        # agents/ is part of the factory's release
        if [[ $path == agents/* || $path == packages/agent-factory/* || $path == packages/merge-queue/* ]]; then
            factory=true
        elif [[ $path == genai-host/* || $path == packages/* ]]; then
            genai_host=true
        elif [[ $path == package.json || $path == bun.lock ]]; then
            # The C4 service, which the backend's launcher runs, uses these packages
            backend=true
            genai_host=true
        elif [[ $path == perf/* ]]; then
            # perf/ records in both processes
            backend=true
            genai_host=true
        elif [[ $path == src/frontend/* || $path == scripts/compress_ui.py ]]; then
            frontend=true
        elif [[ $path == src/heavy_jobs/* ]]; then
            heavy_jobs=true
        elif [[ $path == deploy/addresses.json ]]; then
            backend=true
            genai_host=true
            frontend=true
        elif ! is_push_only_path "$path"; then
            backend=true
        fi
    done
    [[ $backend == true ]] && echo backend
    [[ $genai_host == true ]] && echo genai-host
    [[ $factory == true ]] && echo factory
    [[ $frontend == true ]] && echo frontend
    [[ $heavy_jobs == true ]] && echo heavy-jobs
    return 0
}

# Succeeds for a path production does not run: pushing it is its whole deploy.
is_push_only_path() {
    case $1 in
        .docs/* | tests/* | src/lib/*/tests/* | conftest.py | factory/* | factory.yaml) return 0 ;;
    esac
    [[ $1 != */* && $1 == *.md ]]
}
