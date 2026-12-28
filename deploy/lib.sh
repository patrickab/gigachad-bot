# Shared helpers for the launcher scripts. Source it, do not run it.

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

# Prints this machine's own address in the tailnet, `https://<name>.<tailnet>`, nothing without a tailnet. Settings that cannot
# be read (a refused machine file, no bun) print nothing either, their reason goes to stderr: a service starts without them.
machine_origin() {
    local settings name tailnet
    settings="$(dirname -- "${BASH_SOURCE[0]}")/../scripts/machine-settings.sh"
    if ! name="$("$settings" get name)" || ! tailnet="$("$settings" get tailnet)"; then
        printf "warning: this machine's own address is not trusted until a restart, its settings cannot be read\n" >&2
        return 0
    fi
    [[ -z "$tailnet" ]] || printf 'https://%s.%s\n' "$name" "$tailnet"
}

# Prints gigachad's state folder: `$XDG_STATE_HOME/gigachad-bot`, below ~/.local/state when it is unset or empty.
state_dir() {
    printf '%s\n' "${XDG_STATE_HOME:-$HOME/.local/state}/gigachad-bot"
}

# Prints Pi's agent folder: PI_CODING_AGENT_DIR, a leading `~` expanded as Pi does, else ~/.pi/agent.
pi_agent_dir() {
    local folder="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"
    if [[ $folder == "~" || $folder == "~/"* ]]; then
        folder="$HOME${folder:1}"
    fi
    printf '%s\n' "$folder"
}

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
    ps -eo pid=,ppid= | awk -v root="$1" '
        { children[$2] = children[$2] " " $1 }
        function walk(pid, list, count, i) {
            count = split(children[pid], list, " ")
            for (i = 1; i <= count; i++) { walk(list[i]); print list[i] }
        }
        END { walk(root) }'
}

# Whether `pid` still runs: an exited child its parent has not reaped yet (a zombie) does not.
running() {
    local stat
    { read -r stat <"/proc/$1/stat"; } 2>/dev/null || return 1
    stat=${stat##*) }  # the state follows the command name, which may hold spaces and brackets
    [[ "$stat" != Z* ]]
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

# Installs the environment of the programs that need MinerU (src/heavy_jobs/.venv) of the checkout
# <root>. A current one is kept; uv itself keeps two installs from running at once.
install_heavy_jobs_deps() {
    (cd -- "$1" && uv sync --locked --project src/heavy_jobs)
}

# Runs `npm ci` for src/frontend, which deletes and rewrites its node_modules. A current install is kept. Holds the lock
# of factory.yaml's `after_merge`, for which a deploy waits before it copies the packages.
install_frontend_deps() {
    local root
    root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    # The frontend imports the deepfocus-ambient submodule's source (src/frontend/packages/deepfocus-ambient)
    git -C "$root" submodule update --init
    flock "$(git -C "$root" rev-parse --absolute-git-dir)/packages.lock" uv --directory "$root" run --no-sync gigachad-install
}

# Runs an install into the root's node_modules of the checkout <root> while it holds packages.lock of the checkout's git folder,
# like factory.yaml's `after_merge`: copies of the main checkout's node_modules wait for it. Production is a worktree with a
# git folder, and so a lock, of its own: its launchers never wait for the deploy that restarts them.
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

# Installs the bun workspace of the repository root (agents, genai-host, packages/*, perf and src/c4: one lockfile, one node_modules)
# when node_modules is missing or older than a manifest or the lockfile. The launchers of genai-host, the Pi engine and the
# backend (for the C4 service) call it: a lock on the root package.json keeps two installs from running at once.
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

# ZK is short for zettelkasten, the user's folder of notes. genai-host keeps the notes there, and the Pi engine hands the
# variable on to every thread's shell. Call it after deploy/load-env.sh, which leaves exported variables alone.
export_zk_root() {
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

# Loads ~/.secrets into the caller's shell when it exists.
load_secrets() {
    if [[ -f "$HOME/.secrets" ]]; then
        source "$HOME/.secrets"
    fi
}

# Sets pg_host, pg_port and password_var for the development or production PostgreSQL.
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
# backend, genai-host, factory, frontend, heavy-jobs. The one kind is `gigachad`.
# heavy-jobs restarts nothing: the backend starts its programs from the checkout for each job.
# A path no rule names needs the backend (fail safe); docs and tests need nothing.
deploy_areas() {
    local kind=$1 path backend=false genai_host=false factory=false frontend=false heavy_jobs=false
    if [[ $kind != gigachad ]]; then
        printf "deploy_areas: unknown kind %s, expected gigachad\n" "$kind" >&2
        return 2
    fi
    while IFS= read -r path; do
        [[ -z $path ]] && continue
        # agents/ is a workspace dependency of the factory: its release holds the agent definitions. genai-host loads
        # their contracts too.
        if [[ $path == agents/*.ts || $path == agents/package.json ]]; then
            genai_host=true
            factory=true
        elif [[ $path == agents/* || $path == packages/agent-factory/* || $path == packages/merge-queue/* ]]; then
            factory=true
        elif [[ $path == genai-host/* || $path == packages/* ]]; then
            genai_host=true
        elif [[ $path == package.json || $path == bun.lock ]]; then
            # The backend's launcher runs the C4 service on the same packages.
            backend=true
            genai_host=true
        elif [[ $path == perf/* ]]; then
            # Its recorders run in both, one per language.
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
