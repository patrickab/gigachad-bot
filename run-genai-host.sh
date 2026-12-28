#!/usr/bin/env bash
# Starts genai-host (genai-host/): the completion gateway, usage service and engine bridge the backend talks to.
#
# Loopback only, bearer token in ${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/genai-host.token (genai-host creates it).
# Idempotent: a genai-host already listening on its port is reused rather than restarted, so a second gigachad
# instance does not collide. Only a genai-host this script started is stopped on exit; one that ends by itself, whatever
# its status, is a failure, so the caller starts it again.
# GENAI_HOST_FOLLOW_COMMITS=1 (run.sh) also ends it once a commit in this checkout (a landing) changed its sources, so the
# caller starts the new code (status 75: at once); uncommitted edits need a restart by hand. Not `bun --watch`: it misses files under
# packages/ that git replaces. Production's genai-host is restarted by the deploy.
#
# genai-host also serves the gigachad tool server (MCP, genai-host/src/tools/) on 127.0.0.1:$GIGACHAD_TOOLS_PORT and calls
# its backend's internal tool routes at $GIGACHAD_BACKEND_URL; both default to development's (deploy/addresses.json),
# production's unit sets its own, and its own GIGACHAD_TOOLS_STATE_DIR (tool-server.json, terminal/; unset: genai-host's
# state dir). GIGACHAD_TOOLS_TOKEN (terminal Pi's fixed token) is only passed through from the
# caller's environment (run.sh and deploy/run-production-genai-host.sh source ~/.secrets): never write it to a file here.
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$root_dir/deploy/lib.sh"

bind_host="${GENAI_HOST_BIND_HOST:-$(address development genaiHost host)}"
bind_port="${GENAI_HOST_PORT:-$(address development genaiHost port)}"
bind="$bind_host:$bind_port"
genai_host_dir="$root_dir/genai-host"
GIGACHAD_TOOLS_PORT="${GIGACHAD_TOOLS_PORT:-$(address development tools port)}"
GIGACHAD_BACKEND_URL="${GIGACHAD_BACKEND_URL:-http://$(address development backend)}"
export GIGACHAD_TOOLS_PORT GIGACHAD_BACKEND_URL
export_zk_root
# The tool server writes tool-server.json into it without creating it
if [[ -n "${GIGACHAD_TOOLS_STATE_DIR:-}" ]]; then
    mkdir -p -m 0700 "$GIGACHAD_TOOLS_STATE_DIR"
fi
owned_pid=''

if ! command -v bun >/dev/null 2>&1; then
    printf 'bun not on PATH; skipping genai-host\n' >&2
    exit 0
fi

cleanup() {
    if [[ -n "$owned_pid" ]]; then
        kill -TERM "$owned_pid" 2>/dev/null || true
        wait "$owned_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 0' INT TERM

if port_open "$bind"; then
    printf 'Reusing the genai-host already listening on %s\n' "$bind"
    exit 0
fi

# genai-host is a bun workspace of the repository root (package.json there, with packages/*).
workspace_dir="$(cd -- "$genai_host_dir/.." && pwd)"
install_workspace_deps

# The Pi SDK follows the installed Pi: the gateway shares Pi's auth.json and models files with the Pi engine's
# threads, so it reads them with the SDK of the Pi that writes them. Not saved: the manifest names no version. A failed fetch (offline) leaves the SDK that is installed.
# Without bunfig.toml's release age: Pi updates itself on release day and pins its dependencies exactly, some of them days
# old. The installed Pi runs those versions already. The flag covers version ranges too: one that bun.lock does not hold yet
# resolves to the newest release, whatever its age. Install scripts stay off.
pi_version="$("${GENAI_HOST_PI_BIN:-pi}" --version 2>/dev/null | awk 'END { print $NF }')" || pi_version=''
sdk_version="$(sed -n 's/^[[:space:]]*"version": "\(.*\)",\{0,1\}$/\1/p' "$workspace_dir/node_modules/@earendil-works/pi-coding-agent/package.json" | head -n 1)"
if [[ -n "$pi_version" && "$pi_version" != "$sdk_version" ]]; then
    printf 'Pi is %s, the Pi SDK %s: installing the SDK of %s\n' "$pi_version" "${sdk_version:-missing}" "$pi_version"
    (cd -- "$genai_host_dir" && hold_workspace_packages "$workspace_dir" bun add --no-save --exact --minimum-release-age=0 "@earendil-works/pi-coding-agent@$pi_version" "@earendil-works/pi-ai@$pi_version") \
        || printf 'The Pi SDK of %s could not be installed, genai-host runs with %s\n' "$pi_version" "${sdk_version:-none}" >&2
fi

# True once `bind` answers or the child has exited; an exit sets `child_exited`.
genai_host_settled() {
    port_open "$bind" && return 0
    kill -0 "$owned_pid" 2>/dev/null && return 1
    child_exited=true
}

# What genai-host runs from, as committed: its own tree, the workspace packages, the agents' contracts, the lockfile
# and the addresses.
committed_sources() {
    git -C "$workspace_dir" rev-parse HEAD:genai-host HEAD:packages HEAD:agents/contracts HEAD:agents/package.json \
        HEAD:bun.lock HEAD:deploy/addresses.json
}
[[ "${GENAI_HOST_FOLLOW_COMMITS:-0}" == 1 ]] && started_sources="$(committed_sources)"

# Which instance's performance records genai-host writes. As a unit (GIGACHAD_ENV_FILE set) it is production's.
perf_instance=dev
[[ -z ${GIGACHAD_ENV_FILE+x} ]] || perf_instance=production
export GIGACHAD_PERF_INSTANCE="${GIGACHAD_PERF_INSTANCE:-$perf_instance}"

printf 'Starting genai-host on %s\n' "$bind"
# Plain `bun`, not `bun run`: that puts node_modules/.bin first on PATH, so /health would report the npm
# package's `pi` (cli.js) instead of the installed binary, and the tool server's shells would see genai-host's tools
(cd -- "$genai_host_dir" && exec bun src/server.ts) &
owned_pid=$!
child_exited=false
if ! wait_until 120 0.25 genai_host_settled; then
    # The EXIT trap stops the unresponsive child.
    printf 'genai-host did not answer on %s\n' "$bind" >&2
    exit 1
fi
if [[ "$child_exited" == true ]]; then
    wait "$owned_pid" 2>/dev/null || true
    owned_pid=''
    # A racing instance may have won the port while this child died.
    if port_open "$bind"; then
        printf 'genai-host lost a startup race; reusing the winner on %s\n' "$bind" >&2
        exit 0
    fi
    printf 'genai-host exited during startup\n' >&2
    exit 1
fi

failure=1
if [[ "${GENAI_HOST_FOLLOW_COMMITS:-0}" == 1 ]]; then
    while kill -0 "$owned_pid" 2>/dev/null; do
        # In the background: bash handles TERM only once a foreground command ended
        sleep 2 &
        wait $! || true
        # A failed read (git busy) is no change
        sources="$(committed_sources 2>/dev/null)" || continue
        [[ "$sources" == "$started_sources" ]] && continue
        printf 'A commit changed the sources of genai-host, ending it for a restart\n'
        failure=75
        kill -TERM "$owned_pid" 2>/dev/null || true
        break
    done
fi

status=0
wait "$owned_pid" || status=$?
owned_pid=''
printf 'genai-host ended with status %s\n' "$status" >&2
exit "$failure"
