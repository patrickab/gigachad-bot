#!/usr/bin/env bash
# Starts genai-host, the local service for completions, usage, agent threads and the agents' tool server.
#
# - A genai-host already listening on its port is reused; one this script started is stopped with it, and fails the
#   script when it ends by itself
# - GENAI_HOST_FOLLOW_COMMITS=1 also ends it, with status 75, once a commit changed its sources; uncommitted
#   edits need a restart by hand (`bun --watch` misses files that git replaces under packages/)
# - A caller may set GENAI_HOST_BIND_HOST, GENAI_HOST_PORT, GENAI_HOST_PI_BIN, GIGACHAD_TOOLS_PORT and
#   GIGACHAD_BACKEND_URL (development's by default), GIGACHAD_TOOLS_STATE_DIR and GIGACHAD_PERF_INSTANCE
# - GIGACHAD_TOOLS_TOKEN is only passed through from the caller's environment: never write it to a file here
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
export_zettelkasten_root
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

workspace_dir="$(cd -- "$genai_host_dir/.." && pwd)"
install_workspace_deps

# The Pi SDK follows the installed Pi, which updates itself and writes the auth.json and models files the gateway reads.
# No release age: the installed Pi already runs dependencies it pins exactly, some released days ago.
pi_version="$("${GENAI_HOST_PI_BIN:-pi}" --version 2>/dev/null | awk 'END { print $NF }')" || pi_version=''
sdk_version="$(sed -n 's/^[[:space:]]*"version": "\(.*\)",\{0,1\}$/\1/p' "$workspace_dir/node_modules/@earendil-works/pi-coding-agent/package.json" | head -n 1)"
if [[ -n "$pi_version" && "$pi_version" != "$sdk_version" ]]; then
    printf 'Pi is %s, the Pi SDK %s: installing the SDK of %s\n' "$pi_version" "${sdk_version:-missing}" "$pi_version"
    (cd -- "$genai_host_dir" && hold_workspace_packages "$workspace_dir" bun add --no-save --exact --minimum-release-age=0 "@earendil-works/pi-coding-agent@$pi_version" "@earendil-works/pi-ai@$pi_version") \
        || printf 'The Pi SDK of %s could not be installed, genai-host runs with %s\n' "$pi_version" "${sdk_version:-none}" >&2
fi

# Also true once the child has exited, which sets `child_exited`.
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

# A unit (GIGACHAD_ENV_FILE set) records performance as production
perf_instance=dev
[[ -z ${GIGACHAD_ENV_FILE+x} ]] || perf_instance=production
export GIGACHAD_PERF_INSTANCE="${GIGACHAD_PERF_INSTANCE:-$perf_instance}"

printf 'Starting genai-host on %s\n' "$bind"
# Not `bun run`: it puts node_modules/.bin first on PATH, so the npm package's `pi` would shadow the installed one and
# the tool server's shells would see genai-host's tools
(cd -- "$genai_host_dir" && exec bun src/server.ts) &
owned_pid=$!
child_exited=false
if ! wait_until 120 0.25 genai_host_settled; then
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
