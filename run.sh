#!/usr/bin/env bash
# Starts the development stack: the Pi engine, genai-host, the preview gate, backend and frontend.
# Usage: run.sh [--tailscale]
#
# - GIGACHAD_GENAI_HOST=0 leaves out genai-host, GIGACHAD_FACTORY=0 the preview gate; an instance already on its port
#   is reused
# - genai-host and the frontend are started again when they fail, also to pick up new sources or dependencies
# - Only the backend ending ends the run; factory runners and the Pi engine's systemd unit survive it
# - Kills what an earlier killed run left on the ports and activates the git hooks (.githooks) for every worktree
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if ! [[ $# -eq 0 || ($# -eq 1 && "$1" == --tailscale) ]]; then
    printf 'usage: %s [--tailscale]\n' "${BASH_SOURCE[0]}" >&2
    exit 2
fi
source "$root_dir/deploy/lib.sh"

load_secrets
if [[ -z "${POSTGRES_PASSWORD_DEV:-}" ]]; then
    "$root_dir/scripts/setup-postgres.sh"
    load_secrets
    if [[ -z "${POSTGRES_PASSWORD_DEV:-}" ]]; then
        printf 'Startup cancelled: development database credentials are missing.\n' >&2
        exit 1
    fi
fi
backend_pid=''
frontend_pid=''
service_pids=()
cleaned_up=false

cleanup() {
    if [[ "$cleaned_up" == true ]]; then
        return
    fi
    cleaned_up=true

    printf 'Shutting down...\n'
    # bash passes no TERM on, `next-server` would keep its port: note the whole tree before the launchers stop.
    local tree launchers=()
    # Only this run's cgroup: factory runners descend from it in systemd scopes of their own and must survive.
    local own cgroup
    own=$(cat /proc/$$/cgroup 2>/dev/null)
    mapfile -t tree < <(for pid in $(descendants $$); do cgroup=''; { read -r cgroup <"/proc/$pid/cgroup"; } 2>/dev/null || true; [[ "$cgroup" == "$own" ]] && printf '%s\n' "$pid"; done)
    for pid in "$backend_pid" "$frontend_pid" "${service_pids[@]}"; do
        [[ -n "$pid" ]] && launchers+=("$pid")
    done
    stop_processes 15 "${launchers[@]}"
    local left=()
    for pid in "${tree[@]}"; do running "$pid" && left+=("$pid"); done
    stop_processes 5 "${left[@]}"
    printf 'Done.\n'
}

# Runs a command until it exits 0, again 5 s after a failure and at once after status 75, a restart request.
# Run it in the background: TERM stops the command and the loop.
restart_on_failure() {
    local child='' status
    trap 'trap - TERM; [[ -n "$child" ]] && kill -TERM "$child" 2>/dev/null; wait; exit 0' TERM
    while true; do
        "$@" &
        child=$!
        status=0
        wait "$child" || status=$?
        [[ "$status" -eq 0 ]] && return 0
        [[ "$status" -eq 75 ]] && continue
        printf '%s ended with status %s, starting it again in 5 s\n' "$(basename -- "$1")" "$status" >&2
        # In the background: bash handles TERM only once a foreground command ended
        sleep 5 &
        child=$!
        wait "$child" || true
    done
}

trap cleanup EXIT
trap 'exit 0' INT TERM

# A run killed before its cleanup leaves servers on the ports
for service in frontend backend c4; do
    port="$(address development "$service" port)"
    free_orphaned_port "$port" "$root_dir"
done

git -C "$root_dir" config core.hooksPath .githooks

# Once, before the services start: their own syncs would race on the shared venv
sync_python_deps
export GIGACHAD_DEPS_SYNCED=1

# The installed unit owns the engine, so running threads survive this run.
# Started before genai-host, which would otherwise start the engine service itself.
if systemctl --user cat gigachad-bot-pi-engine.service >/dev/null 2>&1; then
    if ! systemctl --user start gigachad-bot-pi-engine.service; then
        printf 'gigachad-bot-pi-engine.service did not start: journalctl --user -u gigachad-bot-pi-engine.service\n' >&2
        exit 1
    fi
else
    "$root_dir/run-pi-engine.sh" &
    service_pids+=($!)
fi

# Before the backend, so its first requests find it
if [[ "${GIGACHAD_GENAI_HOST:-1}" != "0" ]]; then
    GENAI_HOST_FOLLOW_COMMITS=1 restart_on_failure "$root_dir/run-genai-host.sh" &
    service_pids+=($!)
fi

if [[ "${GIGACHAD_FACTORY:-1}" != "0" ]]; then
    "$root_dir/run-preview-gate.sh" &
    service_pids+=($!)
fi

"$root_dir/run-backend.sh" "$@" &
backend_pid=$!

FRONTEND_FOLLOW_DEPS=1 restart_on_failure "$root_dir/run-frontend.sh" &
frontend_pid=$!

wait "$backend_pid"
