#!/usr/bin/env bash
# Starts the development stack: the Pi engine, pi-host, the t3 engine, the preview gate, backend, frontend and
# LearnHarness.
#
# - The Pi engine runs every thread: it is always started, a unit that fails to start ends the run
# - Optional services opt out with GIGACHAD_<SERVICE>=0 and reuse an instance already on their port
# - Only the backend or the frontend ending ends the run; cleanup then stops this run's own cgroup, so factory
#   runners (own systemd scopes) and the engines' systemd units survive a restart of the stack
# - Frees ports an earlier killed run left behind, syncs Python and frontend deps once before any service starts
# - Activates the repository's git hooks (.githooks) in the shared git config
# - Works with deploy/lib.sh (helpers) and the run-*.sh launchers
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
# Optional services, kept separate because only the backend and frontend end the run.
service_pids=()
cleaned_up=false

cleanup() {
    if [[ "$cleaned_up" == true ]]; then
        return
    fi
    cleaned_up=true

    printf 'Shutting down...\n'
    # TERM reaches only the launchers, bash does not pass it on: `npm -> next dev -> next-server` would keep 2999.
    # Snapshot the whole tree first, let the launchers stop gracefully, then stop whatever of it is left.
    local tree launchers=()
    # Only what lives in this run's own cgroup: a factory runner is a descendant of this run but runs in a systemd
    # scope of its own, and must survive a restart of this stack.
    local own
    own=$(cat /proc/$$/cgroup 2>/dev/null)
    mapfile -t tree < <(for pid in $(descendants $$); do [[ "$(cat "/proc/$pid/cgroup" 2>/dev/null)" == "$own" ]] && printf '%s\n' "$pid"; done)
    for pid in "$backend_pid" "$frontend_pid" "${service_pids[@]}"; do
        [[ -n "$pid" ]] && launchers+=("$pid")
    done
    pkill -f "mineru.cli.fast_api" 2>/dev/null || true
    stop_processes 15 "${launchers[@]}"
    local left=()
    for pid in "${tree[@]}"; do running "$pid" && left+=("$pid"); done
    stop_processes 5 "${left[@]}"
    printf 'Done.\n'
}

trap cleanup EXIT
trap 'exit 0' INT TERM

# A run killed before its cleanup leaves its servers behind, and the next start fails on their ports.
for port in 2999 8001 8011; do
    free_orphaned_port "$port" "$root_dir"
done

# The repository's git hooks (.githooks/pre-commit: API types in step with the backend), for every worktree.
git -C "$root_dir" config core.hooksPath .githooks

# Sync the shared venv once before the services start. The scripts started below skip their
# own sync, which would race this one.
sync_python_deps
export GIGACHAD_DEPS_SYNCED=1

# `npm ci` rewrites src/frontend/node_modules: finish it before anything packs chat-ui with its tsc and before the
# backend's reloader starts watching. An unchanged install is kept, so this is instant on most starts.
printf 'Installing frontend deps\n'
install_frontend_deps
export GIGACHAD_FRONTEND_DEPS_INSTALLED=1

# The Pi engine's service, the engine every thread runs on. It holds running threads, so the systemd unit owns it when
# installed (started there, its start returns once the service is up, a running one is left alone, never stopped by
# this run's cleanup). Without the unit, this run starts and owns it. Started before pi-host, whose connectPi would
# otherwise start the service in pi-host's place.
if systemctl --user cat gigachad-bot-pi-engine.service >/dev/null 2>&1; then
    if ! systemctl --user start gigachad-bot-pi-engine.service; then
        printf 'gigachad-bot-pi-engine.service did not start: journalctl --user -u gigachad-bot-pi-engine.service\n' >&2
        exit 1
    fi
else
    "$root_dir/run-pi-engine.sh" &
    service_pids+=($!)
fi

# Opt out with GIGACHAD_PI_HOST=0. Serves the completion gateway the backend's chats and model list use, the engine
# bridge and the tool server, reusing an instance already on its port. Started before the backend so its first requests find it.
if [[ "${GIGACHAD_PI_HOST:-1}" != "0" ]]; then
    "$root_dir/run-pi-host.sh" &
    service_pids+=($!)
fi

# Opt out with GIGACHAD_T3=0. The retired t3 engine: pi-host no longer drives it, the thread move
# (pi-host/src/engine/moveThreads.ts) reads its threads until it is removed. The systemd unit owns it when installed:
# started there (a running one is left alone) and never stopped by this run's cleanup.
# Without the unit, this run starts and owns it, reusing an instance already on its port.
if [[ "${GIGACHAD_T3:-1}" != "0" ]]; then
    if systemctl --user cat gigachad-bot-t3-engine.service >/dev/null 2>&1; then
        systemctl --user start gigachad-bot-t3-engine.service \
            || printf 'gigachad-bot-t3-engine.service did not start: journalctl --user -u gigachad-bot-t3-engine.service\n' >&2
    else
        "$root_dir/run-t3-engine.sh" &
        service_pids+=($!)
    fi
fi

# Opt out with GIGACHAD_FACTORY=0. Serves the gate the Factory task view frames its previews through, reusing an
# instance already on its port.
if [[ "${GIGACHAD_FACTORY:-1}" != "0" ]]; then
    "$root_dir/run-preview-gate.sh" &
    service_pids+=($!)
fi

"$root_dir/run-backend.sh" "$@" &
backend_pid=$!

"$root_dir/run-frontend.sh" &
frontend_pid=$!

# Opt out with GIGACHAD_LEARNHARNESS=0. LearnHarness runs as a sandboxed systemd user unit: the TERM cleanup sends its
# launcher stops the unit it started (a reused instance is left alone). Its models go through pi-host's gateway.
if [[ "${GIGACHAD_LEARNHARNESS:-1}" != "0" ]]; then
    "$root_dir/run-learnharness.sh" &
    service_pids+=($!)
fi

wait -n "$backend_pid" "$frontend_pid"
