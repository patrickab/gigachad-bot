#!/usr/bin/env bash
# Install the user services from a production worktree. It never starts them, retired ones it stops and removes.
set -euo pipefail

readonly script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly worktree="$(cd -- "$script_dir/.." && pwd)"
readonly unit_dir="${XDG_CONFIG_HOME:-"$HOME/.config"}/systemd/user"
readonly backend="${worktree}/.venv/bin/uvicorn"

require_runner() {
    if [[ ! -x $2 ]]; then
        printf 'Production %s runner is missing or not executable: %s\n' "$1" "$2" >&2
        exit 1
    fi
}

if [[ ! -x $backend ]]; then
    printf 'Production backend executable is missing: %s\nRun: cd %s && uv sync --python 3.12 --locked --no-dev\n' "$backend" "$worktree" >&2
    exit 1
fi
require_runner backend "${worktree}/run-backend.sh"
require_runner pi-host "${script_dir}/run-production-pi-host.sh"
require_runner "Pi engine" "${worktree}/run-pi-engine.sh"
require_runner "preview gate" "${worktree}/run-preview-gate.sh"
require_runner "learn mode" "${script_dir}/run-production-learnharness.sh"
require_runner "LearnHarness backup" "${script_dir}/backup-learnharness.sh"

readonly units=(
    gigachad-bot.service
    gigachad-bot-pi-host.service
    gigachad-bot-pi-engine.service
    gigachad-bot-preview-gate.service
    gigachad-bot-learnharness.service
    gigachad-bot-learnharness-gate.service
)
# Started by its timer, not enabled itself.
readonly timer_units=(
    gigachad-bot-learnharness-backup.service gigachad-bot-learnharness-backup.timer
)
readonly timers=(gigachad-bot-learnharness-backup.timer)
# Units an earlier version installed: the OMP model source (its runner is gone, pi-host replaced it), omp-web with its
# host daemon and Tailnet gate (Pi replaced the omp tabs, their runner is gone too), the LiteLLM proxy (LearnHarness
# calls pi-host's gateway directly, its runner is gone), the Agents-in-a-box factory engine (factory tasks run in
# pi-host sessions, its runner is gone) and the former thread engine (every thread runs on the Pi
# engine, its runner is gone).
retired_units=(
    gigachad-bot-omp.service gigachad-bot-litellm-proxy.service gigachad-bot-factory.service
    gigachad-bot-t3-engine.service
)
readonly omp_web_units=(gigachad-bot-omp-web-gate.service gigachad-bot-omp-web.service gigachad-bot-omp-web-host.service)
readonly omp_web_host_unit=gigachad-bot-omp-web-host.service

# omp sessions running a turn, stopping the host daemon would end them: omp-web's own running list, else (omp-web down)
# the processes the daemon runs besides itself.
running_omp_sessions() {
    local answer main cgroup pid count=0
    answer="$(curl -sf --max-time 5 http://127.0.0.1:30177/api/sessions 2>/dev/null \
        | python3 -c 'import json, sys; print(len(json.load(sys.stdin).get("runningSessionIds", [])))' 2>/dev/null || true)"
    if [[ -n $answer ]]; then
        printf '%s\n' "$answer"
        return
    fi
    main="$(systemctl --user show -p MainPID --value "$omp_web_host_unit" 2>/dev/null || true)"
    cgroup="$(systemctl --user show -p ControlGroup --value "$omp_web_host_unit" 2>/dev/null || true)"
    if [[ -n $cgroup && -r /sys/fs/cgroup$cgroup/cgroup.procs ]]; then
        while read -r pid; do
            if [[ $pid != "$main" ]]; then
                count=$((count + 1))
            fi
        done <"/sys/fs/cgroup$cgroup/cgroup.procs"
    fi
    printf '%s\n' "$count"
}

for unit in "${omp_web_units[@]}"; do
    if [[ -e "${unit_dir}/${unit}" ]]; then
        running="$(running_omp_sessions)"
        if [[ $running == 0 ]]; then
            retired_units+=("${omp_web_units[@]}")
        else
            printf 'omp-web kept: %s omp session(s) running, run this script again when they are idle to remove its units\n' \
                "$running" >&2
        fi
        break
    fi
done
for unit in "${retired_units[@]}"; do
    if [[ -e "${unit_dir}/${unit}" ]]; then
        systemctl --user disable --now "$unit" || true
        rm -f "${unit_dir}/${unit}"
        printf 'Removed the retired %s\n' "$unit"
    fi
done
for unit in "${units[@]}" "${timer_units[@]}"; do
    install -D --mode=0644 "${script_dir}/${unit}" "${unit_dir}/${unit}"
done
systemctl --user daemon-reload
systemctl --user enable "${units[@]}" "${timers[@]}"
printf 'User services installed and enabled. Start them with: systemctl --user start %s %s\n' \
    "${units[*]}" "${timers[*]}"
