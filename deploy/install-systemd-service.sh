#!/usr/bin/env bash
# Installs and enables user services, never starts them.
#   (no argument)   the production services, from the production worktree
#   --development   the development stack's service alone, from the main checkout
set -euo pipefail

readonly script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly worktree="$(cd -- "$script_dir/.." && pwd)"
readonly unit_dir="${XDG_CONFIG_HOME:-"$HOME/.config"}/systemd/user"
readonly backend="${worktree}/.venv/bin/uvicorn"

require_runner() {
    if [[ ! -x $2 ]]; then
        printf '%s runner is missing or not executable: %s\n' "$1" "$2" >&2
        exit 1
    fi
}

require_production_runners() {
    if [[ ! -x $backend ]]; then
        printf 'Production backend executable is missing: %s\nRun: cd %s && uv sync --python 3.12 --locked --no-dev\n' "$backend" "$worktree" >&2
        exit 1
    fi
    require_runner "Production backend" "${worktree}/run-backend.sh"
    require_runner "Production genai-host" "${script_dir}/run-production-genai-host.sh"
    require_runner "Production Pi engine" "${worktree}/run-pi-engine.sh"
    require_runner "Production preview gate" "${worktree}/run-preview-gate.sh"
}

case "$*" in
    "")
        require_production_runners
        units=(
            gigachad-bot.service
            gigachad-bot-genai-host.service
            gigachad-bot-pi-engine.service
            gigachad-bot-preview-gate.service
            gigachad-bot-catch-up.timer
            gigachad-bot-backup.timer
        )
        # Their timers start them, so they are installed but not enabled.
        for unit in gigachad-bot-catch-up.service gigachad-bot-backup.service; do
            install -D --mode=0644 "${script_dir}/${unit}" "${unit_dir}/${unit}"
        done
        ;;
    --development)
        require_runner Development "${worktree}/run.sh"
        units=(gigachad-bot-dev.service)
        ;;
    *)
        printf 'usage: %s [--development]\n' "${BASH_SOURCE[0]}" >&2
        exit 2
        ;;
esac

for unit in "${units[@]}"; do
    install -D --mode=0644 "${script_dir}/${unit}" "${unit_dir}/${unit}"
done
systemctl --user daemon-reload
systemctl --user enable "${units[@]}"
printf 'User services installed and enabled. Start them with: systemctl --user start %s\n' "${units[*]}"
