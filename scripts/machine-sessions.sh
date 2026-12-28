# shellcheck shell=bash
# Finds the `tmux` and `screen` sessions gigachad reserves for jobs. `machine-job.sh` and
# `src/lib/machine_sync/machines.py` send these functions to a machine ahead of their own commands.

# A server of gigachad's own keeps the user's sessions and configuration out of it. With a TMUX_TMPDIR, which an agent's
# shell may set, it would be another server.
own_tmux() { env -u TMUX_TMPDIR tmux -L gigachad -f /dev/null "$@"; }

# Variables per session need tmux 3.2.
has_tmux() {
    command -v tmux >/dev/null && tmux -V | awk '{
        sub(/^[^0-9]*/, "", $2); split($2, v, ".")
        exit !($2 == "" || v[1] + 0 > 3 || (v[1] + 0 == 3 && v[2] + 0 >= 2))
    }'
}

in_tmux() { command -v tmux >/dev/null && own_tmux has-session -t "=$1" 2>/dev/null; }

# Prints one line per session, its name after a dot as `screen -ls` does.
sessions() {
    if command -v tmux >/dev/null; then own_tmux ls -F '.#{session_name}' 2>/dev/null; fi
    if command -v screen >/dev/null; then screen -ls | grep -F .gigachad-; fi
}

is_reserved() {
    sessions | awk -v name="$1" '{ sub(/^[0-9]*\./, "", $1); found = found || $1 == name } END { exit !found }'
}
