# `scripts/machine-sessions.sh`

Shell functions that find the tmux and screen sessions gigachad reserves for jobs on a machine.

`machine-job.sh` and `src/lib/machine_sync/machines.py` send these functions to a machine ahead of their own commands.

Consumes:
- `tmux` or `screen` on the machine where the functions run

Provides:
- One listing and one reserved-name test over both tmux and screen sessions
- A check whether tmux is new enough (3.2, for variables per session)

Invariants:
- The text must run on its own on another machine: it is sent ahead of the caller's commands

Facts:
- gigachad's tmux sessions live on their own server (`-L gigachad`, no user configuration), so a plain `tmux ls` does not show them
- `TMUX_TMPDIR`, which an agent's shell may set, is unset because it would point to another server
- Screen sessions count only when their name starts with `gigachad-`; every session of the own tmux server counts

## Directory

- [`scripts/`](../scripts.md)
