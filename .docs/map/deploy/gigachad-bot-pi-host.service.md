# `deploy/gigachad-bot-pi-host.service`

systemd user unit running production pi-host on port 8301.

Starts deploy/run-production-pi-host.sh in the production worktree, ordered after the Pi engine unit (Wants, not Requires).

Consumes:
- deploy/run-production-pi-host.sh
- gigachad-bot-pi-engine.service (ordering only)
- ~/.config/gigachad-bot/env

Provides:
- pi-host on PI_HOST_PORT=8301 with tools port 8321 and backend URL http://127.0.0.1:8002

Invariants:
- No NoNewPrivileges, PrivateTmp or UMask: the tool server runs agents' terminal commands with the login shell's /tmp and modes

Facts:
- Tool-server state in ~/.local/state/gigachad-bot/prod-tools, separate from development's

## Directory

- [`deploy/`](../deploy.md)
