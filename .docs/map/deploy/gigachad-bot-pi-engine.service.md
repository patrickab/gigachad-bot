# `deploy/gigachad-bot-pi-engine.service`

Systemd user unit that keeps the Pi engine running, the shared service in which all agent threads run.
Entry: Pi engine service

Agent turns must survive a redeploy of the backend or of genai-host, so the engine lives in a unit of its own. The unit runs a small keeper process that starts the engine and brings it back after a crash; genai-host connects to it afterwards.

Consumes:
- run-pi-engine.sh in the production worktree, which runs the keeper
- The environment file ~/.config/gigachad-bot/env, where PI_CODING_AGENT_DIR may be set
- A readiness signal sent with systemd-notify by a child of the keeper

Provides:
- One engine service for development and production alike
- Start ordering: a unit placed after this one finds the engine already answering, unless this unit failed to start
- A CPU share of ten times the default weight (CPUWeight=1000), so the service's short work does not stall on an overloaded machine

Invariants:
- KillMode stays `process`: when the unit stops or restarts, systemd ends only the keeper, never the engine or its running turns
- NotifyAccess stays `all`, because the readiness signal comes from a child of the main process

Facts:
- The raised CPU weight is meant against agents' shells and terminals, which run in sibling scopes of weight 100; the Pi processes' scopes do not inherit it
- Restarting the unit does not restart the engine, except that the new keeper replaces an idle engine with an older protocol version or missing methods; `systemctl --user kill` ends the engine itself and its turns
- The start timeout is five minutes because the first start after a deploy installs the bun workspace when its lockfile or a manifest changed
- The engine's Pi processes inherit the PATH set here
- NoNewPrivileges, PrivateTmp and UMask are left out on purpose: the agents need the real /tmp, sudo and normal file modes

## Directory

- [`deploy/`](../deploy.md)
