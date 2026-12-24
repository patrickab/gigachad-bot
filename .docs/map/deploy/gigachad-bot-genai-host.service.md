# `deploy/gigachad-bot-genai-host.service`

Systemd user unit that keeps production's genai-host running, the service for model calls, agent threads and tools.
Entry: Production genai-host service

The production backend reaches models, agent threads and agent tools only through genai-host. This unit gives production its own instance, apart from the one a developer runs on the same machine, and starts it after the Pi engine, the service that runs the agent threads.

Consumes:
- The production worktree at ~/git/gigachad-bot-prod and its deploy/run-production-genai-host.sh
- The environment file ~/.config/gigachad-bot/env, named through GIGACHAD_ENV_FILE
- bun from linuxbrew and pi from mise's shims, found through the PATH set here
- The engine service, started by the keeper of the Pi engine unit

Provides:
- genai-host on port 8301 and its tool server on 8321, talking to the production backend on 8002
- A tool-server state directory of production's own (~/.local/state/gigachad-bot/prod-tools)

Invariants:
- Ports and tool state differ from development's genai-host (8300, 8320, backend 8001), since both run on one host
- The port here equals the one gigachad-bot.service names in GIGACHAD_GENAI_HOST_URL and PI_GATEWAY_PORT
- It starts after the Pi engine unit: genai-host's own connect would otherwise start the engine in genai-host's cgroup, and the next genai-host restart would end running agent turns

Facts:
- The engine is wanted, not required, so the completion gateway keeps serving chats while the engine is down
- NoNewPrivileges, PrivateTmp and UMask are left out on purpose: agents' terminal commands need the real /tmp, sudo and normal file modes
- The tool server's processes inherit this PATH
- GIGACHAD_TOOLS_TOKEN comes from ~/.secrets through the launcher and must not be put in this unit

## Directory

- [`deploy/`](../deploy.md)
