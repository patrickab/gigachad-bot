# `deploy/gigachad-bot-genai-host.service`

Systemd user unit that keeps production's genai-host running, the service for model calls, agent threads and tools.
Entry: Production genai-host service

The production backend reaches models, agent threads and agent tools through genai-host. This unit gives production its own instance, apart from the one a developer runs on the same machine, and starts it after the Pi engine, the service that runs the agent threads.

Consumes:
- The production worktree at ~/git/gigachad-bot-prod and its deploy/run-production-genai-host.sh
- The environment file ~/.config/gigachad-bot/env, named through GIGACHAD_ENV_FILE
- bun from linuxbrew and pi from mise's shims, found through the PATH set here
- The engine service, started by the keeper of the Pi engine unit

Provides:
- genai-host on port 8301 and its tool server on 8321, talking to the production backend on 8002
- A tool-server state directory of production's own: gigachad-bot/prod-tools in the user's state folder (systemd's %S)

Invariants:
- Ports and tool state differ from development's genai-host (8300, 8320, backend 8001), since both run on one host
- Its literal ports equal the production entries of deploy/addresses.json (tests/test_deploy_units.py), and the backend unit names the same genai-host port
- It is ordered after the Pi engine unit, so the engine answers before genai-host's first connect: genai-host only uses a running engine and never starts one

Facts:
- The engine is wanted, not required, so the completion gateway keeps serving chats while the engine is down
- NoNewPrivileges, PrivateTmp and UMask are left out on purpose: agents' terminal commands need the real /tmp, sudo and normal file modes
- The tool server's processes inherit this PATH
- GIGACHAD_TOOLS_TOKEN comes from ~/.secrets through the launcher and must not be put in this unit

## Directory

- [`deploy/`](../deploy.md)
