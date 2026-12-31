# `deploy/gigachad-bot.service`

Systemd user unit that keeps the production backend running and points it at production's genai-host.
Entry: Production backend service

This is the main service of a production host: the FastAPI backend that the web app talks to. It starts after genai-host, the service behind its model calls and agent threads.

Consumes:
- run-backend.sh in the production worktree, started with --prod
- The environment file ~/.config/gigachad-bot/env, named through GIGACHAD_ENV_FILE
- Production's genai-host on 127.0.0.1:8301

Provides:
- The production backend process
- The PATH that factory runners started by the backend inherit: the factory command, bun and pi
- A CPU weight of 1000, so that on busy cores the backend goes before the agent shells beside it in app.slice, which weigh 100 each

Invariants:
- GIGACHAD_GENAI_HOST_URL and PI_GATEWAY_PORT name the port gigachad-bot-genai-host.service listens on; without them the backend and its sandbox containers use development's 8300

Facts:
- NoNewPrivileges, PrivateTmp and UMask are left out on purpose: factory runners inherit them, `systemd-run --scope` does not undo them, and runners need the real /tmp, sudo and normal file modes

## Directory

- [`deploy/`](../deploy.md)
