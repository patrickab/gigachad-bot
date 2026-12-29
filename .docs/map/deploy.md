# `deploy`

Runs the app in production: its system services, their launch scripts and access over the private network.

Production runs from a git worktree of its own on the same machine as development, so its backend and genai-host use other ports and another tool state; the preview gate uses the same port in both. Some shell helpers here also serve the development launchers and the checks, and they decide which services a changed file causes to be redeployed.

The install script copies and enables the production systemd units (service definitions) but starts nothing. Once started, the Pi engine, in which the agent threads run, comes up first, then genai-host, the service for models and agent tools, then the backend. The engine has a unit of its own and is shared with development, so running agent turns survive a redeploy of the other services; while it is down, genai-host still answers chats. Tailscale Serve, set up by hand, then opens the backend, and the gate in front of factory previews, to the user's private network. Beside these services, one timer regularly has the host deploy what other hosts landed, and another starts a backup of production's database.

## Boundaries

- Unit files hold no secrets: provider keys, the database password and terminal Pi's tool-server token come from ~/.secrets through the launch scripts, genai-host's own access tokens from files in the state folder (deploy/run-production-genai-host.sh, deploy/lib.sh)
- Services are opened with Tailscale Serve, not Funnel, which would make them public (deploy/tailscale-serve.sh)

## Where to change

- Add a production service: `deploy/install-systemd-service.sh`, `deploy/lib.sh`
- Change which services a changed file causes to be redeployed: `deploy/lib.sh`
- Move production's genai-host to another port: `deploy/addresses.json`, `deploy/gigachad-bot-genai-host.service`, `deploy/gigachad-bot.service`
- Change the programs that agents and factory runners find in production: `deploy/gigachad-bot-genai-host.service`, `deploy/gigachad-bot-pi-engine.service`, `deploy/gigachad-bot.service`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                               | Description |
| ---------------------------------------------------------------------------------- | --- |
| [`addresses.json`](deploy/addresses.json.md)                                       | The one list of local addresses and ports of the app's services, for development, production and shared ones. |
| [`gigachad-bot-backup.service`](deploy/gigachad-bot-backup.service.md)             | systemd service that runs one backup of production's database, started by its weekly timer. |
| [`gigachad-bot-backup.timer`](deploy/gigachad-bot-backup.timer.md)                 | systemd timer that starts the backup of production's database every Monday at 04:00. |
| [`gigachad-bot-catch-up.service`](deploy/gigachad-bot-catch-up.service.md)         | One-shot systemd service that deploys on this host what other hosts landed. |
| [`gigachad-bot-catch-up.timer`](deploy/gigachad-bot-catch-up.timer.md)             | systemd user timer that regularly has this host deploy what other hosts landed. |
| [`gigachad-bot-dev.service`](deploy/gigachad-bot-dev.service.md)                   | systemd user service that keeps the development stack of the main checkout running. |
| [`gigachad-bot-genai-host.service`](deploy/gigachad-bot-genai-host.service.md)     | Systemd user unit that keeps production's genai-host running, the service for model calls, agent threads and tools. |
| [`gigachad-bot-pi-engine.service`](deploy/gigachad-bot-pi-engine.service.md)       | Systemd user unit that keeps the Pi engine running, the shared service in which all agent threads run. |
| [`gigachad-bot-preview-gate.service`](deploy/gigachad-bot-preview-gate.service.md) | Systemd user unit that keeps the identity gate running through which Tailnet users open factory previews. |
| [`gigachad-bot.service`](deploy/gigachad-bot.service.md)                           | Systemd user unit that keeps the production backend running and points it at production's genai-host. |
| [`install-systemd-service.sh`](deploy/install-systemd-service.sh.md)               | Installs and enables the production user services, or on request the development one, without starting them. |
| [`lib.sh`](deploy/lib.sh.md)                                                       | Shared shell helpers for the launcher, deploy and check scripts: processes, dependencies, secrets, addresses. |
| [`load-env.sh`](deploy/load-env.sh.md)                                             | Loads gigachad's environment file into the script that sources it, without overriding variables already set. |
| [`run-production-genai-host.sh`](deploy/run-production-genai-host.sh.md)           | Launcher of production's genai-host: loads secrets and the environment file, then starts the common launcher. |
| [`tailscale-serve.sh`](deploy/tailscale-serve.sh.md)                               | Opens a local port to the private Tailnet over HTTPS, for the backend or the preview gate. |

## Entry points

- [`deploy/gigachad-bot-backup.timer`](deploy/gigachad-bot-backup.timer.md) — Weekly backup of production's database
- [`deploy/gigachad-bot-dev.service`](deploy/gigachad-bot-dev.service.md) — Development stack as a systemd user service
- [`deploy/gigachad-bot-genai-host.service`](deploy/gigachad-bot-genai-host.service.md) — Production genai-host service
- [`deploy/gigachad-bot-pi-engine.service`](deploy/gigachad-bot-pi-engine.service.md) — Pi engine service
- [`deploy/gigachad-bot-preview-gate.service`](deploy/gigachad-bot-preview-gate.service.md) — Production preview gate service
- [`deploy/gigachad-bot.service`](deploy/gigachad-bot.service.md) — Production backend service
- [`deploy/install-systemd-service.sh`](deploy/install-systemd-service.sh.md) — Installing the app's systemd user services
- [`deploy/tailscale-serve.sh`](deploy/tailscale-serve.sh.md) — Tailnet access setup, run by hand for production and by run-backend.sh --tailscale in development

## Imported by

- [`genai-host/src/engine/`](genai-host/src/engine.md)
- [`genai-host/src/tools/`](genai-host/src/tools.md)
- [`pi-extensions/`](pi-extensions.md)
- [`src/frontend/`](src/frontend.md)
