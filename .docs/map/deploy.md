# `deploy`

?

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                               | Description |
| ---------------------------------------------------------------------------------- | --- |
| [`gigachad-bot-genai-host.service`](deploy/gigachad-bot-genai-host.service.md)     | Systemd user unit that keeps production's genai-host running, the service for model calls, agent threads and tools. |
| [`gigachad-bot-pi-engine.service`](deploy/gigachad-bot-pi-engine.service.md)       | Systemd user unit that keeps the Pi engine running, the shared service in which all agent threads run. |
| [`gigachad-bot-preview-gate.service`](deploy/gigachad-bot-preview-gate.service.md) | Systemd user unit that keeps the identity gate running through which Tailnet users open factory previews. |
| [`gigachad-bot.service`](deploy/gigachad-bot.service.md)                           | Systemd user unit that keeps the production backend running and points it at production's genai-host. |
| [`install-systemd-service.sh`](deploy/install-systemd-service.sh.md)               | Installs and enables the production systemd user units from a production worktree, without starting them. |
| [`lib.sh`](deploy/lib.sh.md)                                                       | Shared shell helpers for the launcher, deploy and check scripts: processes, dependencies, secrets, databases. |
| [`load-env.sh`](deploy/load-env.sh.md)                                             | Loads gigachad's environment file into the script that sources it, without overriding variables already set. |
| [`run-production-genai-host.sh`](deploy/run-production-genai-host.sh.md)           | Launcher of production's genai-host: loads secrets and the environment file, then starts the common launcher. |
| [`tailscale-serve.sh`](deploy/tailscale-serve.sh.md)                               | Opens a local port to the private Tailnet over HTTPS, for the production backend or the preview gate. |

## Entry points

- [`deploy/gigachad-bot-genai-host.service`](deploy/gigachad-bot-genai-host.service.md) — Production genai-host service
- [`deploy/gigachad-bot-pi-engine.service`](deploy/gigachad-bot-pi-engine.service.md) — Pi engine service
- [`deploy/gigachad-bot-preview-gate.service`](deploy/gigachad-bot-preview-gate.service.md) — Production preview gate service
- [`deploy/gigachad-bot.service`](deploy/gigachad-bot.service.md) — Production backend service
- [`deploy/install-systemd-service.sh`](deploy/install-systemd-service.sh.md) — Production service installation, run by hand
- [`deploy/tailscale-serve.sh`](deploy/tailscale-serve.sh.md) — Tailnet access setup, run by hand
