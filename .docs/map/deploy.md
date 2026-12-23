# `deploy`

?

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                               | Description |
| ---------------------------------------------------------------------------------- | --- |
| [`gigachad-bot-pi-engine.service`](deploy/gigachad-bot-pi-engine.service.md)       | systemd user unit for the keeper of harness-bridge's Pi engine service. |
| [`gigachad-bot-pi-host.service`](deploy/gigachad-bot-pi-host.service.md)           | systemd user unit running production pi-host on port 8301. |
| [`gigachad-bot-preview-gate.service`](deploy/gigachad-bot-preview-gate.service.md) | ? |
| [`gigachad-bot.service`](deploy/gigachad-bot.service.md)                           | ? |
| [`install-systemd-service.sh`](deploy/install-systemd-service.sh.md)               | Install the user services from a production worktree. It never starts them. |
| [`lib.sh`](deploy/lib.sh.md)                                                       | Shared helpers for the launcher scripts. Source it, do not run it. |
| [`load-env.sh`](deploy/load-env.sh.md)                                             | Sourced by launchers to load the gigachad env file into the shell without overriding inherited variables. |
| [`run-production-pi-host.sh`](deploy/run-production-pi-host.sh.md)                 | Production pi-host (run-pi-host.sh): the completion gateway, usage service and engine bridge of the production backend,… |
| [`tailscale-serve.sh`](deploy/tailscale-serve.sh.md)                               | Configures Tailnet-only HTTPS ingress; it never makes the backend public. |
