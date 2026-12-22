# `deploy`

?

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                                             | Description |
| ------------------------------------------------------------------------------------------------ | --- |
| [`backup-learnharness.sh`](deploy/backup-learnharness.sh.md)                                     | Backs up learn mode's LearnHarness data, or restores one backup into an empty home. |
| [`gigachad-bot-learnharness-backup.service`](deploy/gigachad-bot-learnharness-backup.service.md) | ? |
| [`gigachad-bot-learnharness-backup.timer`](deploy/gigachad-bot-learnharness-backup.timer.md)     | ? |
| [`gigachad-bot-learnharness-gate.service`](deploy/gigachad-bot-learnharness-gate.service.md)     | ? |
| [`gigachad-bot-learnharness.service`](deploy/gigachad-bot-learnharness.service.md)               | ? |
| [`gigachad-bot-pi-engine.service`](deploy/gigachad-bot-pi-engine.service.md)                     | systemd user unit for the keeper of harness-bridge's Pi engine service. |
| [`gigachad-bot-pi-host.service`](deploy/gigachad-bot-pi-host.service.md)                         | systemd user unit running production pi-host on port 8301. |
| [`gigachad-bot-preview-gate.service`](deploy/gigachad-bot-preview-gate.service.md)               | ? |
| [`gigachad-bot-t3-engine.service`](deploy/gigachad-bot-t3-engine.service.md)                     | systemd user unit for the t3 engine, shared by development and production. |
| [`gigachad-bot.service`](deploy/gigachad-bot.service.md)                                         | ? |
| [`install-systemd-service.sh`](deploy/install-systemd-service.sh.md)                             | Install the user services from a production worktree. It never starts them, retired ones it stops and removes. |
| [`lib.sh`](deploy/lib.sh.md)                                                                     | Shared helpers for the launcher scripts. Source it, do not run it. |
| [`load-env.sh`](deploy/load-env.sh.md)                                                           | Sourced by launchers to load the gigachad env file into the shell without overriding inherited variables. |
| [`run-production-learnharness.sh`](deploy/run-production-learnharness.sh.md)                     | Production learn mode, picked by the argument: |
| [`run-production-pi-host.sh`](deploy/run-production-pi-host.sh.md)                               | Production pi-host (run-pi-host.sh): the completion gateway, usage service and engine bridge of the production backend,… |
| [`tailscale-serve.sh`](deploy/tailscale-serve.sh.md)                                             | Configures Tailnet-only HTTPS ingress; it never makes the backend public. |
