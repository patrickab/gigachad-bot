# `deploy/gigachad-bot-catch-up.timer`

systemd user timer that regularly has this host deploy what other hosts landed.

A message from another host reaches only a running machine, so this also catches up after the machine was off or asleep.

Consumes:
- The catch-up service of the same name

Provides:
- A run 2 minutes after startup and then 15 minutes after each run ended

## Directory

- [`deploy/`](../deploy.md)
