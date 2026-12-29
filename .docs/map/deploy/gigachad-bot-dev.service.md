# `deploy/gigachad-bot-dev.service`

systemd user service that keeps the development stack of the main checkout running.
Entry: Development stack as a systemd user service

It runs `run.sh`, which starts the development stack, without a terminal. A production host never gets this service.

Consumes:
- ~/git/gigachad-bot/run.sh; the unit is skipped where that file is missing
- uv, node, bun, mise and pi from the folders its own PATH names

Provides:
- The development stack, restarted 5 seconds after a failure

Invariants:
- Only `install-systemd-service.sh --development` installs it
- Settings of one machine or person go into a drop-in (gigachad-bot-dev.service.d/), not into this file

Facts:
- PATH is spelled out because the user manager's PATH is bare: a tool installed elsewhere is not found
- KillMode=mixed with 60 seconds to stop, because run.sh traps TERM and stops its own children

## Directory

- [`deploy/`](../deploy.md)
