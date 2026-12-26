# `deploy/gigachad-bot-catch-up.service`

One-shot systemd service that deploys on this host what other hosts landed.

Consumes:
- `redeploy.sh catch-up` of the production checkout

Provides:
- The job the catch-up timer starts

Facts:
- The deploy restarts other units, never this one; its start may take up to 30 minutes

## Directory

- [`deploy/`](../deploy.md)
