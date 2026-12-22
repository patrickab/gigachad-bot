# `deploy/gigachad-bot-pi-engine.service`

systemd user unit for the keeper of harness-bridge's Pi engine service.

Type=notify; runs run-pi-engine.sh, whose keeper reports ready after reaching the service. KillMode=process so stopping or restarting the unit ends only the keeper, never the service or its turns.

Consumes:
- run-pi-engine.sh

Provides:
- A running Pi engine service for pi-host's `pi` engine

Invariants:
- Stopping the unit must not kill the Pi service it started (KillMode=process)

Facts:
- Not installed on this host's systemd user dir as of this audit; redeploy.sh reports `failed pi engine` for that

## Directory

- [`deploy/`](../deploy.md)
