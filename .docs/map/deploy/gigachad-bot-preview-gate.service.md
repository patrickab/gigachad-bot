# `deploy/gigachad-bot-preview-gate.service`

Systemd user unit that keeps the identity gate running through which Tailnet users open factory previews.
Entry: Production preview gate service

Factory previews are throwaway copies of the app that show an agent's work. This unit runs the gate that checks a visitor's Tailnet identity in front of them.

Consumes:
- run-preview-gate.sh in the production worktree, started with --prod

Provides:
- The production preview gate, restarted five seconds after a failure

Facts:
- Unlike the backend, genai-host and engine units it is hardened (NoNewPrivileges, PrivateTmp, UMask 0077)
- It sets neither PATH nor GIGACHAD_ENV_FILE, unlike the other units

## Directory

- [`deploy/`](../deploy.md)
