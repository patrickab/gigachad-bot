# `deploy/install-systemd-service.sh`

Installs and enables the production system services, or on request the development one, without starting them.
Entry: Service installation, run by hand, or by redeploy.sh while genai-host's former unit is still installed

Consumes:
- Without an argument: a synced production .venv holding uvicorn and executable launchers for the backend, genai-host, the Pi engine and the preview gate
- With --development: an executable run.sh

Provides:
- The four production units, or with --development the development unit alone, copied into the user's systemd directory and enabled, with the start command printed

Invariants:
- Without --development the development unit is not installed: a production host must not get the development stack
- A unit file beside the script is installed only when a `units` list names it
- It never starts or restarts a service

Facts:
- The units name fixed checkouts (~/git/gigachad-bot-prod, for development ~/git/gigachad-bot): running the script from another worktree checks that worktree's launchers but installs units that run the fixed one
- A changed unit file takes effect only after this script copied it again

## Directory

- [`deploy/`](../deploy.md)
