# `deploy/install-systemd-service.sh`

Installs and enables the production systemd user units from a production worktree, without starting them.
Entry: Production service installation, run by hand, or by redeploy.sh while genai-host's former unit is still installed

Consumes:
- A synced production .venv holding uvicorn
- Executable launchers for the backend, genai-host, the Pi engine and the preview gate

Provides:
- The four gigachad-bot units copied into the user's systemd directory and enabled, with the start command printed

Invariants:
- Every unit that production needs is listed in the script's `units`; another unit file beside it is not installed
- It never starts or restarts a service

Facts:
- The units themselves name ~/git/gigachad-bot-prod: running the script from another worktree checks that worktree's launchers but installs units that run the production one
- A changed unit file takes effect only after this script copied it again

## Directory

- [`deploy/`](../deploy.md)
