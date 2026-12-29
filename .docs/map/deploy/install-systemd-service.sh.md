# `deploy/install-systemd-service.sh`

Installs and enables the production user services, or on request the development one, without starting them.
Entry: Installing the app's systemd user services

Consumes:
- Without an argument: the checkout's .venv holding uvicorn and executable launchers for the backend, genai-host, the Pi engine and the preview gate
- With --development: an executable run.sh

Provides:
- Without an argument: the backend, genai-host, Pi engine and preview gate services and the catch-up and backup timers, installed and enabled
- The services the two timers start are installed but not enabled
- With --development: the development stack's service alone
- Unit files copied with mode 0644 into the user's systemd folder, a daemon reload and the start command printed

Invariants:
- Without --development the development unit is not installed: a production host must not get the development stack
- A unit file beside the script is installed only when a `units` list or the loop over the timer-started services names it
- It does not start or restart a service

Facts:
- The units run fixed checkouts (production ~/git/gigachad-bot-prod, development ~/git/gigachad-bot): running the script from another worktree checks that worktree's launchers but installs units that run the fixed one
- A changed unit file in deploy/ reaches systemd only when this script copies it again

## Directory

- [`deploy/`](../deploy.md)
