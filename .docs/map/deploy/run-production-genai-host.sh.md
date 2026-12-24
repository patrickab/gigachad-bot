# `deploy/run-production-genai-host.sh`

Launcher of production's genai-host: loads secrets and the environment file, then starts the common launcher.

The production systemd unit runs this. It exists because genai-host reads provider API keys from its environment, which a unit file must not hold.

Consumes:
- ~/.secrets: provider API keys and GIGACHAD_TOOLS_TOKEN, the fixed tool-server token of a terminal Pi
- The environment file, by default ~/.config/gigachad-bot/env
- Ports and backend address set by the systemd unit

Provides:
- genai-host started through run-genai-host.sh with keys and configuration in its environment

Invariants:
- Secrets load before the environment file, so an exported secret wins over the same name in that file

Facts:
- Ports or backend address missing from the environment fall back to development's in run-genai-host.sh
- The script always sets GIGACHAD_ENV_FILE, so a missing environment file is an error here
- Without GIGACHAD_TOOLS_TOKEN in ~/.secrets or the environment file the tool server runs without that fixed token
- It shares development's token file and ~/.pi/agent, since both run as one host user
- Tool processes get only an allowlisted environment from genai-host, never these keys

## Directory

- [`deploy/`](../deploy.md)
