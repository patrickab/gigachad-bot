# `README.md`

Public introduction: what GigaChad Bot can do, how to run it locally, and where the deeper documents are.
Entry: Introduction and local setup for people

Consumes:
- run.sh and scripts/setup-postgres.sh, whose behaviour the setup section describes
- deploy/addresses.json, the home of the ports and loopback addresses the setup section repeats for reading

Provides:
- Requirements and first-start steps for running the development stack locally
- The switches that turn optional services off: GIGACHAD_GENAI_HOST=0 and GIGACHAD_FACTORY=0
- The way to the full setup of a new machine, which is a section of .docs/deployment.md, and to the per-machine settings in packages/machine-settings

Facts:
- Secrets belong in ~/.secrets as `export` lines; plain settings belong in the XDG config folder's gigachad-bot/env as KEY=value lines. The exception for provider keys of agent threads stands only in .docs/deployment.md
- The local launchers are for development only; production is covered by the deployment runbook
- It asks for the Pi version pinned in genai-host/package.json, while run-genai-host.sh installs the SDK of whatever Pi is installed and says the manifest names no version: trust the script

## Directory

- [`.`](../module-map.md)
