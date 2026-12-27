# `run-pi-engine.sh`

Starts the Pi engine: the long-lived service that holds the running coding-agent process of every thread.
Entry: Pi engine launcher

It runs a keeper process that starts the Pi service and stays with it. The service is kept apart from genai-host so that restarting genai-host never ends a running agent thread.

Consumes:
- genai-host's keeper program and the workspace's harness-bridge package, which owns the service
- deploy/lib.sh for the workspace install and the gateway address and token

Provides:
- The engine genai-host connects to, run as gigachad-bot-pi-engine.service, or by run.sh when that unit is not installed
- GIGACHAD_PERF_INSTANCE for the service's performance records: a value already set, else `production` when GIGACHAD_ENV_FILE is set, else `dev`

Invariants:
- The completion gateway's address and token are exported before the start: the service keeps the environment of whoever started it, and its Pi processes inherit it
- Started before genai-host, which does not start the service itself but waits for a running one

Facts:
- The environment file is read only when GIGACHAD_ENV_FILE names one: the systemd unit does, also when development uses it, while run.sh starts the script without one
- Plain `bun` is required: `bun run` would put node_modules/.bin first on the PATH the Pi processes inherit
- Missing bun is an error here, unlike in run-genai-host.sh

## Directory

- [`.`](../module-map.md)
