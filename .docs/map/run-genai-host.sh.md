# `run-genai-host.sh`

Starts genai-host, the service through which the backend reaches models, usage data and agent threads.
Entry: genai-host launcher

genai-host also serves the tools agents call back into the app with. The script installs the workspace, matches the Pi SDK to the installed Pi, waits until the service answers and then watches it, so its caller knows when to start it again.

Consumes:
- deploy/lib.sh for addresses, the port check, waiting and the workspace install
- `bun` on PATH, and `pi` to find the SDK version
- GIGACHAD_TOOLS_TOKEN from the caller's environment, passed through and never written to a file

Provides:
- genai-host and its tool server on development's addresses of deploy/addresses.json, unless GENAI_HOST_BIND_HOST, GENAI_HOST_PORT, GIGACHAD_TOOLS_PORT or GIGACHAD_BACKEND_URL say otherwise
- Exit status 0 when an instance already listens, bun is missing or the script is told to stop, 75 when a commit changed its sources, 1 for any other end
- GIGACHAD_PERF_INSTANCE for genai-host's performance records: a value already set, else `production` when GIGACHAD_ENV_FILE is set, else `dev`

Invariants:
- Only an instance this script started is stopped on exit
- It is started with plain `bun`, not `bun run`: that puts node_modules/.bin first on PATH, and the service would find the npm copy of `pi` instead of the installed one

Facts:
- Without bun it prints a notice and exits 0, so the caller treats the service as skipped
- The Pi SDK is installed to match the installed Pi without saving it, because both read and write the same credentials and model files; offline, the present SDK stays
- Following commits (GENAI_HOST_FOLLOW_COMMITS=1) watches genai-host/, packages/, agents/contracts, agents/package.json, bun.lock and deploy/addresses.json, committed changes only: uncommitted edits need a restart by hand
- The SDK install alone sets bunfig.toml's release age to 0: Pi updates itself on release day and pins dependencies that can be days old, so with the age the install would be refused and the SDK would lag behind the Pi that writes the shared files
- The SDK install holds the checkout's packages.lock and releases it when it ends, before the service starts

## Directory

- [`.`](../module-map.md)
