# `run-genai-host.sh`

Starts genai-host, the service through which the backend reaches models, usage data and agent threads.
Entry: genai-host launcher

genai-host also serves the tools agents call back into the app with. The script installs the workspace, matches the Pi SDK to the installed Pi, waits until the service answers and then watches it, so its caller knows when to start it again.

Consumes:
- deploy/lib.sh for the port check, waiting and the workspace install
- `bun` on PATH, and `pi` to find the SDK version
- GIGACHAD_TOOLS_TOKEN from the caller's environment, passed through and never written to a file

Provides:
- genai-host on 127.0.0.1:8300 and its tool server on 8320 by default
- Exit status 0 when an instance already listens, bun is missing or the script is told to stop, 75 when a commit changed its sources, 1 for any other end

Invariants:
- Only an instance this script started is stopped on exit
- It is started with plain `bun`, not `bun run`: that puts node_modules/.bin first on PATH, and the service would find the npm copy of `pi` instead of the installed one

Facts:
- Without bun it prints a notice and exits 0, so the caller treats the service as skipped
- The Pi SDK is installed to match the installed Pi without saving it, because both read and write the same credentials and model files; offline, the present SDK stays
- Following commits (GENAI_HOST_FOLLOW_COMMITS=1) sees committed changes only: uncommitted edits need a restart by hand

## Directory

- [`.`](../module-map.md)
