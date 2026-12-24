# `run-preview-gate.sh`

Starts the shared preview gate, through which a browser reaches the app previews of factory tasks and sessions.
Entry: Preview gate launcher

Consumes:
- The gate program in src/backend and the uvicorn of the checkout's Python environment

Provides:
- The gate on the shared previewGate address of deploy/addresses.json, for run.sh in development and for production with `--prod`

Invariants:
- Development lets the local login pass; `--prod` admits only Tailnet logins that hold the host capability

Facts:
- The port is fixed: development and production share it, and a gate already listening is reused whichever profile started it
- It installs nothing, so the Python environment has to exist already

## Directory

- [`.`](../module-map.md)
