# `run-preview-gate.sh`

Starts the shared preview gate, through which a browser reaches the app previews of factory tasks and sessions.
Entry: Preview gate launcher

Consumes:
- The gate program in src/backend and the uvicorn of the checkout's Python environment
- The shared environment file through `deploy/load-env.sh`, for `GIGACHAD_CORS_ORIGINS`
- `bun` behind the mise shims, in `~/.local/bin` or in linuxbrew, with which the gate reads the machine settings

Provides:
- The gate on the shared previewGate address of deploy/addresses.json, for run.sh in development and for production with `--prod`

Invariants:
- Development lets the local login pass; `--prod` admits only Tailnet logins that hold the host capability
- The launcher sets PATH itself: its systemd unit has only the bare one, and without `bun` the gate refuses the machine's Tailscale name
- `GIGACHAD_ENV` is set after the environment file is loaded, so the file cannot turn production into development

Facts:
- The gate process holds every variable of the environment file, not only the origin list
- A malformed environment file stops the start; a missing one does not, unless `GIGACHAD_ENV_FILE` names it
- The port is fixed: development and production share it, and a gate already listening is reused whichever profile started it
- It installs nothing, so the Python environment has to exist already

## Directory

- [`.`](../module-map.md)
