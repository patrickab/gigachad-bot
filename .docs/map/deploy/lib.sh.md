# `deploy/lib.sh`

Shared shell helpers for the launcher, deploy and check scripts: processes, dependencies, secrets, databases.

The scripts that start, check and deploy the app source this file, so they stop processes, install packages, read secrets and find the databases in one way. It also decides which services a set of changed files forces to be redeployed.

Consumes:
- ~/.secrets for passwords and keys, when it exists
- genai-host's gateway token file, created here in the same way when missing
- Flags from run.sh that say dependencies are already installed (GIGACHAD_DEPS_SYNCED, GIGACHAD_FRONTEND_DEPS_INSTALLED)

Provides:
- Stopping a process tree gracefully, then by force, without hanging on a stuck process
- One install of the root bun workspace at a time, only when a manifest or the lockfile is newer than node_modules
- The gateway address and gateway-only token in the environment of the Pi engine
- The mapping from changed paths to the services to redeploy: backend, genai-host, factory

Invariants:
- A path no deploy rule names redeploys the backend; only frontend, docs, tests, factory files and root Markdown need nothing
- The gateway token file is created exclusively and with owner-only rights, as genai-host's own token loader does, so whichever starts first wins
- The gateway token never enters a command line or a log

Facts:
- GIGACHAD_ENV_FILE being set is what marks a process as a production unit: the gateway port then defaults to 8301 instead of 8300
- A replaced gateway token needs an engine restart, since the engine's children inherit it
- packages/agent-factory is matched before the other packages: it redeploys the factory, the others genai-host
- Freeing a port spares any process with a `run*.sh` launcher among its ancestors, so renaming launchers away from that pattern would make a live stack look orphaned
- Production PostgreSQL is 127.0.0.2:5433, development 127.0.0.1:5432, each with its own password variable
- The frontend install skips when its flag is set because it rewrites node_modules, which the backend's reloader would run into

## Directory

- [`deploy/`](../deploy.md)
