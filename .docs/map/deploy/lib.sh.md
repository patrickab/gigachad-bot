# `deploy/lib.sh`

Shared shell helpers for the launcher, deploy and check scripts: processes, dependencies, secrets, addresses.

The scripts that start, check and deploy the app source this file, so they stop processes, install packages, read secrets and find services and databases in one way. It also decides which parts of production a set of changed files forces to be redeployed.

Consumes:
- deploy/addresses.json of its own checkout for the port and host of a service, read with python3 at each lookup
- ~/.secrets for passwords and keys, when it exists
- genai-host's gateway token file, created here when missing
- GIGACHAD_DEPS_SYNCED from run.sh, which says the Python dependencies are already synced

Provides:
- The shell reader of the app's addresses: prints an entry's host and port, and fails with a message on stderr for an unknown section, entry or part
- The shell's one resolver of gigachad's state folder and of Pi's agent folder, each following its environment variable
- Stopping a process tree gracefully, then by force, without hanging on a stuck process
- One install of the root bun workspace at a time, only when node_modules is missing or older than the root manifest, genai-host's manifest or the lockfile
- Installs of the frontend and of the root workspace under the packages.lock of the checkout's git folder, which copies of the main checkout's packages wait for
- The gateway address and gateway-only token in the environment of the Pi engine
- The mapping from changed paths to the areas to redeploy: backend, genai-host, factory, frontend, heavy-jobs
- One install command for the heavy jobs' environment (src/heavy_jobs/.venv) of a given checkout, used by the backend's launcher and the deploy

Invariants:
- A path no deploy rule names redeploys the backend; only docs, tests (tests/, src/lib/*/tests/, conftest.py), factory files and root Markdown need nothing
- The gateway token file is written completely to an owner-only draft and then hard-linked into place, as genai-host's own token loader does (genai-host/src/auth.ts): no reader sees a partial file and the first of two writers wins
- The gateway token never enters a command line or a log

Facts:
- The address file is found relative to the path this file was sourced by: a script that sources it by a relative path and then changes directory breaks the lookup
- Each address lookup starts a Python of its own
- GIGACHAD_ENV_FILE being set is what marks a process as a production unit: the gateway address then defaults to production's genai-host instead of development's
- An existing but empty gateway token file is not replaced: the export fails and says to delete it
- A replaced gateway token needs an engine restart, since the engine's children inherit it
- A changed root package.json or bun.lock redeploys backend and genai-host: the C4 service, which the backend's launcher starts, runs on the workspace's packages too
- A change below perf/ redeploys backend and genai-host, but not the factory
- A .ts file below agents/ or agents/package.json (the agents' hand-over contracts, which genai-host loads too) marks both the factory and genai-host areas
- The rest of agents/, packages/agent-factory and packages/merge-queue mark the factory area alone; a change to another package, also one the factory depends on such as machine-settings, marks genai-host
- Freeing a port spares any process with a `run*.sh` launcher among its ancestors, so renaming launchers away from that pattern would make a live stack look orphaned
- scripts/compress_ui.py redeploys the frontend, like a file under src/frontend/
- A changed deploy/addresses.json redeploys backend, genai-host and frontend
- Production and development PostgreSQL each have their own password variable; no environment variable overrides address or port
- A change below src/heavy_jobs/ is an area of its own, heavy-jobs, that restarts nothing: its programs start from the checkout for each job
- Production is a worktree with a git folder of its own, so its launchers take another packages.lock than the main checkout's and never wait for the deploy that restarts them
- The workspace install skips packages.lock in a checkout without git

## Directory

- [`deploy/`](../deploy.md)
