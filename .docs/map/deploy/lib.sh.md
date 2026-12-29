# `deploy/lib.sh`

Shared shell helpers for the launcher, deploy and check scripts: processes, dependencies, secrets, addresses.

The scripts that start, check and deploy the app source this file, so they stop processes, install packages, read secrets and find services and databases in one way. It also decides which parts of production a set of changed files forces to be redeployed.

Consumes:
- deploy/addresses.json beside this file for the port and host of a service, read with python3 at each lookup
- scripts/machine-settings.sh for this machine's name and tailnet
- ~/.secrets for passwords and keys, when it exists
- genai-host's gateway token file, created here when missing
- GIGACHAD_DEPS_SYNCED from the caller, which says the Python dependencies are already synced

Provides:
- The shell reader of the app's addresses: prints an entry's host and port, and fails with a message on stderr for an unknown section, entry or part
- This machine's own tailnet URL; unreadable machine settings give a warning and success, so a service starts without it
- The shell resolvers of gigachad's state folder and of Pi's agent folder, each following its environment variable, and the default notes folder (ZK_ROOT)
- Stopping processes or a process tree gracefully, then by force, without hanging on a stuck process
- Freeing a port from an orphaned process of one folder
- One install of the root bun workspace at a time, only when node_modules is missing or older than the root manifest, genai-host's manifest or the lockfile
- Installs of the frontend (after updating git submodules) and of the root workspace under the packages.lock of the checkout's git folder, which copies of the checkout's packages wait for
- The gateway address and gateway-only token in the environment of the Pi engine
- The mapping from changed paths to the areas to redeploy: backend, genai-host, factory, frontend, heavy-jobs
- One install command for the heavy jobs' environment (src/heavy_jobs) of a given checkout

Invariants:
- A path no deploy rule names redeploys the backend; docs (.docs/, root Markdown), tests (tests/, src/lib/*/tests/, conftest.py), factory/ and factory.yaml need nothing
- The gateway token file is written completely to an owner-only draft and then hard-linked into place, as genai-host's own token loader does (genai-host/src/auth.ts): no reader sees a partial file and the first of two writers wins
- The gateway token does not enter a command line or a log

Facts:
- The address file is found relative to the path this file was sourced by: a script that sources it by a relative path and then changes directory breaks the lookup
- The factory area is marked only for paths below the folders passed to deploy_areas; agents/, packages/agent-factory and packages/merge-queue otherwise redeploy nothing
- A .ts file below agents/ or agents/package.json (the agents' contracts) redeploys genai-host, which loads them
- A change to another package below packages/, also one the factory depends on, redeploys genai-host
- A changed root package.json or bun.lock redeploys backend and genai-host: the C4 service, which the backend's launcher runs, uses the workspace's packages
- A change below perf/ redeploys backend and genai-host
- scripts/compress_ui.py redeploys the frontend, like a file under src/frontend/
- A changed deploy/addresses.json redeploys backend, genai-host and frontend
- A change below src/heavy_jobs/ is an area of its own, heavy-jobs
- GIGACHAD_ENV_FILE being set marks a process as a production unit: the gateway address then defaults to production's genai-host instead of development's; GENAI_HOST_PORT overrides the port
- An existing but empty gateway token file is not replaced: the export fails and says to delete it
- A replaced gateway token needs an engine restart, since the engine's children inherit it
- Freeing a port spares any process with a `run*.sh` launcher among its ancestors, so renaming launchers away from that pattern would make a live stack look orphaned
- Production and development PostgreSQL each have their own password variable
- Production is a worktree with a git folder of its own, so its launchers take another packages.lock than the main checkout's and do not wait for the deploy that restarts them
- The workspace install skips packages.lock in a checkout without git

## Directory

- [`deploy/`](../deploy.md)
