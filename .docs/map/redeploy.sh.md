# `redeploy.sh`

The one way to deploy production: updates its checkout, takes dependencies and restarts the services.
Entry: Production deploy

Runs either as a full deploy from the app's deploy button or by itself, after the agent factory has landed work (it then pushes the commit first) or to catch up with what other hosts landed. It moves the production worktree to origin/master, restarts the affected services, builds and compresses the web UI where needed and writes a report; a full deploy always restarts the backend and preview gate, builds the UI and installs the heavy jobs. Restarting genai-host is handed to a separate systemd job that the deploy does not wait for.

Consumes:
- deploy/lib.sh for addresses, the state folder, waiting helpers and the mapping from changed files to service areas
- The main checkout's installed packages: production snapshots the frontend's node_modules and overlays its Python environment
- The installed systemd user units of the backend, genai-host, preview gate and Pi engine
- `agent-subvol`, `agent-venv` and, for genai-host and Pi package updates, `pi` on PATH
- `rg` on PATH for the Pi engine's thread search, which the deploy only checks for
- The agent factory's release.ts and upstream-runner.ts, run with bun, to list its folders, promote a release and update the main checkout
- scripts/compress_ui.py of the production checkout, run with its .venv on every UI build

Provides:
- A landing made live, called by factory.yaml's after_land hook
- A catch-up with other hosts' landings, which first brings the main checkout up to date
- A request to the other hosts to catch up (POST /api/deploy/catch-up), after a landing on master or a full deploy that brought something new
- The update of the pi-context-prune package after a landing on its current branch
- The factory release promoted when a landing changed the agent factory, the merge queue or the agent definitions in `agents/`
- Exit 1 with the failed steps and the report path as last output lines, which is how the factory's supervisor learns of a failure
- A UI build switched to only after it built and compressed; a failure of either keeps the former UI
- The heavy jobs' environment (src/heavy_jobs/.venv) of the production worktree, installed as the last area; a failure is a failed step and stays owed, the areas before it are already live

Invariants:
- Full, landed and catch-up runs hold one lock, so two never overlap; the genai-host restart job does not take it
- It re-runs itself in an environment of its own, which takes HOME, LANG, the two checkout paths, the SSH agent socket and, when set, XDG_STATE_HOME, PI_CODING_AGENT_DIR and MEMORY_STORE_ROOT from the calling shell and drops the rest
- A PI_CODING_AGENT_DIR that is an agent session's private folder (<agent folder>/harness-bridge/launch/<id>/agent) becomes <agent folder> before anything uses it, else pi update would miss the user's packages
- A deploy does not restart the Pi service itself, which holds running threads: the genai-host job restarts its keeper, which replaces an older service once that is idle
- The Python and frontend lockfiles of the commit to deploy equal the main checkout's, else the run stops before anything is switched; bun.lock is not compared
- A backend or preview gate that does not come up is reported and the run goes on, failing at its end: the next run compares from the new HEAD and would take the areas behind it as unchanged
- Only a full deploy, a catch-up and the genai-host restart job store failures as pending: runs of the after_land hook, an upstream's included, show theirs in their own output, and storing them would fail the next landed run again

State:
- Reports in the folder deploys of gigachad's state folder (XDG_STATE_HOME, default ~/.local/state)
- Failures not yet told to anyone in deploy-failures.pending beside them
- What is deployed is read from the production worktree's HEAD; areas a run began and did not finish are listed in deploy-owed
- caught-up keeps the origin/master commit of the last catch-up that ran through; catch-up-tries the commit, count and time of catch-ups that did not finish, and a full deploy removes it
- UI builds in ui/<time>-<commit> of the state folder, ui/current linking the served one, the last five kept

Facts:
- A UI build first waits for an install in the main checkout (after_merge) and holds .git/packages.lock shared while copying; after 300 s, or on a cut-off npm install, the former UI stays
- A failing catch-up to one commit waits longer before each retry and stops after five tries until a new commit or a full deploy
- A UI build retakes the frontend's node_modules also when their npm listing (.package-lock.json) differs from the main checkout's, not only when the range changed the lockfile
- A PATH without rg is a `failed pi engine` step on full, landed-master and catch-up runs, also when the unit is already running; the run goes on and the engine is still started, and the genai-host restart job does not check it
- The bun workspace's packages are not installed or copied here: the launchers of the backend, genai-host and the Pi engine install them at start when bun.lock is newer than node_modules
- Steps that still end the run after the production worktree moved, and so skip the areas behind them: the dependency steps, and a genai-host restart job that cannot be started
- The start limit of the backend has to stay above what run-backend.sh may take: bun install plus up to 30 s for each of three helper services
- The start limit counts checks one second apart; a check against a port that is open but does not answer adds up to 2 s, so such a wait lasts longer than the limit says
- A failed `systemctl restart` of the backend or the preview gate is reported as `failed deploy` with the command, not under the service's own step
- A landed deploy takes everything between production's commit and origin/master, so earlier pushed work goes live with it
- Uncommitted changes to tracked files in the production worktree fail a run that has something to deploy; a landed branch other than master is only pushed
- The genai-host restart job starts from the user manager's environment, so the three folder variables are handed to it explicitly
- Full and landed deploys request the genai-host restart by the mapping of changed files, which counts packages/ except the agent factory and the merge queue, and the agents' hand-over contracts (.ts files below agents/, agents/package.json); a full deploy also requests it when the installed Pi version differs from the served one or genai-host is down
- A request made while the restart job runs is taken as already pending, also when the job has restarted genai-host already and only waits for it
- A full deploy does not promote the factory release, also when its packages changed
- A landed deploy promotes the factory release also while factory work runs, unlike the factory's own promote action
- When the shared Python environment cannot start uvicorn, production installs its own with `uv sync --frozen`
- Changed unit files are only reported: deploy/install-systemd-service.sh has to be run by hand
- The heavy jobs' environment is the one install of Python packages from the network in a normal deploy: it is not taken from the main checkout

## Directory

- [`.`](../module-map.md)
