# `redeploy.sh`

The one way to deploy production: updates its checkout, takes dependencies and restarts the services.
Entry: Production deploy

Runs either as a full deploy from the app's deploy button or by itself after the agent factory has landed work, in which case it pushes the commit first. It moves the production worktree to origin/master, restarts the affected services (a full deploy always the backend and the preview gate) and writes a report. Restarting genai-host is handed to a separate systemd job that the deploy does not wait for.

Consumes:
- deploy/lib.sh for addresses, the state folder, waiting helpers and the mapping from changed files to service areas
- The main checkout's installed packages: production snapshots the C4 service's node_modules and overlays its Python environment
- The installed systemd user units of the backend, genai-host, preview gate and Pi engine
- `agent-subvol` and `agent-venv` on PATH

Provides:
- A landing made live, called by factory.yaml's after_land hook
- The factory release promoted when a landing changed the agent factory's code
- Exit 1 with the failed steps and the report path as last output lines, which is how the factory's supervisor learns of a failure

Invariants:
- Full and landed runs hold one lock, so two never overlap
- It re-runs itself in an environment of its own, which takes HOME, LANG, the two checkout paths, the SSH agent socket and, when set, XDG_STATE_HOME, PI_CODING_AGENT_DIR and MEMORY_STORE_ROOT from the calling shell and drops the rest
- A PI_CODING_AGENT_DIR that is an agent session's private folder (<agent folder>/harness-bridge/launch/<id>/agent) becomes <agent folder> before anything uses it, else pi update would miss the user's packages
- A deploy does not restart the Pi service itself, which holds running threads: it restarts its keeper, which replaces an older service once that is idle
- The Python, frontend and C4 lockfiles of the commit to deploy equal the main checkout's, else the run stops before anything is switched; bun.lock is not compared

State:
- Reports in the folder deploys of gigachad's state folder (XDG_STATE_HOME, default ~/.local/state)
- Failures not yet told to anyone in deploy-failures.pending beside them

Facts:
- A landed deploy takes everything between production's commit and origin/master, so earlier pushed work goes live with it
- Uncommitted changes to tracked files in the production worktree fail a run that has something to deploy; a landed branch other than master is only pushed
- The genai-host restart job starts from the user manager's environment, so the three folder variables are handed to it explicitly
- A full deploy looks only at genai-host/ and deploy/addresses.json to decide on a genai-host restart (or at a changed Pi version or a dead service): a change only under packages/ does not request it
- Runs for an upstream repository also store their failures as pending, including those they just reported from earlier runs
- When the shared Python environment cannot start uvicorn, production installs its own with `uv sync --frozen`
- Changed unit files are reported and deploy/install-systemd-service.sh has to be run by hand, except on a host that still has genai-host's unit under its former name, where the run installs the units

## Directory

- [`.`](../module-map.md)
