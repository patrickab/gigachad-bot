# `redeploy.sh`

The one way to deploy production: updates its checkout, takes dependencies and restarts only what changed.
Entry: Production deploy

Runs either as a full deploy from the app's deploy button or by itself after the agent factory has landed work, in which case it pushes the commit first. It moves the production worktree to origin/master, restarts the affected services and writes a report. Restarting genai-host is handed to a separate systemd job that the deploy does not wait for.

Consumes:
- deploy/lib.sh for waiting helpers and the mapping from changed files to service areas
- The main checkout's installed packages: production snapshots its node_modules and overlays its Python environment
- The installed systemd user units of the backend, genai-host, preview gate and Pi engine
- `agent-subvol` and `agent-venv` on PATH

Provides:
- A landing made live, called by factory.yaml's after_land hook
- The factory release promoted when a landing changed the agent factory's code
- Exit 1 with the failed steps and the report path as last output lines, which is how the factory's supervisor learns of a failure

Invariants:
- Full and landed runs hold one lock, so two never overlap
- It re-runs itself in an empty environment, so nothing from the calling shell reaches git, uv, npm or the units
- The Pi service itself is never restarted: it holds running threads, only its keeper is
- Lockfiles of the commit to deploy equal the main checkout's, else the run stops before anything is switched

State:
- Reports in ~/.local/state/gigachad-bot/deploys
- Failures not yet told to anyone in deploy-failures.pending beside them

Facts:
- A landed deploy takes everything between production's commit and origin/master, so earlier pushed work goes live with it
- Uncommitted changes in the production worktree fail the run; a landed branch other than master is only pushed
- A full deploy looks only at genai-host/ to decide on a genai-host restart (or at a changed Pi version or a dead service): a change only under packages/ does not request it
- Runs for an upstream repository also store their failures as pending, including those they just reported from earlier runs
- When the shared Python environment cannot start uvicorn, production installs its own with `uv sync --frozen`
- Changed unit files are only reported: deploy/install-systemd-service.sh has to be run by hand

## Directory

- [`.`](../module-map.md)
