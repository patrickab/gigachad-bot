# `factory.yaml`

The agent factory's per-repo config for gigachad-bot: hooks, gate commands per stage, preview and review-preview setup.

Read by the factory from the repo's default branch. Its gate sections set what each stage runs: quick checks after a coder turn, changed-only suites when a task merges into its wave branch, the full suite before a wave lands.

Consumes:
- factory/gates.sh as the one gate pipeline
- redeploy.sh for after_land

Provides:
- gates: `gates.sh --changed --reuse lint types` after every coder turn
- task_gates: `gates.sh --changed --reuse` (every step the change reaches) when a task merges into the wave branch
- merge_gates: full `gates.sh`, then `--changed --reuse desktop`, before a wave merges and lands
- review_preview.user_visible globs (src/frontend/**, pi-host/src/**, src/backend/routes/**): a task review touching them runs in a started preview with a browser
- preview section: processes, env and live-preview setup for task and workspace previews

Invariants:
- A task's merge runs the `gates` command first (lint, types on the rebased tree) and `task_gates` second, one after the other

## Directory

- [`.`](../module-map.md)
