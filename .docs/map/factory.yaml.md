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
- preview.live: workspace previews run on a copy of the development database without `assets` (and all that reference it), on unpinned models, as the OS user, changing only threads they created; task and review previews keep the empty database and the pinned cheap model

Invariants:
- A task's merge runs the `gates` command first (lint, types on the rebased tree) and `task_gates` second, one after the other
- preview.live.env's GIGACHAD_PREVIEW_MODEL stays a quoted empty string: a bare name is YAML null, which makes the whole preview section invalid
- GIGACHAD_OWN_THREADS_FILE must stay set while live.database is copy: the copy holds the real threads' ids

## Directory

- [`.`](../module-map.md)
