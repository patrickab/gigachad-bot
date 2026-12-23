# `factory.yaml`

The agent factory's per-repo config for gigachad-bot: hooks, gate commands per stage, preview and review-preview setup.

Read by the factory from the repo's default branch. Its gate sections set what each stage runs: quick self-repairing checks after a coder turn, type checks and only the affected tests before a merge, the full suite once per wave and after a session landed.

Consumes:
- factory/gates.sh as the one gate pipeline
- redeploy.sh for after_land

Provides:
- gates: `gates.sh --changed --reuse --fix lint types` after every coder turn and on a session's uncommitted worktree before it lands
- task_gates: `gates.sh --affected --reuse` (type checks, openapi, affected tests), what blocks a task's merge into the wave branch and a session's landing
- merge_gates: full `gates.sh`, then `--changed --reuse desktop`, once before a wave merges and in the background after a session landed
- review_preview.user_visible globs (src/frontend/**, pi-host/src/**, src/backend/routes/**): a task review touching them runs in a started preview with a browser
- preview section: processes, env and live-preview setup for task and workspace previews
- preview.live: workspace previews run on a copy of the development database without `assets` (and all that reference it), on unpinned models, as the OS user, changing only threads they created; task and review previews keep the empty database and the pinned cheap model

Invariants:
- gates_at_task_merge is false: only `task_gates` runs at a merge, so what must block one belongs there; lint does not block a merge
- An installed factory release refuses unknown top-level keys, so a new key needs a promoted release first
- preview.live.env's GIGACHAD_PREVIEW_MODEL stays a quoted empty string: a bare name is YAML null, which makes the whole preview section invalid
- GIGACHAD_OWN_THREADS_FILE must stay set while live.database is copy: the copy holds the real threads' ids

## Directory

- [`.`](../module-map.md)
