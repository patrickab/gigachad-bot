# `factory.yaml`

Configures the agent factory's hooks and gates for this repository: install, type check, test run and push on land.

Consumes:
- bun, git and the factory's FACTORY_REPO and FACTORY_BRANCH environment variables

Provides:
- after_create and after_merge hooks run `bun install --frozen-lockfile`
- after_land pushes the branch to origin
- gates and task_gates run `bun run types`; task_gates and merge_gates also run `bun test`

Invariants:
- The memory-store commit is pinned in bun.lock; `--frozen-lockfile` fails a merge when package.json and bun.lock disagree

## Directory

- [`.`](../module-map.md)
