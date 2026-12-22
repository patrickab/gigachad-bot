# `factory.yaml`

Agent-factory configuration: install hooks and the type and test gates for this repository.

Tells the factory how to build this Bun package: after creating or merging a worktree it runs `bun install --frozen-lockfile`, after landing it pushes the branch to origin. Gates run `bun run types` and `bun test`, the test output cut to its last 40 lines with the exit status of bun kept.

Consumes:
- package.json scripts `types` and `test`
- FACTORY_REPO and FACTORY_BRANCH environment of the factory

Provides:
- Hooks: after_create, after_merge, after_land
- Gates: gates, task_gates, merge_gates

Facts:
- after_land sets SSH_AUTH_SOCK to /run/user/1000/ssh-agent.socket before git push
- task_gates runs only the tests; gates and merge_gates run types (merge_gates also tests)

## Directory

- [`.`](../module-map.md)
