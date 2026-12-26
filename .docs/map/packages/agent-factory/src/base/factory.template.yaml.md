# `packages/agent-factory/src/base/factory.template.yaml`

Commented starting point for a repository's factory.yaml: its checks, hooks and factory settings.

It is the basis of every drafted `factory.yaml` and explains the keys to the person filling it in. Its comments also state what a gate command can rely on (its environment variables, exit codes and booked cores) and which agents get a folder prepared by the hooks.

Consumes:
- The default sizes of the pi-slots and the reading folders and the order of the core budget, which src/pool owns and the comments restate: a change there makes them wrong
- The default finding categories of `memory-store/report-finding`, whose names a comment restates

Provides:
- The gate contract for repository authors: exit 0 passes, 75 means a broken environment, anything else fails, with a short summary on stdout
- The meaning of `FACTORY_TEST_JOBS`, `FACTORY_BASE`, `FACTORY_CHANGED` and `FACTORY_OWN_TESTS`, and the optional `factory-tests:` selection line
- Sample `task_gates` that run only the tests a change reaches

Invariants:
- The empty gate list lines such as `gates: []` and `merge_gates: []` stay exactly so: the draft step fills them by matching the whole line
- Every key shown must be one the configuration parser knows, which refuses unknown keys

Facts:
- Roles that only read work in bare folders where `after_create` does not run
- `changelog` is switched on here although a missing key means off, so drafted repositories get landings written to CHANGELOG.md
- Settings and `categories_findings` count only as committed on the default branch's tip
- Reduced test runs apply at a task's gates and at a workspace's landing; what a wave or plan lands is judged by `merge_gates` in full
- Nothing copies packages into the worktree of a gate proof: it gets them only from `after_create`

## Directory

- [`packages/agent-factory/src/base/`](../base.md)
