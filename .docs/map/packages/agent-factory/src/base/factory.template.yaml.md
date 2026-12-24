# `packages/agent-factory/src/base/factory.template.yaml`

Commented starting point for a repository's factory.yaml: its checks, hooks and factory settings.

It is the basis of every drafted `factory.yaml` and explains each key to the person filling it in. Its comments also state what a gate command can rely on: its environment variables, exit codes and slots.

Provides:
- The gate contract for repository authors: exit 0 passes, 75 means a broken environment, anything else fails, with a short summary on stdout
- The meaning of `FACTORY_BASE`, `FACTORY_CHANGED` and `FACTORY_OWN_TESTS`, and the optional `factory-tests:` selection line
- Sample `task_gates` that run only the tests a change reaches

Invariants:
- The lines `gates: []` and `merge_gates: []` stay exactly so: the draft step fills them by matching the whole line
- Every key shown must be one the configuration parser knows, which refuses unknown keys

Facts:
- Settings count only as committed on the default branch's tip
- Reduced test runs apply only at a task's gates; what a wave or plan lands always runs the whole suite

## Directory

- [`packages/agent-factory/src/base/`](../base.md)
