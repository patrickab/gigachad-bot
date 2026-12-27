# `factory/preview_sample_plan.ts`

Writes the records of a sample plan with a merged, a running and a blocked wave, for a claimed app to show.

A wave is a group of factory tasks that land together. The script starts no agent; it is run by preview_sample_plan.py.

Consumes:
- One JSON argument `{repo, planName, worktree}`
- The factory's own modules for brainstorm, plan, wave and task records
- PI_CODING_AGENT_DIR and MEMORY_STORE_ROOT as the only places written

Provides:
- A brainstorm, a plan store and three waves of the sample repository

Facts:
- The running wave's lock names process 1, so that it does not read as interrupted
- The task session files are written by hand as JSONL with the factory's custom entries, not through a factory module
- The branches and the worktree the records name do not exist

## Directory

- [`factory/`](../factory.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../packages/agent-factory/src/answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../packages/agent-factory/src/base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../packages/agent-factory/src/base/lock.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../packages/agent-factory/src/base/store.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../packages/agent-factory/src/plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../packages/agent-factory/src/plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../packages/agent-factory/src/plan/plan-store.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../packages/agent-factory/src/task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../packages/agent-factory/src/task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../packages/agent-factory/src/wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../packages/agent-factory/src/wave/wave-store.ts.md)
