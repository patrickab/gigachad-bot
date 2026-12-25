# `packages/agent-factory/src/wave/wave-remove.ts`

Removes a wave and its tasks, and its branch only when no unmerged work can be lost; its log stays on disk

This is what the waves.remove action runs on a wave (a group of coding tasks sharing one branch). It refuses while a runner drives the wave, while other waves depend on it, or while a task's work would be dropped without permission.

Consumes:
- The wave's log, its task records and the list of open waves
- The task removal rules, the same as for removing a single task
- The shared clean-up of central branches (`central/fork.ts`), which decides whether the branch may be deleted

Provides:
- Removal of the wave with all its tasks, or a refusal that names what stands in the way

Invariants:
- The wave runner's lock is held for the whole removal, so no poke starts a runner meanwhile
- Every task is checked before the first one is deleted, and again under its own lock
- A branch is deleted only for a merged wave, or for one that never started and holds nothing the target lacks
- A branch another open wave uses is kept

Facts:
- A wave that is final can still have a runner for a moment, since cancelling a plan's wave wakes one; the refusal then says to try again shortly instead of to cancel
- A wave that started but did not merge keeps its branch after removal
- Also a branch that stays is detached from an abandoned pool worktree
- A merged wave's task commits stay reachable under their own git ref, which the factory never deletes

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`removeWaveWithTasks`](#interface-removeWaveWithTasks) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-remove.ts:35-85` |

<a id="interface-removeWaveWithTasks"></a>

**`removeWaveWithTasks`** · `packages/agent-factory/src/wave/wave-remove.ts:35-85` · function · ×1 files · ×1 uses

```ts
export async function removeWaveWithTasks(waveId: string, force: boolean): Promise<{ removed: string }>
```
