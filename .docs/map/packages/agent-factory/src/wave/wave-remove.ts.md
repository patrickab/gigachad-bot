# `packages/agent-factory/src/wave/wave-remove.ts`

Deletes waves: one with its tasks on request, or never-started ones silently while their goals are being changed

A wave is a group of coding tasks sharing one branch. The waves.remove action deletes one with its tasks, and refuses while a runner drives it, while others depend on it, or while a task's work would be dropped without permission. The second way serves a change of the goals behind queued waves: it keeps those waves from starting while the change is written and can delete them without anybody being told that a wave was cancelled.

Consumes:
- The wave's log, its task records and the list of open waves
- The task removal rules, the same as for removing a single task
- The shared clean-up of central branches (`central-worktree/fork.ts`), which decides whether the branch may be deleted
- The wave links, to find waves that depend on the one to remove

Provides:
- Removal of a wave with all its tasks, or a refusal that names what stands in the way
- A span in which none of the given waves can start, with a way to delete them all; waves still there afterwards have their runners poked again, also when the span failed

Invariants:
- The wave runner's lock is held for the whole removal, so no poke starts a runner meanwhile
- Every task is checked before the first one is deleted, and again under its own lock
- A branch is deleted only for a merged wave, or for one that never started and holds nothing the target lacks
- A branch another open wave uses is kept
- Several waves are locked in the order of their ids, so two calls on the same waves cannot block each other
- Whether a queued wave started is judged only once its runner is stopped and its lock held: a runner being stopped can still write the start

Facts:
- A wave that is final can still have a runner for a moment, since cancelling a plan's wave wakes one; the refusal of waves.remove then says to try again shortly instead of to cancel
- A wave that started but did not merge keeps its branch after removal
- Also a branch that stays is detached from an abandoned pool worktree
- A merged wave's task commits stay reachable under their own git ref, which the factory never deletes
- Adding a task to a wave does not take the runner's lock, so deleting never-started waves looks for tasks again before the first one goes
- A wave without goals that names a never-started wave as its predecessor refuses that wave's removal, since it would not find the goal's next wave; waves of goals do not
- A failed poke after the span is only printed, since what the caller did in it stands

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](../plan/graph-apply.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`removeWaveWithTasks`](#interface-removeWaveWithTasks) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-remove.ts:46-87` |
| [`withUnstartedWaves`](#interface-withUnstartedWaves) | function | ×1 | ×1 | Runs `act` while none of the waves `ids` can start: their runners are stopped and their locks held. | `packages/agent-factory/src/wave/wave-remove.ts:109-126` |

<a id="interface-removeWaveWithTasks"></a>

**`removeWaveWithTasks`** · `packages/agent-factory/src/wave/wave-remove.ts:46-87` · function · ×1 files · ×1 uses

```ts
export async function removeWaveWithTasks(waveId: string, force: boolean): Promise<{ removed: string }>
```

<a id="interface-withUnstartedWaves"></a>

**`withUnstartedWaves`** · `packages/agent-factory/src/wave/wave-remove.ts:109-126` · function · ×1 files · ×1 uses

```ts
export async function withUnstartedWaves<Answer>(ids: readonly string[], env: RunnerEnv | undefined, act: (removeAll: () => Promise<void>) => Promise<Answer>): Promise<Answer>
```

Runs `act` while none of the waves `ids` can start: their runners are stopped and their locks held.
- `removeAll` deletes the waves with their empty central branches, after one more look for tasks added meanwhile
- `refused` before `act` runs, naming every wave that started, holds tasks or is named by another wave's `after`
- Waves still there afterwards are poked again, however it ended
