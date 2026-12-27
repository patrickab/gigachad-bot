# `packages/agent-factory/src/task/task-steps.ts`

Task steps that need no wave: its diff, a command to a resting task, and the work a removal would drop.

Consumes:
- The task's worktree, branch and target in the repository, and its session log for the target's name and the commit the task started on

Provides:
- The patch of a task with its base commit and counts per file: a done merged task's merge commit against its parent, else the worktree with uncommitted work, without one the branch
- Delivery of a command to a resting task through a new runner process
- The check that refuses to remove a task with unmerged commits unless forced

Invariants:
- `sendToRestingTask` sends its command only after the task's last runner has ended, else it fails as `busy`
- The diff's base comes from the shared base rule in `base/git.ts`, so predecessors a task is stacked on are not in it; asked for since the start, it is the commit the task started on

Facts:
- The app's backend takes the `base` of this answer for its own diff of an unmerged task
- Steps that read or change the task's wave belong to `wave/wave-task-steps.ts`, not here
- The refusal to drop work carries the detail `force`, which tells the caller that a forced removal is possible
- A done task of a merged wave must be passed as `landed`: its commits were squashed or rebased, so git still counts them as unmerged
- A task whose session has no recorded start yet has no diff and is refused

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`droppedWork`](#interface-droppedWork) | function | ×2 | ×3 | What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its… | `packages/agent-factory/src/task/task-steps.ts:66-75` |
| [`DIFF_STARTS`](#interface-DIFF_STARTS) | constant | ×1 | ×1 | Where a task's diff starts: its target branch, or the commit the task started on. | `packages/agent-factory/src/task/task-steps.ts:17` |
| [`sendToRestingTask`](#interface-sendToRestingTask) | function | ×1 | ×1 | A command for a task at rest goes through a new runner; the last one must have ended first. | `packages/agent-factory/src/task/task-steps.ts:52-55` |
| [`taskDiff`](#interface-taskDiff) | function | ×1 | ×3 | `tasks.diff`: the task's patch, its paths and its files' counts. | `packages/agent-factory/src/task/task-steps.ts:26-40` |
| [`DiffStart`](#interface-DiffStart) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/task-steps.ts:18` |

<a id="interface-droppedWork"></a>

**`droppedWork`** · `packages/agent-factory/src/task/task-steps.ts:66-75` · function · ×2 files · ×3 uses

```ts
export async function droppedWork(record: TaskRecord, force: boolean, landed = false): Promise<string | null>
```

What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its
commits are merged whatever its branch holds (a done task of a merged wave: squashed or rebased, they are copies there).

<a id="interface-DIFF_STARTS"></a>

**`DIFF_STARTS`** · `packages/agent-factory/src/task/task-steps.ts:17` · constant · ×1 files · ×1 uses

```ts
export const DIFF_STARTS
```

Where a task's diff starts: its target branch, or the commit the task started on.

<a id="interface-sendToRestingTask"></a>

**`sendToRestingTask`** · `packages/agent-factory/src/task/task-steps.ts:52-55` · function · ×1 files · ×1 uses

```ts
export async function sendToRestingTask(record: TaskRecord, message: string, env: RunnerEnv | undefined): Promise<void>
```

A command for a task at rest goes through a new runner; the last one must have ended first.

<a id="interface-taskDiff"></a>

**`taskDiff`** · `packages/agent-factory/src/task/task-steps.ts:26-40` · function · ×1 files · ×3 uses

```ts
export async function taskDiff(record: TaskRecord, since: DiffStart = "target"): Promise<{ base: string; diff: string; paths: string[]; files: Awaited<ReturnType<typeof diffFileCounts>> }>
```

`tasks.diff`: the task's patch, its paths and its files' counts.
- Done and merged: its merge commit against that one's parent; its branch and target may be gone
- Else, also when a merged task runs again, against `taskBase`, where its reviewer's diff starts (`since` start: against the
  commit the task started on, which also shows what was merged in from its target meanwhile): its worktree with uncommitted work, without one its branch

<a id="interface-DiffStart"></a>

**`DiffStart`** · `packages/agent-factory/src/task/task-steps.ts:18` · type · ×0 files · ×0 uses

```ts
export type DiffStart
```
