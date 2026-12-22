# `packages/agent-factory/src/task/task-steps.ts`

The steps of a task that need nothing of its wave: what removing it drops, a command to it at rest, and its diff.

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`droppedWork`](#interface-droppedWork) | function | ×2 | ×3 | What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its… | `packages/agent-factory/src/task/task-steps.ts:44-53` |
| [`sendToRestingTask`](#interface-sendToRestingTask) | function | ×1 | ×1 | A command for a task at rest goes through a new runner; the last one must have ended first. | `packages/agent-factory/src/task/task-steps.ts:30-33` |
| [`taskDiff`](#interface-taskDiff) | function | ×1 | ×1 | `tasks.diff`: the patch of the task's branch against where it branched off its target, and its files' counts. | `packages/agent-factory/src/task/task-steps.ts:14-23` |

<a id="interface-droppedWork"></a>

**`droppedWork`** · `packages/agent-factory/src/task/task-steps.ts:44-53` · function · ×2 files · ×3 uses

```ts
export async function droppedWork(record: TaskRecord, force: boolean, landed = false): Promise<string | null>
```

What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its
commits are merged whatever its branch holds (a done task of a merged wave: squashed or rebased, they are copies there).

<a id="interface-sendToRestingTask"></a>

**`sendToRestingTask`** · `packages/agent-factory/src/task/task-steps.ts:30-33` · function · ×1 files · ×1 uses

```ts
export async function sendToRestingTask(record: TaskRecord, message: string, env: RunnerEnv | undefined): Promise<void>
```

A command for a task at rest goes through a new runner; the last one must have ended first.

<a id="interface-taskDiff"></a>

**`taskDiff`** · `packages/agent-factory/src/task/task-steps.ts:14-23` · function · ×1 files · ×1 uses

```ts
export async function taskDiff(record: TaskRecord): Promise<{ diff: string; files: Awaited<ReturnType<typeof diffFileCounts>> }>
```

`tasks.diff`: the patch of the task's branch against where it branched off its target, and its files' counts.
