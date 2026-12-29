# `packages/agent-factory/src/wave/wave-task-start.ts`

Launches the tasks of a wave that are ready to start, on the right base commit, and records each start.

The wave's background runner calls it on its building steps. Which tasks may start is decided in wave-tasks.ts; this file prepares their base commits and specs and launches their coders together.

Consumes:
- The models, roles and round limit resolved when the wave was declared; later changes of these in the stored settings do not reach its tasks
- The wave's proof gate: nothing starts before it has passed
- The task's spec as the log holds it at launch, since tasks.update may have changed it after the scheduler looked
- The wave's contracts and those the task names, read from the plan

Provides:
- A task stacked on tasks that passed but have not merged starts on a commit stacking their reviewed changes; another one, conflict tasks apart, on the wave branch's tip
- A conflict task starts on the wave's branch with the conflicting commit merged in and the conflict markers left; the wave's branch stays
- A carried minors task waits until the wave's branch holds the code it is about

Invariants:
- Only the wave's runner may call it, holding the runner's lock: that is what keeps a task from starting twice
- Launches are prepared one after another; only the launches run in parallel
- The stack commit is made before the launch event is recorded: that event makes tasks.cancel and tasks.update refuse the task
- While a conflict of the wave is open only its own task starts; a task a dead runner launched is still adopted

Facts:
- Tasks start while the wave is building or orchestrating, although the function's comment names building only
- A task record without its start event (a runner died in between) is adopted, found by the pending task's id
- A task whose stacked changes conflict is skipped with no launch event, stays pending and is tried again in a later step
- One failed launch does not undo the others: it throws only after all ended, naming each failed task, as `refused` only when every failure was one
- When the runner stops, launches in flight are undone and failures are not reported

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startWaveTasks`](#interface-startWaveTasks) | function | ×1 | ×1 | The scheduler: starts every pending task of the wave whose stack (`stackOf`) has passed its review, through… | `packages/agent-factory/src/wave/wave-task-start.ts:36-109` |

<a id="interface-startWaveTasks"></a>

**`startWaveTasks`** · `packages/agent-factory/src/wave/wave-task-start.ts:36-109` · function · ×1 files · ×1 uses

```ts
export async function startWaveTasks(id: string, env?: RunnerEnv, signal?: AbortSignal): Promise<string[]>
```

The scheduler: starts every pending task of the wave whose stack (`stackOf`) has passed its review, through
`launchTask` with the wave's central branch as target; a stacked task on a `stackCommit` of its stack's reviewed changes
(skipped this step when they conflict: it stays pending, no `launch` event), the others on the central branch's tip; its tag, plan and id, and records a `task` event for each. Only the wave's runner calls
it, holding the runner's lock: no task starts twice. A pending task that has a record already (a runner
died between the launch and its `task` event) has it adopted instead of a second launch.
Nothing starts unless the wave is `building`. The launches run together; resolves with the started keys, or, once all
ended, throws (`refused` or `failed`) naming every key whose launch failed, the others recorded.
`signal` (the runner stops): every launch in flight is undone (`launchTask`), and it resolves with the keys started.
A conflict task (`conflictTask`) starts on the merge of its conflict with the markers left (`conflictStart`); the
wave's central branch stays.
