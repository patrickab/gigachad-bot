# `packages/agent-factory/src/wave/wave-task-start.ts`

Starting a wave's tasks (`startWaveTasks`), the wave runner's scheduler: which tasks may start is `wave-tasks.ts`'s,…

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
| [`startWaveTasks`](#interface-startWaveTasks) | function | ×1 | ×1 | The scheduler: starts every pending task of the wave whose stack (`stackOf`) has passed its review, through… | `packages/agent-factory/src/wave/wave-task-start.ts:37-117` |

<a id="interface-startWaveTasks"></a>

**`startWaveTasks`** · `packages/agent-factory/src/wave/wave-task-start.ts:37-117` · function · ×1 files · ×1 uses

```ts
export async function startWaveTasks(id: string, env?: RunnerEnv, signal?: AbortSignal): Promise<string[]>
```

The scheduler: starts every pending task of the wave whose stack (`stackOf`) has passed its review, through
`launchTask` with the wave's branch as target; a stacked task on a `stackCommit` of its stack's reviewed changes
(skipped this step when they conflict), the others on the branch's tip; its tag, plan and id, and records a `task` event for each. Only the wave's runner calls
it, holding the runner's lock: no task starts twice. A record of this wave no `task` event names (a runner died
between the launch and its event) is adopted for the first pending task of its title instead of a second launch.
Nothing starts unless the wave is `building`. The launches run together; resolves with the started keys, or, once all
ended, throws (`refused` or `failed`) naming every key whose launch failed, the others recorded.
`signal` (the runner stops): every launch in flight is undone (`launchTask`), and it resolves with the keys started.
A conflict task (`conflictTask`) starts on the wave's branch moved to the target's tip it
recorded, its branch on a commit of the wave's change merged onto that tip with the markers left (`markersCommit`),
its change taken against that tip.
