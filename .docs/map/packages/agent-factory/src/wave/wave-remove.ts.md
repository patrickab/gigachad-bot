# `packages/agent-factory/src/wave/wave-remove.ts`

`waves.remove`: a wave's record deleted with its tasks (`removeWaveWithTasks`), and its branch when nothing of it can…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`removeWaveWithTasks`](#interface-removeWaveWithTasks) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-remove.ts:25-82` |

<a id="interface-removeWaveWithTasks"></a>

**`removeWaveWithTasks`** · `packages/agent-factory/src/wave/wave-remove.ts:25-82` · function · ×1 files · ×1 uses

```ts
export async function removeWaveWithTasks(waveId: string, force: boolean): Promise<{ removed: string }>
```
