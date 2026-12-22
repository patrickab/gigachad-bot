# `packages/agent-factory/src/wave/wave-cancel.ts`

A wave cancelled (`cancelWave`, `waves.cancel`) and the clean-up after it: its scouts and tasks cancelled, a conflict…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`detachOrphanedBranch`](#interface-detachOrphanedBranch) | function | ×2 | ×2 | Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave runner… | `packages/agent-factory/src/wave/wave-cancel.ts:54-68` |
| [`cancelWave`](#interface-cancelWave) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-cancel.ts:25-42` |
| [`cancelWaveWork`](#interface-cancelWaveWork) | function | ×1 | ×1 | The work of a wave whose stage is `cancelled` already: its scouts and tasks cancelled, a conflict task's move of its… | `packages/agent-factory/src/wave/wave-cancel.ts:74-95` |

<a id="interface-detachOrphanedBranch"></a>

**`detachOrphanedBranch`** · `packages/agent-factory/src/wave/wave-cancel.ts:54-68` · function · ×2 files · ×2 uses

```ts
export async function detachOrphanedBranch(repo: string, branch: string): Promise<void>
```

Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave
runner died holding its review folder), so `git branch -D` may delete the branch.

<a id="interface-cancelWave"></a>

**`cancelWave`** · `packages/agent-factory/src/wave/wave-cancel.ts:25-42` · function · ×1 files · ×1 uses

```ts
export async function cancelWave(waveId: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView }>
```

<a id="interface-cancelWaveWork"></a>

**`cancelWaveWork`** · `packages/agent-factory/src/wave/wave-cancel.ts:74-95` · function · ×1 files · ×1 uses

```ts
export async function cancelWaveWork(id: string, env?: RunnerEnv): Promise<string[]>
```

The work of a wave whose stage is `cancelled` already: its scouts and tasks cancelled, a conflict task's move of its
branch undone. Resolves with what failed. It stops no runner: the wave's own runner calls it too.
