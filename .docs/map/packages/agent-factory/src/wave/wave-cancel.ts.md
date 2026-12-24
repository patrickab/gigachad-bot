# `packages/agent-factory/src/wave/wave-cancel.ts`

Cancels a wave and cleans up after it: its scouts, its tasks, and a branch left in a half-finished state

A wave is a group of coding tasks sharing one branch. Behind the waves.cancel action, this stops the wave's runner, tells the waves that wait for it that they can never start, and puts back a branch that a conflict fix had moved. It also frees a branch that a dead runner left checked out in a pooled worktree, which removal and re-declaration of a wave need.

Consumes:
- The wave's log and task records
- The worktree pool's slot leases, to tell an abandoned worktree from one in use

Provides:
- The full cancellation of a wave, ending with its kept record
- The clean-up alone; it does not stop the wave's runner, so that runner calls it for a wave stacked on a cancelled one, before it records the cancelled stage
- Freeing a wave branch for deletion or renaming, only when the worktree holding it is a pool slot without an owner

Invariants:
- waves.cancel logs the cancelled stage before it stops anything, so a runner or poke that looks then starts nothing
- A branch checked out in a worktree that is not an ownerless pool slot is left alone

Facts:
- The clean-up recognises an undo blocked by a worktree by the words "checked out" in the text from wave-fixes.ts: rewording that text hides the failure
- A clean-up failure is thrown only after the wave is cancelled and its record kept: the error does not mean the cancel failed
- A waiting wave that already started is only poked; one still queued gets the reason it can never start recorded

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
