# `packages/agent-factory/src/wave/wave-cancel.ts`

Cancels a wave and cleans up after it: its scouts, its tasks, and a branch a conflict fix had moved

A wave is a group of coding tasks sharing one branch. Behind the waves.cancel action, this stops the wave's runner, tells the waves that wait for it that they can never start, and puts back a branch that a conflict fix had moved. For a wave of a plan it then wakes the runner once more, so that a plan whose last open wave was cancelled can land.

Consumes:
- The wave's log and task records
- The wave runner's look at a final wave, which runs the plan stage

Provides:
- The full cancellation of a wave, ending with its kept record and, for a plan's wave, a poke of its runner
- The clean-up alone; it does not stop the wave's runner, so that runner calls it for a wave stacked on a cancelled one, before it records the cancelled stage

Invariants:
- waves.cancel logs the cancelled stage before it stops anything, so a runner or poke that looks then starts nothing
- The plan's wave is poked only after the clean-up and the kept record; a failed poke does not fail the cancel

Facts:
- The clean-up recognises an undo blocked by a worktree by the words "checked out" in the text from wave-fixes.ts: rewording that text hides the failure
- A clean-up failure is thrown only after the wave is cancelled, its record kept and its runner poked: the error does not mean the cancel failed
- The answered view is read before the poke, else it would show the woken runner as the cancelled wave's
- A wave without a plan is not poked: it has no plan stage, and a live runner makes waves.remove refuse
- A waiting wave that already started is only poked; one still queued gets the reason it can never start recorded
- The wave's central branch stays after a cancel

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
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
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cancelWave`](#interface-cancelWave) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-cancel.ts:21-42` |
| [`cancelWaveWork`](#interface-cancelWaveWork) | function | ×1 | ×1 | The work of a wave whose stage is `cancelled` already: its scouts and tasks cancelled, a conflict task's move of its… | `packages/agent-factory/src/wave/wave-cancel.ts:48-69` |

<a id="interface-cancelWave"></a>

**`cancelWave`** · `packages/agent-factory/src/wave/wave-cancel.ts:21-42` · function · ×1 files · ×1 uses

```ts
export async function cancelWave(waveId: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView }>
```

<a id="interface-cancelWaveWork"></a>

**`cancelWaveWork`** · `packages/agent-factory/src/wave/wave-cancel.ts:48-69` · function · ×1 files · ×1 uses

```ts
export async function cancelWaveWork(id: string, env?: RunnerEnv): Promise<string[]>
```

The work of a wave whose stage is `cancelled` already: its scouts and tasks cancelled, a conflict task's move of its
branch undone. Resolves with what failed. It stops no runner: the wave's own runner calls it too.
