# `packages/agent-factory/src/wave/wave-cancel.ts`

Cancels a wave and cleans up after it: its scouts, its tasks, and a branch a conflict fix had moved

A wave is a group of coding tasks sharing one branch. Behind the waves.cancel action, this stops the wave's runner, has the supervisors of the waves linked to it told, and puts back a branch that a conflict fix had moved. For a wave of a plan it then wakes the runner once more, so that a plan whose last open wave was cancelled can land.

Consumes:
- The wave's log and task records
- The wave runner's look at a final wave, which runs the plan stage

Provides:
- The full cancellation of a wave, ending with its kept record and, for a plan's wave, a poke of its runner
- One `failed` error after the cancel that names each clean-up step that failed

Invariants:
- waves.cancel logs the cancelled stage before it stops anything, so a runner or poke that looks then starts nothing
- The stop of the runner, the scouts, each task and the branch restore are each tried even when an earlier one failed
- The plan's wave is poked only after the clean-up and the kept record; a failed poke does not fail the cancel

Facts:
- A clean-up failure is thrown only after the wave is cancelled, its record kept and its runner poked: the error does not mean the cancel failed
- A conflict-branch restore that answers the branch is not back counts as a failure, as one that throws does
- The answered view is read before the poke, else it would show the woken runner as the cancelled wave's
- A wave without a plan is not poked: it has no plan stage, and a live runner makes waves.remove refuse
- A linked wave keeps its work and stage: its live runner is poked and notes the cancel, for one without a runner the note is written here; a failure there does not fail the cancel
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
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cancelWave`](#interface-cancelWave) | function | ×2 | ×2 |  | `packages/agent-factory/src/wave/wave-cancel.ts:23-44` |

<a id="interface-cancelWave"></a>

**`cancelWave`** · `packages/agent-factory/src/wave/wave-cancel.ts:23-44` · function · ×2 files · ×2 uses

```ts
export async function cancelWave(waveId: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView }>
```
