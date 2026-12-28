# `packages/agent-factory/src/wave/wave-retry.ts`

Restarts a blocked or interrupted wave at the right stage, by request or once its target branch passes checks again

A wave (a group of coding tasks sharing one branch) stops when something blocks it or its runner dies. The waves.retry action comes through here: it picks the stage to go on from, re-runs tasks a dead runner left behind or that lost the agent engine, and wakes the runner. A wave blocked by failed checks is also retried without anyone asking when the target branch turns green, since the target may have been the cause.

Consumes:
- The plan's steps, given by the caller since plan/ lies above wave/: the target tip to work from (for a plan's wave after syncing the plan's central branch) and whether a plan's landing produced a commit
- The wave's available actions and task states
- The gate proofs of a commit, for the automatic retry

Provides:
- A retry that answers which tasks run again and which were refused, and why
- The automatic retry on a green target tip, noted to the supervisor unless it ended blocked again
- A requested retry proves a target tip again that a gate failed on; the automatic retry proves no such tip again and takes its recorded red proof
- A retry that takes such a red proof leaves the wave blocked by `gates` at once, before any orchestrator turn or review

Invariants:
- Engine-blocked and interrupted tasks are retried before the stage leaves `blocked`, else a look of the runner would block the wave on them again
- A task whose cancel is asked for and not yet recorded is not run again: the next look of the wave's runner completes the cancel
- The stage moves on only if the wave is still blocked when the change is written; a sync conflict records `blocked` at any stage but a final one
- The automatic retry needs the tip's first passing proof to have ended after the block, so each tip gives at most one
- A blocked wave whose conflict task of an earlier release was cancelled gets its branch back on its own commits before it goes on: otherwise the review finds the wave's change gone

Facts:
- A task retried from a blocked wave counts its wave as building, since `tasks.retry` itself refuses it then
- A task whose runner cannot start (engine still away) is listed as refused and keeps its block reason; the wave's runner then blocks the wave again
- A conflict while syncing the target blocks the wave and ends the retry; it is an answer, not an error
- Unless the new base proof is red already, a wave blocked before it started is queued again; one with a goal but no finished orchestration orchestrates; unfinished tasks or a stack mean building; else it is reviewed
- The red base is checked here because a wave moved to `orchestrating` would block only after its orchestrator planned
- An interrupted wave keeps its logged stage: its interrupted tasks are retried and the runner is woken
- A wave its review rejected cannot be retried: it needs new tasks or a ruling
- The automatic retry does not find out whose failure it was: a wave failing by its own fault blocks again and waits for the next tip
- A branch checked out in a worktree cannot be put back: the wave stays blocked, `conflict`; a branch moved by hand since is left as it is
- A failed or interrupted base proof is not run again on a tip a plan landed: the wave then drops its proof
- A wave blocked for a cancelled conflict task goes on to its review, which meets the conflict again and gives it a new task

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RetryPlanSteps`](#interface-RetryPlanSteps) | type | ×1 | ×1 | The plan steps of a retry. | `packages/agent-factory/src/wave/wave-retry.ts:38-42` |
| [`retryOnGreenTarget`](#interface-retryOnGreenTarget) | function | ×1 | ×1 | Retries a wave blocked by gates through `retryWave` when the tip of one of `branches` (the branches it descends from)… | `packages/agent-factory/src/wave/wave-retry.ts:125-135` |
| [`retryWave`](#interface-retryWave) | function | ×1 | ×1 | Retries the wave `waveId` names; `provesRedAgain`: a tip of its target known red is proven again, as someone asked for… | `packages/agent-factory/src/wave/wave-retry.ts:60-111` |
| [`RetryBase`](#interface-RetryBase) | type | ×0 | ×0 | The tip of the wave's target a retry works from; `conflict` when syncing a plan's central branch conflicts. | `packages/agent-factory/src/wave/wave-retry.ts:35` |
| [`isRetryDue`](#interface-isRetryDue) | function | ×0 | ×0 | Whether a wave blocked by gates gets its one automatic retry on a tip: the tip's first passing proof ended after the… | `packages/agent-factory/src/wave/wave-retry.ts:114-119` |

<a id="interface-RetryPlanSteps"></a>

**`RetryPlanSteps`** · `packages/agent-factory/src/wave/wave-retry.ts:38-42` · type · ×1 files · ×1 uses

```ts
export type RetryPlanSteps
```

The plan steps of a retry.

<a id="interface-retryOnGreenTarget"></a>

**`retryOnGreenTarget`** · `packages/agent-factory/src/wave/wave-retry.ts:125-135` · function · ×1 files · ×1 uses

```ts
export async function retryOnGreenTarget(fold: WaveFold, branches: readonly string[], env: RunnerEnv, planSteps: RetryPlanSteps): Promise<boolean>
```

Retries a wave blocked by gates through `retryWave` when the tip of one of `branches` (the branches it descends from)
is due (`isRetryDue`); a retry that did not end blocked again notes it to the supervisor. Resolves whether it retried.

<a id="interface-retryWave"></a>

**`retryWave`** · `packages/agent-factory/src/wave/wave-retry.ts:60-111` · function · ×1 files · ×1 uses

```ts
export async function retryWave(waveId: string, env: RunnerEnv | undefined, { retryBase, isPlanLanding }: RetryPlanSteps, provesRedAgain = true): Promise<RetryResult>
```

Retries the wave `waveId` names; `provesRedAgain`: a tip of its target known red is proven again, as someone asked for the retry.

<a id="interface-RetryBase"></a>

**`RetryBase`** · `packages/agent-factory/src/wave/wave-retry.ts:35` · type · ×0 files · ×0 uses

```ts
export type RetryBase
```

The tip of the wave's target a retry works from; `conflict` when syncing a plan's central branch conflicts.

<a id="interface-isRetryDue"></a>

**`isRetryDue`** · `packages/agent-factory/src/wave/wave-retry.ts:114-119` · function · ×0 files · ×0 uses

```ts
export function isRetryDue(fold: Pick<WaveFold, "stage" | "reason" | "spent">, tipProofs: readonly Pick<ProofView, "state" | "endedAt">[]): boolean
```

Whether a wave blocked by gates gets its one automatic retry on a tip: the tip's first passing proof ended after the block.
