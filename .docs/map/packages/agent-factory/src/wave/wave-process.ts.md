# `packages/agent-factory/src/wave/wave-process.ts`

Shared state and tools of the wave runner process: stop signal, stage changes, review worktree, background jobs

Each wave (a group of coding tasks sharing one branch) is driven by its own background process. The steps of that process - building, review, merge - share one command runner, one stop flag and one leased worktree, and this file holds them. It is meant only for modules running inside that process.

Consumes:
- The wave's log, for compare-and-append stage changes
- The worktree pool, for a review folder with the wave's cross-repository dependencies

Provides:
- The stage change with which the runner's build, review and merge steps end, which also saves the kept record at a final stage, or logs that it waits while a thread's transcript is out of reach; a queued wave's start and the automatic retry append their stage events themselves
- The review folder: leased when a step needs it, the held one reused until it is released
- Background jobs that poke the wave when they changed something
- Whether a running job holds the wave: an orchestrator turn and a task review do, the map update does not
- A clean stop: running commands and agents are cancelled, and jobs can be awaited before the process ends

Invariants:
- A stage change is recorded only if the wave is still at the stage it leaves: tasks added to a reviewing wave win, tasks added to a building one do not stop its change to reviewing
- While the runner stops, this stage change records nothing but a merge that already landed: a step cut short says nothing about the wave
- This stage change stores its detail without absolute paths, those in the repository made relative; the text with its paths goes only to the process log
- At most one orchestrator turn, one map-update job and one review per task run at a time

State:
- Module-level and therefore per process: stop flag, abort signal, command runner, review lease, background jobs, delivered verdicts

Facts:
- Importing this outside the runner process gives a separate, unrelated state
- No agent runs in the review folder: it is released while the wave's reviewer works in a reading folder
- A stage detail names the review folder by its wave only while the folder is held; otherwise its path becomes `<path>`
- The wait for the review folder ends without a folder when the runner stops or the step is cancelled
- A job is removed from the list before its poke, because the look it causes may start the next job of the same kind
- A job that throws is only logged and pokes nothing; a later look picks it up again
- Taking the review folder aborts a rebase a dead run left in progress

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`log`](#interface-log) | function | ×3 | ×42 |  | `packages/agent-factory/src/wave/wave-process.ts:38-40` |
| [`runner`](#interface-runner) | constant | ×3 | ×28 |  | `packages/agent-factory/src/wave/wave-process.ts:28` |
| [`stopping`](#interface-stopping) | constant | ×3 | ×9 |  | `packages/agent-factory/src/wave/wave-process.ts:30` |
| [`Chooser`](#interface-Chooser) | type | ×2 | ×8 | Chooses a stage change from the wave's fold read under its log lock. | `packages/agent-factory/src/wave/wave-process.ts:46` |
| [`Next`](#interface-Next) | type | ×2 | ×7 | What one look at the wave asks for next: another look now, a wait for a poke, or the end (the wave rests). | `packages/agent-factory/src/wave/wave-process.ts:26` |
| [`choice`](#interface-choice) | function | ×2 | ×37 |  | `packages/agent-factory/src/wave/wave-process.ts:48-50` |
| [`isJobRunning`](#interface-isJobRunning) | function | ×2 | ×4 | Whether the background job `kind` runs; without `kind`, whether any does. | `packages/agent-factory/src/wave/wave-process.ts:150-152` |
| [`moveStage`](#interface-moveStage) | function | ×2 | ×8 | The one stage change of the runner: a compare-and-append on `from` (`appendWaveEvents`), the change chosen under the… | `packages/agent-factory/src/wave/wave-process.ts:63-83` |
| [`releaseReviewSlot`](#interface-releaseReviewSlot) | function | ×2 | ×4 | Releases the held review folder, its HEAD detached so the central branch is free; idempotent. | `packages/agent-factory/src/wave/wave-process.ts:123-127` |
| [`reviewEachDeps`](#interface-reviewEachDeps) | constant | ×2 | ×2 | The review queue's process-wide part (`review-each.ts`). | `packages/agent-factory/src/wave/wave-process.ts:181-186` |
| [`runInBackground`](#interface-runInBackground) | function | ×2 | ×3 | Runs `job` in the background unless the job `kind` runs or the runner stops. A job that answers true changed what the… | `packages/agent-factory/src/wave/wave-process.ts:159-173` |
| [`stopped`](#interface-stopped) | constant | ×2 | ×3 | Aborted when the runner stops: the launch of a task in progress is undone, no further one starts. | `packages/agent-factory/src/wave/wave-process.ts:33` |
| [`targetConfig`](#interface-targetConfig) | function | ×2 | ×3 | The rules of the target's tip. | `packages/agent-factory/src/wave/wave-process.ts:103-106` |
| [`MARKER_POLL_MS`](#interface-MARKER_POLL_MS) | constant | ×1 | ×1 | How often the wait looks for the poke marker, which costs one stat. | `packages/agent-factory/src/wave/wave-process.ts:23` |
| [`StageChoice`](#interface-StageChoice) | type | ×1 | ×1 | A stage change: where to, why, and the events that go before its `stage` event. `built`: that event says the wave is… | `packages/agent-factory/src/wave/wave-process.ts:43` |
| [`holdReviewSlot`](#interface-holdReviewSlot) | function | ×1 | ×3 | The review folder: the pi-slot this process holds for the wave, else one leased on the wave's central branch. Null when… | `packages/agent-factory/src/wave/wave-process.ts:113-120` |
| [`isWaveHeldByJob`](#interface-isWaveHeldByJob) | function | ×1 | ×1 | Whether a background job runs whose outcome the wave acts on: any but the map update. | `packages/agent-factory/src/wave/wave-process.ts:145-147` |
| [`reviewJob`](#interface-reviewJob) | constant | ×1 | ×1 | The background job of the review of the task `taskId`. | `packages/agent-factory/src/wave/wave-process.ts:140` |
| [`settleJobs`](#interface-settleJobs) | function | ×1 | ×1 | Waits for the running background jobs: a stopping runner ends only after them, no pi-slot lease outlives it. | `packages/agent-factory/src/wave/wave-process.ts:176-178` |
| [`stopRunner`](#interface-stopRunner) | function | ×1 | ×1 | Stops the process's steps: the stop flag, the running agents' signal and the running commands. | `packages/agent-factory/src/wave/wave-process.ts:130-134` |
| [`landed`](#interface-landed) | constant | ×0 | ×0 | Whether `choose` lands the merge of the step at `fold`; `merge`'s choosers do not look at the fold they get. | `packages/agent-factory/src/wave/wave-process.ts:53` |

<a id="interface-log"></a>

**`log`** · `packages/agent-factory/src/wave/wave-process.ts:38-40` · function · ×3 files · ×42 uses

```ts
export function log(id: string, text: string): void
```

<a id="interface-runner"></a>

**`runner`** · `packages/agent-factory/src/wave/wave-process.ts:28` · constant · ×3 files · ×28 uses

```ts
export const runner
```

<a id="interface-stopping"></a>

**`stopping`** · `packages/agent-factory/src/wave/wave-process.ts:30` · constant · ×3 files · ×9 uses

```ts
export let stopping
```

<a id="interface-Chooser"></a>

**`Chooser`** · `packages/agent-factory/src/wave/wave-process.ts:46` · type · ×2 files · ×8 uses

```ts
export type Chooser
```

Chooses a stage change from the wave's fold read under its log lock.

<a id="interface-Next"></a>

**`Next`** · `packages/agent-factory/src/wave/wave-process.ts:26` · type · ×2 files · ×7 uses

```ts
export type Next
```

What one look at the wave asks for next: another look now, a wait for a poke, or the end (the wave rests).

<a id="interface-choice"></a>

**`choice`** · `packages/agent-factory/src/wave/wave-process.ts:48-50` · function · ×2 files · ×37 uses

```ts
export function choice(to: WaveStage, reason: WaveReason | null, detail: string | null = null, events: NewWaveEvent[] = []): Chooser
```

<a id="interface-isJobRunning"></a>

**`isJobRunning`** · `packages/agent-factory/src/wave/wave-process.ts:150-152` · function · ×2 files · ×4 uses

```ts
export function isJobRunning(kind?: JobKind): boolean
```

Whether the background job `kind` runs; without `kind`, whether any does.

<a id="interface-moveStage"></a>

**`moveStage`** · `packages/agent-factory/src/wave/wave-process.ts:63-83` · function · ×2 files · ×8 uses

```ts
export async function moveStage(fold: WaveFold, from: WaveStage, choose: Chooser | null): Promise<StageChoice | null>
```

The one stage change of the runner: a compare-and-append on `from` (`appendWaveEvents`), the change chosen under the
log lock so nothing appended meanwhile makes it stale. Resolves with the recorded choice, null when none (no
chooser, the wave left `from`, the runner stops). Its two rules:
- a stopping runner records nothing but a landed merge: a step the stop cut short (a killed gate, an aborted
  reviewer or launch) says nothing about the wave
- the detail is stored without paths (`pathFree`, invariant 10)

<a id="interface-releaseReviewSlot"></a>

**`releaseReviewSlot`** · `packages/agent-factory/src/wave/wave-process.ts:123-127` · function · ×2 files · ×4 uses

```ts
export async function releaseReviewSlot(): Promise<void>
```

Releases the held review folder, its HEAD detached so the central branch is free; idempotent.

<a id="interface-reviewEachDeps"></a>

**`reviewEachDeps`** · `packages/agent-factory/src/wave/wave-process.ts:181-186` · constant · ×2 files · ×2 uses

```ts
export const reviewEachDeps: Omit<ReviewEachDeps, "log" | "env">
```

The review queue's process-wide part (`review-each.ts`).

<a id="interface-runInBackground"></a>

**`runInBackground`** · `packages/agent-factory/src/wave/wave-process.ts:159-173` · function · ×2 files · ×3 uses

```ts
export function runInBackground(id: string, kind: JobKind, job: () => Promise<boolean>): void
```

Runs `job` in the background unless the job `kind` runs or the runner stops. A job that answers true changed what
the next look acts on: it pokes the wave, so the runner looks again at once. A job that throws is logged and pokes
nothing: the next look after the poll picks it again, as a failed step would.

<a id="interface-stopped"></a>

**`stopped`** · `packages/agent-factory/src/wave/wave-process.ts:33` · constant · ×2 files · ×3 uses

```ts
export const stopped
```

Aborted when the runner stops: the launch of a task in progress is undone, no further one starts.

<a id="interface-targetConfig"></a>

**`targetConfig`** · `packages/agent-factory/src/wave/wave-process.ts:103-106` · function · ×2 files · ×3 uses

```ts
export async function targetConfig(declaration: WaveDeclaration, root: string)
```

The rules of the target's tip.

<a id="interface-MARKER_POLL_MS"></a>

**`MARKER_POLL_MS`** · `packages/agent-factory/src/wave/wave-process.ts:23` · constant · ×1 files · ×1 uses

```ts
export const MARKER_POLL_MS
```

How often the wait looks for the poke marker, which costs one stat.

<a id="interface-StageChoice"></a>

**`StageChoice`** · `packages/agent-factory/src/wave/wave-process.ts:43` · type · ×1 files · ×1 uses

```ts
export type StageChoice
```

A stage change: where to, why, and the events that go before its `stage` event. `built`: that event says the wave is built.

<a id="interface-holdReviewSlot"></a>

**`holdReviewSlot`** · `packages/agent-factory/src/wave/wave-process.ts:113-120` · function · ×1 files · ×3 uses

```ts
export async function holdReviewSlot(fold: WaveFold): Promise<PiSlot | null>
```

The review folder: the pi-slot this process holds for the wave, else one leased on the wave's central branch. Null when the
runner stops or the step is cancelled while queued. A rebase a dead run left in progress is aborted. No agent runs in it. Its gates see the
wave's cross-repository dependencies.

<a id="interface-isWaveHeldByJob"></a>

**`isWaveHeldByJob`** · `packages/agent-factory/src/wave/wave-process.ts:145-147` · function · ×1 files · ×1 uses

```ts
export function isWaveHeldByJob(): boolean
```

Whether a background job runs whose outcome the wave acts on: any but the map update.

<a id="interface-reviewJob"></a>

**`reviewJob`** · `packages/agent-factory/src/wave/wave-process.ts:140` · constant · ×1 files · ×1 uses

```ts
export const reviewJob
```

The background job of the review of the task `taskId`.

<a id="interface-settleJobs"></a>

**`settleJobs`** · `packages/agent-factory/src/wave/wave-process.ts:176-178` · function · ×1 files · ×1 uses

```ts
export async function settleJobs(): Promise<void>
```

Waits for the running background jobs: a stopping runner ends only after them, no pi-slot lease outlives it.

<a id="interface-stopRunner"></a>

**`stopRunner`** · `packages/agent-factory/src/wave/wave-process.ts:130-134` · function · ×1 files · ×1 uses

```ts
export function stopRunner(): void
```

Stops the process's steps: the stop flag, the running agents' signal and the running commands.

<a id="interface-landed"></a>

**`landed`** · `packages/agent-factory/src/wave/wave-process.ts:53` · constant · ×0 files · ×0 uses

```ts
export const landed
```

Whether `choose` lands the merge of the step at `fold`; `merge`'s choosers do not look at the fold they get.
