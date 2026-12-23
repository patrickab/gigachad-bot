# `packages/agent-factory/src/wave/review-each.ts`

Runs the wave's per-task reviews one after another in a single reviewer session and hands each verdict to its task.

A task that finished its gates rests in `reviewing` until the wave runner reviews it. Reviews are serial per wave (one reviewer session whose id is the wave id), so a slow review delays every task queued behind it. On the engine each review is instead a fresh thread, revoked after its run.

Consumes:
- wave fold and task session states (`reviewing` entry time)
- review-preview.ts: starts the app and browser for user-visible changes
- pi-slots via role-child.ts: each review runs in a slot of the wave

Provides:
- nextReview: the next due review, records a `review_wait` run-fact span from the task's `reviewing` entry to the review's start
- handOverVerdicts: a rejection goes to the task at once, an approval only once every task it is stacked on merged
- reviewFit: the wave-level pass on how tasks fit together

Invariants:
- Only one task review of a wave runs at a time
- A task review touching `review_preview.user_visible` runs between preview start and stop; the fit pass never gets a preview

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](gates-prove.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReviewEachDeps`](#interface-ReviewEachDeps) | interface | ×1 | ×1 |  | `packages/agent-factory/src/wave/review-each.ts:56-64` |
| [`fitFix`](#interface-fitFix) | function | ×1 | ×1 | The `fix:` task of a fit pass's blocker and major findings. | `packages/agent-factory/src/wave/review-each.ts:265-270` |
| [`handOverVerdicts`](#interface-handOverVerdicts) | function | ×1 | ×1 | Hands each task resting `reviewing` its recorded verdict when it may receive it: a rejection at once, an approval once… | `packages/agent-factory/src/wave/review-each.ts:334-344` |
| [`nextReview`](#interface-nextReview) | function | ×1 | ×1 | The review of the first task resting `reviewing` whose round has no recorded verdict, null when none waits. The review… | `packages/agent-factory/src/wave/review-each.ts:316-327` |
| [`reviewFit`](#interface-reviewFit) | function | ×1 | ×1 | The end of a wave's review: one pass of the wave's reviewer session on how its tasks fit together, the wave's whole… | `packages/agent-factory/src/wave/review-each.ts:236-262` |
| [`WaveReviewerRun`](#interface-WaveReviewerRun) | type | ×0 | ×0 | A run of the wave's reviewer session with its verdict: only a blocker or major finding rejects. | `packages/agent-factory/src/wave/review-each.ts:121` |
| [`reviewedCommand`](#interface-reviewedCommand) | function | ×0 | ×0 | The `/factory reviewed` command of a recorded review. | `packages/agent-factory/src/wave/review-each.ts:273-286` |

<a id="interface-ReviewEachDeps"></a>

**`ReviewEachDeps`** · `packages/agent-factory/src/wave/review-each.ts:56-64` · interface · ×1 files · ×1 uses

```ts
export interface ReviewEachDeps
```

<a id="interface-fitFix"></a>

**`fitFix`** · `packages/agent-factory/src/wave/review-each.ts:265-270` · function · ×1 files · ×1 uses

```ts
export function fitFix(round: number, findings: readonly Finding[]): { title: string; request: string }
```

The `fix:` task of a fit pass's blocker and major findings.

<a id="interface-handOverVerdicts"></a>

**`handOverVerdicts`** · `packages/agent-factory/src/wave/review-each.ts:334-344` · function · ×1 files · ×1 uses

```ts
export async function handOverVerdicts(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<boolean | string>
```

Hands each task resting `reviewing` its recorded verdict when it may receive it: a rejection at once, an approval
once every task it is stacked on merged. True when it handed one over (or found its task's lock busy: look again),
else the detail that blocks the wave: a verdict whose hand-overs ran out of tries.

<a id="interface-nextReview"></a>

**`nextReview`** · `packages/agent-factory/src/wave/review-each.ts:316-327` · function · ×1 files · ×1 uses

```ts
export async function nextReview(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<(() => Promise<boolean>) | null>
```

The review of the first task resting `reviewing` whose round has no recorded verdict, null when none waits. The
review records its verdict and answers true, false when cut short.

<a id="interface-reviewFit"></a>

**`reviewFit`** · `packages/agent-factory/src/wave/review-each.ts:236-262` · function · ×1 files · ×1 uses

```ts
export async function reviewFit(fold: WaveFold, input: { root: string; round: number; diff: TaskDiff; gates: GateData[] }, deps: ReviewEachDeps): Promise<WaveReviewerRun | null>
```

The end of a wave's review: one pass of the wave's reviewer session on how its tasks fit together, the wave's
whole change (`diff`, against the target) behind `read_diff`. Null when cut short.

<a id="interface-WaveReviewerRun"></a>

**`WaveReviewerRun`** · `packages/agent-factory/src/wave/review-each.ts:121` · type · ×0 files · ×0 uses

```ts
export type WaveReviewerRun
```

A run of the wave's reviewer session with its verdict: only a blocker or major finding rejects.

<a id="interface-reviewedCommand"></a>

**`reviewedCommand`** · `packages/agent-factory/src/wave/review-each.ts:273-286` · function · ×0 files · ×0 uses

```ts
export function reviewedCommand(review: WaveTaskReview, sessionFilePath: string | null): string
```

The `/factory reviewed` command of a recorded review.
