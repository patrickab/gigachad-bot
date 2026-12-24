# `packages/agent-factory/src/wave/review-each.ts`

Runs the wave's per-task reviews concurrently and its final review, and hands each task verdict to its task.

A task that finished its gates rests in `reviewing` until the wave runner reviews it. Each task's review runs in a pi-slot and a Pi session of its own (session id = the task's id, in the wave's reviews dir), so reviews of different tasks run concurrently and a later round resumes only that task's session. The final review (fit pass) keeps the session named by the wave's id and is the wave's one UI check: it gets the preview of the wave branch when the wave's change is user-visible. On the engine each review is instead a fresh thread, revoked after its run.

Consumes:
- wave fold and task session states (`reviewing` entry time)
- review-preview.ts: starts the app and browser around the final review when its UI check is due
- the reviewed commit's factory.yaml (`review_preview`) via loadTaskFiles
- pi-slots via role-child.ts: each review runs in a slot of the wave

Provides:
- dueReviews: one job per task resting `reviewing` without a recorded review of its round; each job records a `review_wait` span from the task's `reviewing` entry to its start
- handOverVerdicts: a rejection goes to the task at once, an approval only once every task it is stacked on merged; the hand-over carries the session file of the review that gave the verdict
- reviewFit: the wave-level final review in the session of the wave's id; answers the UI checks its `review` event records (absent: no UI review ran)

Invariants:
- Session id of a task review = the task's id; every reviewer run uses handle `reviewer:<wave id>`
- The contracts section says unchanged only when this task's previous review in the same Pi session got the same contracts hash; the final review always gets them in full
- A review is recorded once per (task, round): the append is a compare on the fold of now
- A task review starts no preview and records no uiChecks; only the final review runs the preview, given the `ui` tests of all started tasks named `task <key>, <file>: <proves>`
- The final review's prompt carries earlier task verdicts and fit rounds as text on Pi and engine alike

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
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReviewEachDeps`](#interface-ReviewEachDeps) | interface | ×1 | ×1 |  | `packages/agent-factory/src/wave/review-each.ts:65-73` |
| [`dueReviews`](#interface-dueReviews) | function | ×1 | ×1 | The reviews of the tasks resting `reviewing` whose round has no recorded verdict, in declaration order. | `packages/agent-factory/src/wave/review-each.ts:361-364` |
| [`fitFix`](#interface-fitFix) | function | ×1 | ×1 | The `fix:` task of a fit pass's blocker and major findings. | `packages/agent-factory/src/wave/review-each.ts:307-312` |
| [`handOverVerdicts`](#interface-handOverVerdicts) | function | ×1 | ×1 | Hands each task resting `reviewing` its recorded verdict when it may receive it: a rejection at once, an approval once… | `packages/agent-factory/src/wave/review-each.ts:384-394` |
| [`reviewFit`](#interface-reviewFit) | function | ×1 | ×1 | The wave's final review: one pass of the wave's reviewer on the tasks that had no review of their own, in full, and on… | `packages/agent-factory/src/wave/review-each.ts:261-304` |
| [`DueReview`](#interface-DueReview) | type | ×0 | ×0 | A task's review waiting to run: `run` records its verdict and answers true, false when cut short. | `packages/agent-factory/src/wave/review-each.ts:358` |
| [`FinalReviewRun`](#interface-FinalReviewRun) | type | ×0 | ×0 | A final review's run: `uiChecks` are the ones its `review` event records (absent: no UI review ran). | `packages/agent-factory/src/wave/review-each.ts:253` |
| [`WaveReviewerRun`](#interface-WaveReviewerRun) | type | ×0 | ×0 | A run of one of the wave reviewer's sessions with its verdict: only a blocker or major finding rejects. | `packages/agent-factory/src/wave/review-each.ts:129` |
| [`reviewedCommand`](#interface-reviewedCommand) | function | ×0 | ×0 | The `/factory reviewed` command of a recorded review, or of a pass without one. | `packages/agent-factory/src/wave/review-each.ts:315-329` |

<a id="interface-ReviewEachDeps"></a>

**`ReviewEachDeps`** · `packages/agent-factory/src/wave/review-each.ts:65-73` · interface · ×1 files · ×1 uses

```ts
export interface ReviewEachDeps
```

<a id="interface-dueReviews"></a>

**`dueReviews`** · `packages/agent-factory/src/wave/review-each.ts:361-364` · function · ×1 files · ×1 uses

```ts
export async function dueReviews(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<DueReview[]>
```

The reviews of the tasks resting `reviewing` whose round has no recorded verdict, in declaration order.

<a id="interface-fitFix"></a>

**`fitFix`** · `packages/agent-factory/src/wave/review-each.ts:307-312` · function · ×1 files · ×1 uses

```ts
export function fitFix(round: number, findings: readonly Finding[]): { title: string; request: string }
```

The `fix:` task of a fit pass's blocker and major findings.

<a id="interface-handOverVerdicts"></a>

**`handOverVerdicts`** · `packages/agent-factory/src/wave/review-each.ts:384-394` · function · ×1 files · ×1 uses

```ts
export async function handOverVerdicts(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<boolean | string>
```

Hands each task resting `reviewing` its recorded verdict when it may receive it: a rejection at once, an approval
once every task it is stacked on merged. True when it handed one over (or found its task's lock busy: look again),
else the detail that blocks the wave: a verdict whose hand-overs ran out of tries.

<a id="interface-reviewFit"></a>

**`reviewFit`** · `packages/agent-factory/src/wave/review-each.ts:261-304` · function · ×1 files · ×1 uses

```ts
export async function reviewFit(fold: WaveFold, input: { root: string; round: number; diff: TaskDiff; gates: GateData[] }, deps: ReviewEachDeps): Promise<FinalReviewRun | null>
```

The wave's final review: one pass of the wave's reviewer on the tasks that had no review of their own, in full, and
on how all tasks fit together, the wave's whole change
(`diff`, against the target) behind `read_diff`; with the preview of the wave branch and the wave's UI checks when
its change is user-visible. Null when cut short.

<a id="interface-DueReview"></a>

**`DueReview`** · `packages/agent-factory/src/wave/review-each.ts:358` · type · ×0 files · ×0 uses

```ts
export type DueReview
```

A task's review waiting to run: `run` records its verdict and answers true, false when cut short.

<a id="interface-FinalReviewRun"></a>

**`FinalReviewRun`** · `packages/agent-factory/src/wave/review-each.ts:253` · type · ×0 files · ×0 uses

```ts
export type FinalReviewRun
```

A final review's run: `uiChecks` are the ones its `review` event records (absent: no UI review ran).

<a id="interface-WaveReviewerRun"></a>

**`WaveReviewerRun`** · `packages/agent-factory/src/wave/review-each.ts:129` · type · ×0 files · ×0 uses

```ts
export type WaveReviewerRun
```

A run of one of the wave reviewer's sessions with its verdict: only a blocker or major finding rejects.

<a id="interface-reviewedCommand"></a>

**`reviewedCommand`** · `packages/agent-factory/src/wave/review-each.ts:315-329` · function · ×0 files · ×0 uses

```ts
export function reviewedCommand(review: WaveTaskReview | WaveTaskPass, sessionFilePath: string | null): string
```

The `/factory reviewed` command of a recorded review, or of a pass without one.
