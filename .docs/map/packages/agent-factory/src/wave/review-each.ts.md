# `packages/agent-factory/src/wave/review-each.ts`

Runs a wave's code reviews, per task and of the whole wave at the end, and hands each verdict to its task.

A task that asks for its own review waits after its checks until the wave's reviewer has judged it; tasks without one are passed on and judged by the final review instead. The wave's runner looks here for reviews that are due and for verdicts to hand over. The final review also judges how all tasks fit together, and its serious findings become a fix task of the wave, until the wave's three fix tasks are used up and it blocks instead.

Consumes:
- Task sessions, for a task's state, base, follow-up messages, last check results, the coder's hand-over as text (else its last message) and its answers to findings
- The wave's record with earlier reviews, rulings and passes, and its contracts from the plan's memory store
- The rules of finding-rulings.ts for what a ruling closed, which findings are disputed and what counts as an approval
- The gate proof of the wave's base, whose flaky tests are named so they are no finding against the wave
- The reviewer role prompt at the wave's base commit, and the reviewer tier and model from the settings stored with the wave when it was declared
- The preview declaration of the reviewed commit's factory settings, for the final review
- A reading folder (a bare pooled checkout, no pi-slot) at the reviewed commit for every run
- Who outside the diff uses the exports the shown diff changes or removes, put into the reviewer's first message after the map of the changed paths (`agents/changed-exports.ts`)
- The user's story format, put into the final review's request for a report
- For a final review after an approved one, that approval and the wave's own change since it, as the wave's review stage decided them

Provides:
- The due task reviews, each runnable on its own so reviews of different tasks can run at the same time
- The hand-over of recorded verdicts as the rulings leave them, or the reason that blocks the wave when a hand-over keeps failing
- The final review with its recorded UI checks and the reviewer's report, and the text of the fix task made from its findings
- What each review was told of earlier findings and said about them, for its event
- The git tree each reviewer run judged, kept in git for good before the reviewer starts, for the review's record
- The wave's contracts as prompt text, with a second hash that ignores the wave's own decisions, so a closing alone does not count as a changed contract
- The recorded time each reviewed task waited for its review to start
- Each task review's record says what diff the reviewer got: the whole change, only what changed since an approval or a rejection, or none as an approved change was unchanged
- The map views in a reviewer's first message are logged in the plan's map use under the reviewer's session (the task's id, or the wave's for the final review), with the wave's id as run

Invariants:
- A verdict is recorded in the wave's log before it is handed over, so a runner that died in between hands it over again
- A second hand-over is harmless: the task applies a verdict only while it rests in review in that round
- An approval or pass is held until every task it is stacked on has merged; a rejected or failed review goes out at once, except one with a disputed finding, which waits for the orchestrator's turn
- Only critical and high findings reject
- A review cut short by the runner's stop records nothing
- The role prompt is always read at the wave's base commit

State:
- Reviewer sessions and screenshots in the wave's reviews directory; verdicts and passes as events in the wave's log
- Hand-over tries are counted in memory per runner process, so waves.retry starts the count anew

Facts:
- Every review is a fresh thread that gets the earlier verdicts as text and the contracts in full
- A review must settle the rejecting findings the last judged review of the same subject left open, given with the fixer's answers; the final review takes the answers of all done tasks
- A finding a ruling waived is told to later reviews as closed, the final review also those of done tasks' reviews
- A finding several tasks answered gets the answer of the one added last, `left_open` only when none answered otherwise
- A rejection whose rejecting findings were all waived is handed over as approved; the recorded verdict stays rejected
- The coder's handoff reaches whoever judges the task's change in full: its own review, else the final one, which is told to check its claims against the diff
- Only the final review is asked for a report (what was fixed since its first round and what stays open); without a story format file it is asked without naming a format
- A task whose change equals an earlier approved one, for example after a rebase only, is approved without running a reviewer
- With an unchanged base a later round shows only the difference to the tree of the last review that ended with a verdict, the whole change without one; findings are checked against the task's whole change
- A final review after an approved one shows only the wave's own change since then and names tasks approved before as such; findings are still checked against the wave's whole change
- A verdict blocks the wave after 3 hand-overs that left the task in review; a busy task lock uses up no try
- The final review covers only done tasks: a cancelled task's request must not be demanded
- Task reviews start no preview; the final review runs the wave's UI checks when the change it shows is user-visible
- A review that failed without a verdict stays in the log, but no later review builds on it and no later prompt, the final review's included, names it

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/changed-exports.ts`](../agents/changed-exports.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](finding-rulings.ts.md)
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
| [`ReviewEachDeps`](#interface-ReviewEachDeps) | interface | ×1 | ×1 |  | `packages/agent-factory/src/wave/review-each.ts:80-90` |
| [`SinceApproval`](#interface-SinceApproval) | type | ×1 | ×2 | The wave's last final review, which approved `commit`, and the wave's own change since that commit. | `packages/agent-factory/src/wave/review-each.ts:360` |
| [`contractsSection`](#interface-contractsSection) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/review-each.ts:105-123` |
| [`dueReviews`](#interface-dueReviews) | function | ×1 | ×1 | The reviews of the tasks resting `reviewing` whose round has no recorded verdict, in declaration order. | `packages/agent-factory/src/wave/review-each.ts:514-517` |
| [`fitFix`](#interface-fitFix) | function | ×1 | ×1 | The fix task of the rejecting findings a fit pass leaves open, each whole and, when carried over or upheld by one of… | `packages/agent-factory/src/wave/review-each.ts:456-462` |
| [`handOverVerdicts`](#interface-handOverVerdicts) | function | ×1 | ×1 | Hands each task resting `reviewing` its recorded verdict when it may receive it: a rejection at once, an approval once… | `packages/agent-factory/src/wave/review-each.ts:539-550` |
| [`judgedReviews`](#interface-judgedReviews) | function | ×1 | ×1 | The reviews that ended with a verdict: a later review builds on these only. | `packages/agent-factory/src/wave/review-each.ts:126-128` |
| [`reviewFit`](#interface-reviewFit) | function | ×1 | ×1 | The wave's final review: one pass of the wave's reviewer on the tasks that had no review of their own, in full, and on… | `packages/agent-factory/src/wave/review-each.ts:399-453` |
| [`settlementRecord`](#interface-settlementRecord) | function | ×1 | ×1 | What a review's event records of the earlier findings it was given (`JudgedReview`). | `packages/agent-factory/src/wave/review-each.ts:169-171` |
| [`DueReview`](#interface-DueReview) | type | ×0 | ×0 | A task's review waiting to run: `run` records its verdict and answers true, false when cut short. | `packages/agent-factory/src/wave/review-each.ts:511` |
| [`FinalReviewInput`](#interface-FinalReviewInput) | type | ×0 | ×0 | What a final review judges: `diff` is the wave's whole own change at `commit`; `since`: only what an approval left open. | `packages/agent-factory/src/wave/review-each.ts:363` |
| [`FinalReviewRun`](#interface-FinalReviewRun) | type | ×0 | ×0 | A final review's run: `uiChecks` are the ones its `review` event records (absent: no UI review ran). | `packages/agent-factory/src/wave/review-each.ts:335` |
| [`WaveReviewerRun`](#interface-WaveReviewerRun) | type | ×0 | ×0 | A run of one of the wave reviewer's sessions with its verdict, which follows from its findings (`reviewVerdictFrom`). | `packages/agent-factory/src/wave/review-each.ts:184-190` |
| [`reviewedCommand`](#interface-reviewedCommand) | function | ×0 | ×0 | The `/factory reviewed` command of a recorded review, as the orchestrator's rulings leave it, or of a pass without one. | `packages/agent-factory/src/wave/review-each.ts:465-482` |

<a id="interface-ReviewEachDeps"></a>

**`ReviewEachDeps`** · `packages/agent-factory/src/wave/review-each.ts:80-90` · interface · ×1 files · ×1 uses

```ts
export interface ReviewEachDeps
```

<a id="interface-SinceApproval"></a>

**`SinceApproval`** · `packages/agent-factory/src/wave/review-each.ts:360` · type · ×1 files · ×2 uses

```ts
export type SinceApproval
```

The wave's last final review, which approved `commit`, and the wave's own change since that commit.

<a id="interface-contractsSection"></a>

**`contractsSection`** · `packages/agent-factory/src/wave/review-each.ts:105-123` · function · ×1 files · ×1 uses

```ts
export async function contractsSection(fold: WaveFold): Promise<ContractsSection>
```

<a id="interface-dueReviews"></a>

**`dueReviews`** · `packages/agent-factory/src/wave/review-each.ts:514-517` · function · ×1 files · ×1 uses

```ts
export async function dueReviews(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<DueReview[]>
```

The reviews of the tasks resting `reviewing` whose round has no recorded verdict, in declaration order.

<a id="interface-fitFix"></a>

**`fitFix`** · `packages/agent-factory/src/wave/review-each.ts:456-462` · function · ×1 files · ×1 uses

```ts
export function fitFix(review: Pick<WaveFinalReview, "round" | "findings" | "earlier" | "ruled">, rulings: readonly FindingRuling[]): { title: string; request: string }
```

The fix task of the rejecting findings a fit pass leaves open, each whole and, when carried over or upheld by one of `rulings`, with why.

<a id="interface-handOverVerdicts"></a>

**`handOverVerdicts`** · `packages/agent-factory/src/wave/review-each.ts:539-550` · function · ×1 files · ×1 uses

```ts
export async function handOverVerdicts(fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<boolean | string>
```

Hands each task resting `reviewing` its recorded verdict when it may receive it: a rejection at once, an approval
once every task it is stacked on merged; one with a disputed finding only after the orchestrator's turn on it. True when it handed one over (or found its task's lock busy: look again),
else the detail that blocks the wave: a verdict whose hand-overs ran out of tries.

<a id="interface-judgedReviews"></a>

**`judgedReviews`** · `packages/agent-factory/src/wave/review-each.ts:126-128` · function · ×1 files · ×1 uses

```ts
export function judgedReviews<Review extends { verdict: string }>(reviews: readonly Review[]): Review[]
```

The reviews that ended with a verdict: a later review builds on these only.

<a id="interface-reviewFit"></a>

**`reviewFit`** · `packages/agent-factory/src/wave/review-each.ts:399-453` · function · ×1 files · ×1 uses

```ts
export async function reviewFit(fold: WaveFold, input: FinalReviewInput, deps: ReviewEachDeps): Promise<FinalReviewRun | null>
```

The wave's final review: one pass of the wave's reviewer on the tasks that had no review of their own, in full, and
on how all tasks fit together, the wave's whole change at `commit` (without what its target and the waves it comes
after brought) behind `read_diff`, or its change `since` an approval; with the preview of the wave's central branch and
the wave's UI checks when that change is user-visible. It is asked for a `report`. Null when cut short.

<a id="interface-settlementRecord"></a>

**`settlementRecord`** · `packages/agent-factory/src/wave/review-each.ts:169-171` · function · ×1 files · ×1 uses

```ts
export function settlementRecord({ answers, earlier }: Pick<WaveReviewerRun, "answers" | "earlier">): Pick<WaveFinalReview, "answers" | "earlier">
```

What a review's event records of the earlier findings it was given (`JudgedReview`).

<a id="interface-DueReview"></a>

**`DueReview`** · `packages/agent-factory/src/wave/review-each.ts:511` · type · ×0 files · ×0 uses

```ts
export type DueReview
```

A task's review waiting to run: `run` records its verdict and answers true, false when cut short.

<a id="interface-FinalReviewInput"></a>

**`FinalReviewInput`** · `packages/agent-factory/src/wave/review-each.ts:363` · type · ×0 files · ×0 uses

```ts
export type FinalReviewInput
```

What a final review judges: `diff` is the wave's whole own change at `commit`; `since`: only what an approval left open.

<a id="interface-FinalReviewRun"></a>

**`FinalReviewRun`** · `packages/agent-factory/src/wave/review-each.ts:335` · type · ×0 files · ×0 uses

```ts
export type FinalReviewRun
```

A final review's run: `uiChecks` are the ones its `review` event records (absent: no UI review ran).

<a id="interface-WaveReviewerRun"></a>

**`WaveReviewerRun`** · `packages/agent-factory/src/wave/review-each.ts:184-190` · type · ×0 files · ×0 uses

```ts
export type WaveReviewerRun
```

A run of one of the wave reviewer's sessions with its verdict, which follows from its findings (`reviewVerdictFrom`).

<a id="interface-reviewedCommand"></a>

**`reviewedCommand`** · `packages/agent-factory/src/wave/review-each.ts:465-482` · function · ×0 files · ×0 uses

```ts
export function reviewedCommand(fold: Pick<WaveFold, "reviews" | "taskReviews">, review: WaveTaskReview | WaveTaskPass): string
```

The `/factory reviewed` command of a recorded review, as the orchestrator's rulings leave it, or of a pass without one.
