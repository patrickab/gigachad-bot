# `packages/agent-factory/src/wave/wave-review.ts`

Takes a built wave through its final checks and review and lands it on its target branch.

When all tasks of a wave (a group of coding tasks sharing one branch) are done, its runner process comes here. The target is brought into the branch, a reviewer judges the change as a whole where that adds something, the full test suite runs on the approved commit, and the target then moves: for a plan's wave to a merge commit, for a wave without a plan to one commit. A conflict or rejection sends the wave back to building with a repair task; other failures block it. Once the runner recorded the landing, it comes here again for what follows one.

Consumes:
- The wave's review folder, held while the target is brought in, released while the reviewer runs, taken again for the suite and the merge
- The merge step's rule for bringing the target into the branch: always a merge, as other branches hold its commits
- The gates and review preview settings of the repository's factory configuration
- The shared landing, its follow-up, the recorded gate state of a commit and the clean-up of central branches (`central-worktree/central.ts`), under the rules of the wave's kind
- The plan's steps, handed down by the runner entry: a closing task for medium findings, and recording a merged wave's points
- The rules of finding-rulings.ts for which findings are disputed, which stand after a ruling and what counts as an approval
- The record of landed commits (`base/landed-commits.ts`)
- The orchestrator's commit message in the wave's log and the coders' hand-overs in the task sessions

Provides:
- The stage change that follows a review or a merge, for the runner to record
- The stage that follows a rejecting final review, which the runner also applies after the orchestrator ruled on it
- The message of the one commit a wave leaves, also used for a plan's goal commits: the orchestrator's title and sentences (without a goal the wave's title), then one bullet per change of the done tasks in merge order, each once, conflict tasks left out
- The git ref that keeps a landed wave's last commit once its branch is deleted
- For a wave without a plan, the record of who made the landed commit, written before the `merge` event
- What follows a recorded landing: the branches below the target are told, and on the default branch the push and the after-landing commands run
- The changelog entry of a wave without a plan; a plan's waves are entered when the plan lands
- The failing tests and the path of the full output of a failed suite, for whoever rules on it

Invariants:
- Gates and reviewer see only committed content: a dirty worktree blocks the wave, before the review and after the gates
- The review and the merge bring the target in by the same rule, and the review computes the wave's own change only after that
- No agent runs in the review folder: the final reviewer gets a folder of its own at the same commit
- Nothing between the reviewer's start and the suite reads the review folder's path: another holder can have the folder by then
- The suite runs only while the branch's tip is the reviewed commit; otherwise the step repeats from its start
- The commit a landing is about to move the target to is written to the wave's home right before the move; a later merge step that finds it on the target finishes that landing instead of landing again
- A merge whose look for an earlier landing fails blocks the wave (`infra`): going on would bring the landed target into the branch and land it twice
- The merge skips its gates on the exact commit they passed on after the review
- A landed merge is recorded, and the landed branch deleted, even while the runner stops
- What follows a landing runs only after the merge event is recorded: that event makes the landed commit green without a proof
- An empty diff skips the review and still lands, so that what builds on the wave finds its merge record
- Review and merge go on only once every wave this one comes after merged, no conflict is open and the branch holds each source's last commit; else the wave builds again. A moved target alone never sends it back

State:
- The output of the last failed suite, in suite-output.log in the wave's folder
- The commit of the last try to land, in landing-commit in the wave's folder: a file of its own since an older release would refuse a log with an unknown event

Facts:
- An unmerged wave with a goal whose orchestrator gave no commit message blocks (`infra`) before its merge starts, the refusal naming `waves.retry`; a merged one without, of an older release, uses its title, else its plan could not land
- A done task whose hand-over names no changes is listed by its title
- A recorded landing commit the repository no longer holds counts as on no target
- When the target moved but the ref of the wave's commits cannot be set, the wave blocks (`infra`) and `waves.retry` finishes the landing
- A failure to write the record of landed commits is logged and told to the supervisor; the landing stands
- A rejection with a disputed finding is recorded without a stage change, so a runner that dies in the orchestrator's turn does not review again
- A rejection whose rejecting findings were all waived counts as an approval of its commit
- A wave without a gated commit whose tree equals that of a target tip known green lands without merge gates; a tip that only a plan's landing made green is not recognised here and still runs them
- The suite runs after the approval, so a rejected round costs no suite; the merge runs it again when the commit to land is another one
- The approval is recorded before the review folder is taken again: a runner that stops while queued for it does not review again
- A retry on a commit already approved skips the review and goes on to the suite
- The final review's report is kept in its `review` event, approved or rejected
- The final review is skipped for a wave given one already reviewed task without a UI check due; the factory's own repair tasks do not add to that number, but one that passed without a review brings the final review back
- After its closing task for medium findings a wave is reviewed again only if a task no reviewer judged passed since the last approval
- A reviewer that edited its worktree voids its own verdict and the wave blocks
- The review folder must be released before the branch is deleted: git refuses a checked-out branch; a failed deletion is only logged
- Failing to record the wave's points, to render the module map or to start the after-landing commands does not undo the landing
- The follow-up reads the factory configuration of the commit before the landing: the landed one can hold a configuration that does not parse
- A runner that dies between the merge event and the follow-up leaves the landing without push and after-landing commands: no later runner repeats it
- A conflict in a protected file blocks at once, without a repair task: no task could pass with it
- The reviewed diff leaves out what came from the target, the sources and the commits of merged conflict tasks; how the wave resolved them stays in it
- A source's conflict met on the way to review or merge becomes a task that no cap counts, also when an earlier task for the same commit was cancelled
- The look before a review brings in the target together with the sources, so that a sync run at work does not move the branch while its folder is made
- A final review after an approved one judges only the wave's own change since that commit; it is whole again after a rejection, a changed contract or a conflict resolution no diff shows
- When that change is empty, the approval is recorded again for the new tip as `unchanged`, without a reviewer or report and with the findings the approval left standing

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/landed-commits.ts`](../base/landed-commits.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/hand-over-text.ts`](../task/hand-over-text.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](../task/landing-commit.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`followWaveLanding`](#interface-followWaveLanding) | function | ×1 | ×1 | What follows the wave's landing (`followLanding`), once its `merge` event is recorded: that makes the landed commit… | `packages/agent-factory/src/wave/wave-review.ts:590-604` |
| [`merge`](#interface-merge) | function | ×1 | ×1 | `merging`: held back by `upstreamHold`, else the merge queue, merge gates and the move of the target to the wave's… | `packages/agent-factory/src/wave/wave-review.ts:484-573` |
| [`rejectedFit`](#interface-rejectedFit) | function | ×1 | ×1 | The stage after the rejecting fit pass `review`, chosen from `now`, the wave's fold under its log lock; `events`: those… | `packages/agent-factory/src/wave/wave-review.ts:343-348` |
| [`review`](#interface-review) | function | ×1 | ×1 | `reviewing`: held back by `upstreamHold`, else the target brought in, reviewer (the fit pass with the wave's UI check,… | `packages/agent-factory/src/wave/wave-review.ts:215-290` |
| [`suiteRulingDetail`](#interface-suiteRulingDetail) | function | ×1 | ×1 | The ruling detail on failed suites: how it failed, the failing tests' names, the file with the whole output. | `packages/agent-factory/src/wave/wave-review.ts:120-126` |
| [`waveCommitMessage`](#interface-waveCommitMessage) | function | ×1 | ×1 | The message of the one commit a wave leaves, from stored records alone: its orchestrator's title and sentences, without… | `packages/agent-factory/src/wave/wave-review.ts:415-419` |
| [`waveCommitsRef`](#interface-waveCommitsRef) | function | ×1 | ×1 | `refs/factory/waves/&lt;tag with "/" as "-">-&lt;first 8 of the id>`: where a landed wave keeps its task commits. | `packages/agent-factory/src/wave/wave-review.ts:376-378` |
| [`ClosingMinorsTask`](#interface-ClosingMinorsTask) | type | ×0 | ×0 | The closing minors task of the wave, its plan's last wave about to merge: the task's key and the events adding it; null… | `packages/agent-factory/src/wave/wave-review.ts:172` |
| [`RecordPoints`](#interface-RecordPoints) | type | ×0 | ×0 | A merged wave's points appended to its plan's list (`recordWavePoints`), answering their counts. | `packages/agent-factory/src/wave/wave-review.ts:478` |
| [`landingCommitPath`](#interface-landingCommitPath) | constant | ×0 | ×0 | Holds the commit the wave's last try to land was about to move the target to. | `packages/agent-factory/src/wave/wave-review.ts:425` |

<a id="interface-followWaveLanding"></a>

**`followWaveLanding`** · `packages/agent-factory/src/wave/wave-review.ts:590-604` · function · ×1 files · ×1 uses

```ts
export async function followWaveLanding(id: string): Promise<void>
```

What follows the wave's landing (`followLanding`), once its `merge` event is recorded: that makes the landed commit
green without a proof. Nothing without that record: a wave of an earlier release that had nothing to merge has none.
The landing stands whatever fails here: the supervisor is told.

<a id="interface-merge"></a>

**`merge`** · `packages/agent-factory/src/wave/wave-review.ts:484-573` · function · ×1 files · ×1 uses

```ts
export async function merge(fold: WaveFold, upstreams: readonly WaveUpstream[], recordPoints: RecordPoints): Promise<Chooser | null>
```

`merging`: held back by `upstreamHold`, else the merge queue, merge gates and the move of the target to the wave's landing commit. The merge gates
are skipped on the commit they passed on after the review (`gatedCommit`): they run again only when the target moved since.

<a id="interface-rejectedFit"></a>

**`rejectedFit`** · `packages/agent-factory/src/wave/wave-review.ts:343-348` · function · ×1 files · ×1 uses

```ts
export function rejectedFit(now: WaveFold, review: Omit<WaveFinalReview, "at">, events: NewWaveEvent[]): StageChoice
```

The stage after the rejecting fit pass `review`, chosen from `now`, the wave's fold under its log lock; `events`: those
not recorded yet. The critical and high findings it leaves open become one fix task (`reviewerFixEvents`, counted against `REVIEWER_FIX_CAP`) and the wave builds again;
with the cap used up the wave blocks, `rejected`. A supervisor's `waves.add` during the pass moves the wave to
`building` itself, so no choice is recorded then (`moveStage`).

<a id="interface-review"></a>

**`review`** · `packages/agent-factory/src/wave/wave-review.ts:215-290` · function · ×1 files · ×1 uses

```ts
export async function review(fold: WaveFold, upstreams: readonly WaveUpstream[], closingMinorsTask: ClosingMinorsTask, onTipFixed: () => void): Promise<Chooser | null>
```

`reviewing`: held back by `upstreamHold`, else the target brought in, reviewer (the fit pass with the wave's UI check, only when `isFitPassWanted`; without it no review
event), then `merge_gates`, the full suite, on the approved commit only: a rejected round costs no suite. Its failure
blocks, `gates`, and an orchestrated wave's orchestrator rules on it (`suiteFailed`). A wave whose plan wants its closing
minors task builds that first, untested; asked again after the suite, as the plan's other waves may have ended meanwhile. The gate event names the commit it passed on: the merge tests again only
another one.
- `onTipFixed` runs once the branch holds its sources and the target, so that `tip` is the commit under review
- The review folder is released before the reviewer runs: until `suite` holds it again, `root` is somebody else's
- Null, so the step runs again from its start: cut short, or the branch moved off the reviewed commit

<a id="interface-suiteRulingDetail"></a>

**`suiteRulingDetail`** · `packages/agent-factory/src/wave/wave-review.ts:120-126` · function · ×1 files · ×1 uses

```ts
export async function suiteRulingDetail(fold: WaveFold): Promise<string>
```

The ruling detail on failed suites: how it failed, the failing tests' names, the file with the whole output.

<a id="interface-waveCommitMessage"></a>

**`waveCommitMessage`** · `packages/agent-factory/src/wave/wave-review.ts:415-419` · function · ×1 files · ×1 uses

```ts
export async function waveCommitMessage(wave: WaveFold): Promise<CommitMessage>
```

The message of the one commit a wave leaves, from stored records alone: its orchestrator's title and sentences, without a goal
its own title, then its coders' changes. Refuses only for a wave with a goal that has not merged and whose orchestrator
gave no message; one that merged without (an earlier release) has its own title.

<a id="interface-waveCommitsRef"></a>

**`waveCommitsRef`** · `packages/agent-factory/src/wave/wave-review.ts:376-378` · function · ×1 files · ×1 uses

```ts
export function waveCommitsRef(declaration: Pick<WaveDeclaration, "id" | "tag">): string
```

`refs/factory/waves/<tag with "/" as "-">-<first 8 of the id>`: where a landed wave keeps its task commits.

<a id="interface-ClosingMinorsTask"></a>

**`ClosingMinorsTask`** · `packages/agent-factory/src/wave/wave-review.ts:172` · type · ×0 files · ×0 uses

```ts
export type ClosingMinorsTask
```

The closing minors task of the wave, its plan's last wave about to merge: the task's key and the events adding it;
null when its plan wants none. Built from the wave as it stands, without its log lock; `pending`: the events the
stage choice appends with it (the approving `review`), whose medium findings the task includes.

<a id="interface-RecordPoints"></a>

**`RecordPoints`** · `packages/agent-factory/src/wave/wave-review.ts:478` · type · ×0 files · ×0 uses

```ts
export type RecordPoints
```

A merged wave's points appended to its plan's list (`recordWavePoints`), answering their counts.

<a id="interface-landingCommitPath"></a>

**`landingCommitPath`** · `packages/agent-factory/src/wave/wave-review.ts:425` · constant · ×0 files · ×0 uses

```ts
export const landingCommitPath
```

Holds the commit the wave's last try to land was about to move the target to.
