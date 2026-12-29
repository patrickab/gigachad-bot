# `packages/agent-factory/src/task/reviewer.ts`

Runs the reviewer agent on a diff and turns the verdict it hands over into the review's result.

The reviewer is a read-only agent that judges a change before it merges. This file writes the diff it may read, runs it and counts only a verdict handed over with the `submit_verdict` contract; prose never counts. Whether the findings approve the change is decided elsewhere from their severities.

Consumes:
- The shared launcher for read-only child agents, which handles worktree, rate limits, the hand-over and undoing edits
- The `submit_verdict` contract of `agents/contracts`, which holds the verdict's shape, and its rule for which severities reject
- The findings of earlier reviews with their answers and rulings, as the caller puts them into the prompt and passes them here

Provides:
- A review run with status, findings, what was said of the earlier findings, UI checks, report, usage and duration; each new finding gets an id derived from the accepted hand-over and its position
- An earlier finding the verdict does not settle stays among the run's findings, unchanged and with its old id
- The receiver check of `submit_verdict`: a finding without a fix, a rejecting one without a failing scenario, a failed UI check without a screenshot path or a verdict that does not name each given earlier finding exactly once is refused
- Keeping a judged tree in git by a `refs/factory/reviewed/<tree>` ref, which the callers do before a review
- Where a review's served diff lies, for the review export
- The diff text the reviewer reads, cut at a size limit with a list of what was left out
- The prompt section on gates already passed, so the reviewer does not repeat them
- The agent value naming the workspace a workspace's reviewer works for, from which `factory borrow` takes the owner
- The sentence by which a review prompt tells the reviewer to finish

Invariants:
- Findings, earlier settlements and UI checks are empty, and the report absent, unless the status is `ok`
- A run that was cancelled or failed never yields a verdict
- A reviewer that edited its worktree has its verdict voided as `failed`
- The report never decides approval: a verdict without one is valid, and a blank one is dropped

State:
- Each review's diff is written as `<diffName>.diff.json` in the review's directory
- Reviewed trees are kept by refs in the repository's git directory

Facts:
- A settled run without an accepted verdict is `malformed`, whether it never called the tool or its calls stayed refused
- An earlier finding a ruling closed is not given to the check and need not be settled
- A review launched by a release without earlier findings gives the check nothing to settle
- A new finding that claims a file is missing or unchanged is lowered to minor when that file is in the change, with a note appended to its claim; carried-over ones are not checked again
- A blank failing scenario or fix is recorded as null
- A recorded UI check keeps its screenshot only when it failed
- The reviewer has no time limit
- The cut patch header lists at most 500 paths, while the marker after the cut names every left-out file

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/diff-pages.ts`](diff-pages.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](findings.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](commit-writer.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-log.ts`](../workspace/workspace-review-log.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReviewerRun`](#interface-ReviewerRun) | interface | ×2 | ×4 |  | `packages/agent-factory/src/task/reviewer.ts:144-163` |
| [`VERDICT_ENDING`](#interface-VERDICT_ENDING) | constant | ×2 | ×3 | The line of a review's prompt that names the tool which ends it. | `packages/agent-factory/src/task/reviewer.ts:142` |
| [`keepReviewedTree`](#interface-keepReviewedTree) | function | ×2 | ×2 | Keeps the tree of `revision` in git for good, by `refs/factory/reviewed/&lt;tree>`; answers its id. | `packages/agent-factory/src/task/reviewer.ts:181-185` |
| [`reviewDiffFile`](#interface-reviewDiffFile) | constant | ×2 | ×2 | Where `runReviewer` keeps the diff it served. | `packages/agent-factory/src/task/reviewer.ts:178` |
| [`runReviewer`](#interface-runReviewer) | function | ×2 | ×2 | One run of a reviewer child: the diff behind `read_diff`, the verdict what it hands over. | `packages/agent-factory/src/task/reviewer.ts:188-218` |
| [`checkSubmitVerdict`](#interface-checkSubmitVerdict) | constant | ×1 | ×1 | Each finding names its fix, a rejecting one also its failing scenario, each failed UI check its screenshot, and each… | `packages/agent-factory/src/task/reviewer.ts:92-109` |
| [`gatesSection`](#interface-gatesSection) | function | ×1 | ×1 | The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a test… | `packages/agent-factory/src/task/reviewer.ts:243-248` |
| [`readDiffText`](#interface-readDiffText) | function | ×1 | ×1 | `read_diff`'s text of the diff file `json` (`{paths, patch}`): one part of it (`diffPage`), of only `paths` when given. | `packages/agent-factory/src/task/reviewer.ts:71-75` |
| [`reviewPatch`](#interface-reviewPatch) | function | ×1 | ×1 | The patch as the committer's prompt holds it: every changed path first, then the patch cut at `maxChars`. | `packages/agent-factory/src/task/reviewer.ts:36-42` |
| [`runUsage`](#interface-runUsage) | function | ×1 | ×1 | The usage of every assistant message of a run. | `packages/agent-factory/src/task/reviewer.ts:137-139` |
| [`ReviewerLaunch`](#interface-ReviewerLaunch) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:165-175` |
| [`SubmitVerdictGiven`](#interface-SubmitVerdictGiven) | type | ×0 | ×0 | What a review gives its check: the ids of the earlier findings it has to settle. | `packages/agent-factory/src/task/reviewer.ts:86` |

<a id="interface-ReviewerRun"></a>

**`ReviewerRun`** · `packages/agent-factory/src/task/reviewer.ts:144-163` · interface · ×2 files · ×4 uses

```ts
export interface ReviewerRun
```

<a id="interface-VERDICT_ENDING"></a>

**`VERDICT_ENDING`** · `packages/agent-factory/src/task/reviewer.ts:142` · constant · ×2 files · ×3 uses

```ts
export const VERDICT_ENDING
```

The line of a review's prompt that names the tool which ends it.

<a id="interface-keepReviewedTree"></a>

**`keepReviewedTree`** · `packages/agent-factory/src/task/reviewer.ts:181-185` · function · ×2 files · ×2 uses

```ts
export async function keepReviewedTree(exec: Exec, repo: string, revision: string): Promise<string>
```

Keeps the tree of `revision` in git for good, by `refs/factory/reviewed/<tree>`; answers its id.

<a id="interface-reviewDiffFile"></a>

**`reviewDiffFile`** · `packages/agent-factory/src/task/reviewer.ts:178` · constant · ×2 files · ×2 uses

```ts
export const reviewDiffFile
```

Where `runReviewer` keeps the diff it served.

<a id="interface-runReviewer"></a>

**`runReviewer`** · `packages/agent-factory/src/task/reviewer.ts:188-218` · function · ×2 files · ×2 uses

```ts
export async function runReviewer(input: ReviewerLaunch): Promise<ReviewerRun>
```

One run of a reviewer child: the diff behind `read_diff`, the verdict what it hands over.

<a id="interface-checkSubmitVerdict"></a>

**`checkSubmitVerdict`** · `packages/agent-factory/src/task/reviewer.ts:92-109` · constant · ×1 files · ×1 uses

```ts
export const checkSubmitVerdict
```

Each finding names its fix, a rejecting one also its failing scenario, each failed UI check its screenshot, and each
given earlier finding is named once.

<a id="interface-gatesSection"></a>

**`gatesSection`** · `packages/agent-factory/src/task/reviewer.ts:243-248` · function · ×1 files · ×1 uses

```ts
export function gatesSection(gates: GateData[]): string[]
```

The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a
test step's files): the reviewer reads them instead of running them again.

<a id="interface-readDiffText"></a>

**`readDiffText`** · `packages/agent-factory/src/task/reviewer.ts:71-75` · function · ×1 files · ×1 uses

```ts
export function readDiffText(json: string, paths?: readonly string[], part?: number): string
```

`read_diff`'s text of the diff file `json` (`{paths, patch}`): one part of it (`diffPage`), of only `paths` when given.

<a id="interface-reviewPatch"></a>

**`reviewPatch`** · `packages/agent-factory/src/task/reviewer.ts:36-42` · function · ×1 files · ×1 uses

```ts
export function reviewPatch(diff: Pick<TaskDiff, "paths" | "patch">, maxChars: number): string
```

The patch as the committer's prompt holds it: every changed path first, then the patch cut at `maxChars`.
- The header list survives any cut, capped at `PATHS_MAX`
- A cut adds a marker naming, uncapped, the file the cut falls in (its left-out and total lines) and every later
  file with its section's line count, so its reader knows exactly what it has not seen

<a id="interface-runUsage"></a>

**`runUsage`** · `packages/agent-factory/src/task/reviewer.ts:137-139` · function · ×1 files · ×1 uses

```ts
export function runUsage(run: RoleRun): Usage
```

The usage of every assistant message of a run.

<a id="interface-ReviewerLaunch"></a>

**`ReviewerLaunch`** · `packages/agent-factory/src/task/reviewer.ts:165-175` · interface · ×0 files · ×0 uses

```ts
export interface ReviewerLaunch extends RoleLaunch
```

<a id="interface-SubmitVerdictGiven"></a>

**`SubmitVerdictGiven`** · `packages/agent-factory/src/task/reviewer.ts:86` · type · ×0 files · ×0 uses

```ts
export type SubmitVerdictGiven
```

What a review gives its check: the ids of the earlier findings it has to settle.
