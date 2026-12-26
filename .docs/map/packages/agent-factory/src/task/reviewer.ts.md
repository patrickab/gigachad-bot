# `packages/agent-factory/src/task/reviewer.ts`

Runs the reviewer agent on a diff and turns its answer into a checked verdict.

The reviewer is a read-only agent that judges a change before it merges. This file defines the form of its answer, writes the diff it may read, runs it and accepts only a verdict in that form; prose never counts. Whether the findings approve the change is decided elsewhere from their severities.

Consumes:
- The shared launcher for read-only child agents, which handles worktree, rate limits, refused handoffs and undoing edits
- The typed handoff of the reviewer's thread

Provides:
- The one verdict schema, the output schema of the reviewer's thread
- A review run with status, findings, UI checks, usage and duration
- The diff text the reviewer reads, cut at a size limit with a list of what was left out
- The prompt section on gates already passed, so the reviewer does not repeat them
- The agent value naming the workspace a workspace's reviewer works for, from which `factory borrow` takes the owner
- The sentence by which a review prompt tells the reviewer to finish

Invariants:
- Findings and UI checks are empty unless the status is `ok`
- A run that was cancelled or failed never yields a verdict
- A reviewer that edited its worktree has its verdict voided as `failed`

State:
- Each review's diff is written as `<diffName>.diff.json` in the review's directory

Facts:
- A handoff `parseVerdict` refuses goes back to the thread; still refused after the bounded rounds, the review is `malformed`
- A failed UI check without a screenshot path makes the whole verdict malformed
- A finding that claims a file is missing or unchanged is lowered to minor when that file is in the change
- The reviewer has no time limit
- The cut patch header lists at most 500 paths, while the marker after the cut names every left-out file

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/agent-values.ts`](../actions/agent-values.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](commit-writer.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REVIEW_DIFF_ENV`](#interface-REVIEW_DIFF_ENV) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/reviewer.ts:22` |
| [`ReviewerRun`](#interface-ReviewerRun) | interface | ×2 | ×3 |  | `packages/agent-factory/src/task/reviewer.ts:200-215` |
| [`VERDICT_ENDING`](#interface-VERDICT_ENDING) | constant | ×2 | ×3 | How a prompt tells the reviewer to finish. | `packages/agent-factory/src/task/reviewer.ts:198` |
| [`runReviewer`](#interface-runReviewer) | function | ×2 | ×2 | One run of a reviewer child: the diff behind `read_diff`, the verdict its handoff. | `packages/agent-factory/src/task/reviewer.ts:228-255` |
| [`REVIEW_WORKSPACE_ENV`](#interface-REVIEW_WORKSPACE_ENV) | constant | ×1 | ×2 | The workspace a workspace's reviewer works for: the owner of the folders it borrows. | `packages/agent-factory/src/task/reviewer.ts:24` |
| [`VERDICT_TOOL`](#interface-VERDICT_TOOL) | constant | ×1 | ×3 |  | `packages/agent-factory/src/task/reviewer.ts:21` |
| [`gatesSection`](#interface-gatesSection) | function | ×1 | ×1 | The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a test… | `packages/agent-factory/src/task/reviewer.ts:274-279` |
| [`readDiffText`](#interface-readDiffText) | function | ×1 | ×1 | `read_diff`'s text of the diff file `json` (`{paths, patch}`): all of it, or only `paths` when given. | `packages/agent-factory/src/task/reviewer.ts:87-98` |
| [`reviewPatch`](#interface-reviewPatch) | function | ×1 | ×1 | The patch as the reviewer gets it: every changed path first, then the patch cut at `maxChars`. | `packages/agent-factory/src/task/reviewer.ts:35-41` |
| [`ReviewerLaunch`](#interface-ReviewerLaunch) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:217-225` |
| [`VERDICT_PARAMS`](#interface-VERDICT_PARAMS) | constant | ×0 | ×0 | The reviewer's answer format: `submit_verdict`'s parameters and a thread's output schema. | `packages/agent-factory/src/task/reviewer.ts:101-125` |
| [`VerdictParams`](#interface-VerdictParams) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:126` |
| [`parseFindings`](#interface-parseFindings) | function | ×0 | ×0 | The findings of a `submit_verdict` call, or a string that says what is wrong with `value`. | `packages/agent-factory/src/task/reviewer.ts:129-146` |
| [`parseVerdict`](#interface-parseVerdict) | function | ×0 | ×0 | A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with… | `packages/agent-factory/src/task/reviewer.ts:177-184` |

<a id="interface-REVIEW_DIFF_ENV"></a>

**`REVIEW_DIFF_ENV`** · `packages/agent-factory/src/task/reviewer.ts:22` · constant · ×2 files · ×2 uses

```ts
export const REVIEW_DIFF_ENV
```

<a id="interface-ReviewerRun"></a>

**`ReviewerRun`** · `packages/agent-factory/src/task/reviewer.ts:200-215` · interface · ×2 files · ×3 uses

```ts
export interface ReviewerRun
```

<a id="interface-VERDICT_ENDING"></a>

**`VERDICT_ENDING`** · `packages/agent-factory/src/task/reviewer.ts:198` · constant · ×2 files · ×3 uses

```ts
export const VERDICT_ENDING
```

How a prompt tells the reviewer to finish.

<a id="interface-runReviewer"></a>

**`runReviewer`** · `packages/agent-factory/src/task/reviewer.ts:228-255` · function · ×2 files · ×2 uses

```ts
export async function runReviewer(input: ReviewerLaunch): Promise<ReviewerRun>
```

One run of a reviewer child: the diff behind `read_diff`, the verdict its handoff.

<a id="interface-REVIEW_WORKSPACE_ENV"></a>

**`REVIEW_WORKSPACE_ENV`** · `packages/agent-factory/src/task/reviewer.ts:24` · constant · ×1 files · ×2 uses

```ts
export const REVIEW_WORKSPACE_ENV
```

The workspace a workspace's reviewer works for: the owner of the folders it borrows.

<a id="interface-VERDICT_TOOL"></a>

**`VERDICT_TOOL`** · `packages/agent-factory/src/task/reviewer.ts:21` · constant · ×1 files · ×3 uses

```ts
export const VERDICT_TOOL
```

<a id="interface-gatesSection"></a>

**`gatesSection`** · `packages/agent-factory/src/task/reviewer.ts:274-279` · function · ×1 files · ×1 uses

```ts
export function gatesSection(gates: GateData[]): string[]
```

The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a
test step's files): the reviewer reads them instead of running them again.

<a id="interface-readDiffText"></a>

**`readDiffText`** · `packages/agent-factory/src/task/reviewer.ts:87-98` · function · ×1 files · ×1 uses

```ts
export function readDiffText(json: string, paths?: readonly string[]): string
```

`read_diff`'s text of the diff file `json` (`{paths, patch}`): all of it, or only `paths` when given.

<a id="interface-reviewPatch"></a>

**`reviewPatch`** · `packages/agent-factory/src/task/reviewer.ts:35-41` · function · ×1 files · ×1 uses

```ts
export function reviewPatch(diff: Pick<TaskDiff, "paths" | "patch">, maxChars: number): string
```

The patch as the reviewer gets it: every changed path first, then the patch cut at `maxChars`.
- The header list survives any cut, capped at `PATHS_MAX`
- A cut adds a marker naming, uncapped, the file the cut falls in (its left-out and total lines) and every later
  file with its section's line count, so the reviewer knows exactly what it has not seen

<a id="interface-ReviewerLaunch"></a>

**`ReviewerLaunch`** · `packages/agent-factory/src/task/reviewer.ts:217-225` · interface · ×0 files · ×0 uses

```ts
export interface ReviewerLaunch extends RoleLaunch
```

<a id="interface-VERDICT_PARAMS"></a>

**`VERDICT_PARAMS`** · `packages/agent-factory/src/task/reviewer.ts:101-125` · constant · ×0 files · ×0 uses

```ts
export const VERDICT_PARAMS
```

The reviewer's answer format: `submit_verdict`'s parameters and a thread's output schema.

<a id="interface-VerdictParams"></a>

**`VerdictParams`** · `packages/agent-factory/src/task/reviewer.ts:126` · type · ×0 files · ×0 uses

```ts
export type VerdictParams
```

<a id="interface-parseFindings"></a>

**`parseFindings`** · `packages/agent-factory/src/task/reviewer.ts:129-146` · function · ×0 files · ×0 uses

```ts
export function parseFindings(value: unknown): Finding[] | string
```

The findings of a `submit_verdict` call, or a string that says what is wrong with `value`.

<a id="interface-parseVerdict"></a>

**`parseVerdict`** · `packages/agent-factory/src/task/reviewer.ts:177-184` · function · ×0 files · ×0 uses

```ts
export function parseVerdict(value: unknown): Verdict | string
```

A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with it.
