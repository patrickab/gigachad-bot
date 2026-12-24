# `packages/agent-factory/src/task/reviewer.ts`

Runs the reviewer agent on a diff and turns its answer into a checked verdict.

The reviewer is a read-only agent that judges a change before it merges. This file writes the diff it may read, runs it and accepts only a verdict in the fixed form; prose never counts. Whether the findings approve the change is decided elsewhere from their severities.

Consumes:
- The shared launcher for read-only child agents, which handles worktree, rate limits and undoing edits
- The run's event stream on Pi (`submit_verdict` calls) or the typed handoff of an engine thread

Provides:
- A review run with status, findings, UI checks, usage and duration
- The diff text the reviewer reads, cut at a size limit with a list of what was left out
- The prompt section on gates already passed, so the reviewer does not repeat them
- The agent value naming the workspace a workspace's reviewer works for, from which `factory borrow` takes the owner

Invariants:
- Findings and UI checks are empty unless the status is `ok`
- A run that was cancelled, failed or ended on a rate limit never yields a verdict, even if a verdict call is in its stream
- A reviewer that edited its worktree has its verdict voided as `failed`

State:
- Each review's diff is written as `<diffName>.diff.json` in the review's directory

Facts:
- A Pi reviewer that ends cleanly without a verdict gets one follow-up message; a thread gets none from here, since the shared launcher already asked it for a missing handoff and it is gone after its run
- A failed UI check without a screenshot path makes the whole verdict malformed
- A finding that claims a file is missing or unchanged is lowered to minor when that file is in the change
- The last valid verdict call wins; invalid ones are ignored
- The reviewer has no time limit
- The cut patch header lists at most 500 paths, while the marker after the cut names every left-out file

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](../pi/agent-values.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](../pi/reviewer-tool.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](commit-writer.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REVIEW_DIFF_ENV`](#interface-REVIEW_DIFF_ENV) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/reviewer.ts:26` |
| [`REVIEW_WORKSPACE_ENV`](#interface-REVIEW_WORKSPACE_ENV) | constant | ×2 | ×2 | The workspace a workspace's reviewer works for: the owner of the folders it borrows. | `packages/agent-factory/src/task/reviewer.ts:28` |
| [`ReviewerRun`](#interface-ReviewerRun) | interface | ×2 | ×3 |  | `packages/agent-factory/src/task/reviewer.ts:206-220` |
| [`STUB_PREFIX`](#interface-STUB_PREFIX) | constant | ×2 | ×2 | How an earlier review's tool result reaches the reviewer's model (`pi/reviewer-tool.ts`). | `packages/agent-factory/src/task/reviewer.ts:30` |
| [`runReviewer`](#interface-runReviewer) | function | ×2 | ×2 | One run of a reviewer child: the diff behind `read_diff`, the verdict read from its events. | `packages/agent-factory/src/task/reviewer.ts:233-265` |
| [`verdictEnding`](#interface-verdictEnding) | function | ×2 | ×3 | How the reviewer finishes: on an engine thread with its handoff, on Pi with the verdict tool. | `packages/agent-factory/src/task/reviewer.ts:195-197` |
| [`gatesSection`](#interface-gatesSection) | function | ×1 | ×1 | The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a test… | `packages/agent-factory/src/task/reviewer.ts:292-297` |
| [`lastReviewerWrite`](#interface-lastReviewerWrite) | function | ×1 | ×1 | When a reviewer last wrote any of its session files in `dir` (epoch ms), null before any. | `packages/agent-factory/src/task/reviewer.ts:200-204` |
| [`parseVerdict`](#interface-parseVerdict) | function | ×1 | ×1 | A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with… | `packages/agent-factory/src/task/reviewer.ts:155-162` |
| [`readDiffText`](#interface-readDiffText) | function | ×1 | ×1 | `read_diff`'s text of the diff file `json` (`{paths, patch}`): all of it, or only `paths` when given. | `packages/agent-factory/src/task/reviewer.ts:93-104` |
| [`reviewPatch`](#interface-reviewPatch) | function | ×1 | ×1 | The patch as the reviewer gets it: every changed path first, then the patch cut at `maxChars`. | `packages/agent-factory/src/task/reviewer.ts:41-47` |
| [`ReviewerLaunch`](#interface-ReviewerLaunch) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:222-230` |
| [`ReviewerOutput`](#interface-ReviewerOutput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:164-170` |
| [`VERDICT_TOOL`](#interface-VERDICT_TOOL) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:25` |
| [`parseFindings`](#interface-parseFindings) | function | ×0 | ×0 | The findings of a `submit_verdict` call, or a string that says what is wrong with `value`. | `packages/agent-factory/src/task/reviewer.ts:107-124` |
| [`readReviewerOutput`](#interface-readReviewerOutput) | function | ×0 | ×0 | Reads the reviewer's run: its last valid verdict call and the usage of every message. | `packages/agent-factory/src/task/reviewer.ts:173-183` |

<a id="interface-REVIEW_DIFF_ENV"></a>

**`REVIEW_DIFF_ENV`** · `packages/agent-factory/src/task/reviewer.ts:26` · constant · ×2 files · ×2 uses

```ts
export const REVIEW_DIFF_ENV
```

<a id="interface-REVIEW_WORKSPACE_ENV"></a>

**`REVIEW_WORKSPACE_ENV`** · `packages/agent-factory/src/task/reviewer.ts:28` · constant · ×2 files · ×2 uses

```ts
export const REVIEW_WORKSPACE_ENV
```

The workspace a workspace's reviewer works for: the owner of the folders it borrows.

<a id="interface-ReviewerRun"></a>

**`ReviewerRun`** · `packages/agent-factory/src/task/reviewer.ts:206-220` · interface · ×2 files · ×3 uses

```ts
export interface ReviewerRun
```

<a id="interface-STUB_PREFIX"></a>

**`STUB_PREFIX`** · `packages/agent-factory/src/task/reviewer.ts:30` · constant · ×2 files · ×2 uses

```ts
export const STUB_PREFIX
```

How an earlier review's tool result reaches the reviewer's model (`pi/reviewer-tool.ts`).

<a id="interface-runReviewer"></a>

**`runReviewer`** · `packages/agent-factory/src/task/reviewer.ts:233-265` · function · ×2 files · ×2 uses

```ts
export async function runReviewer(input: ReviewerLaunch): Promise<ReviewerRun>
```

One run of a reviewer child: the diff behind `read_diff`, the verdict read from its events.

<a id="interface-verdictEnding"></a>

**`verdictEnding`** · `packages/agent-factory/src/task/reviewer.ts:195-197` · function · ×2 files · ×3 uses

```ts
export function verdictEnding(isThread: boolean): string
```

How the reviewer finishes: on an engine thread with its handoff, on Pi with the verdict tool.

<a id="interface-gatesSection"></a>

**`gatesSection`** · `packages/agent-factory/src/task/reviewer.ts:292-297` · function · ×1 files · ×1 uses

```ts
export function gatesSection(gates: GateData[]): string[]
```

The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a
test step's files): the reviewer reads them instead of running them again.

<a id="interface-lastReviewerWrite"></a>

**`lastReviewerWrite`** · `packages/agent-factory/src/task/reviewer.ts:200-204` · function · ×1 files · ×1 uses

```ts
export async function lastReviewerWrite(dir: string): Promise<number | null>
```

When a reviewer last wrote any of its session files in `dir` (epoch ms), null before any.

<a id="interface-parseVerdict"></a>

**`parseVerdict`** · `packages/agent-factory/src/task/reviewer.ts:155-162` · function · ×1 files · ×1 uses

```ts
export function parseVerdict(value: unknown): Verdict | string
```

A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with it.

<a id="interface-readDiffText"></a>

**`readDiffText`** · `packages/agent-factory/src/task/reviewer.ts:93-104` · function · ×1 files · ×1 uses

```ts
export function readDiffText(json: string, paths?: readonly string[]): string
```

`read_diff`'s text of the diff file `json` (`{paths, patch}`): all of it, or only `paths` when given.

<a id="interface-reviewPatch"></a>

**`reviewPatch`** · `packages/agent-factory/src/task/reviewer.ts:41-47` · function · ×1 files · ×1 uses

```ts
export function reviewPatch(diff: Pick<TaskDiff, "paths" | "patch">, maxChars: number): string
```

The patch as the reviewer gets it: every changed path first, then the patch cut at `maxChars`.
- The header list survives any cut, capped at `PATHS_MAX`
- A cut adds a marker naming, uncapped, the file the cut falls in (its left-out and total lines) and every later
  file with its section's line count, so the reviewer knows exactly what it has not seen

<a id="interface-ReviewerLaunch"></a>

**`ReviewerLaunch`** · `packages/agent-factory/src/task/reviewer.ts:222-230` · interface · ×0 files · ×0 uses

```ts
export interface ReviewerLaunch extends RoleLaunch
```

<a id="interface-ReviewerOutput"></a>

**`ReviewerOutput`** · `packages/agent-factory/src/task/reviewer.ts:164-170` · interface · ×0 files · ×0 uses

```ts
export interface ReviewerOutput
```

<a id="interface-VERDICT_TOOL"></a>

**`VERDICT_TOOL`** · `packages/agent-factory/src/task/reviewer.ts:25` · constant · ×0 files · ×0 uses

```ts
export const VERDICT_TOOL
```

<a id="interface-parseFindings"></a>

**`parseFindings`** · `packages/agent-factory/src/task/reviewer.ts:107-124` · function · ×0 files · ×0 uses

```ts
export function parseFindings(value: unknown): Finding[] | string
```

The findings of a `submit_verdict` call, or a string that says what is wrong with `value`.

<a id="interface-readReviewerOutput"></a>

**`readReviewerOutput`** · `packages/agent-factory/src/task/reviewer.ts:173-183` · function · ×0 files · ×0 uses

```ts
export function readReviewerOutput(events: readonly PiEvent[]): ReviewerOutput
```

Reads the reviewer's run: its last valid verdict call and the usage of every message.
