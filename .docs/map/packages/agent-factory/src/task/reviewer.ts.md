# `packages/agent-factory/src/task/reviewer.ts`

The reviewer child: an agent that sees the diff through `read_diff` and answers only with its verdict, on Pi through…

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
| [`ReviewerRun`](#interface-ReviewerRun) | interface | ×2 | ×3 |  | `packages/agent-factory/src/task/reviewer.ts:204-218` |
| [`STUB_PREFIX`](#interface-STUB_PREFIX) | constant | ×2 | ×2 | How an earlier review's tool result reaches the reviewer's model (`pi/reviewer-tool.ts`). | `packages/agent-factory/src/task/reviewer.ts:28` |
| [`runReviewer`](#interface-runReviewer) | function | ×2 | ×2 | One run of a reviewer child: the diff behind `read_diff`, the verdict read from its events. | `packages/agent-factory/src/task/reviewer.ts:231-261` |
| [`verdictEnding`](#interface-verdictEnding) | function | ×2 | ×3 | How the reviewer finishes: on an engine thread with its handoff, on Pi with the verdict tool. | `packages/agent-factory/src/task/reviewer.ts:193-195` |
| [`gatesSection`](#interface-gatesSection) | function | ×1 | ×2 | The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a test… | `packages/agent-factory/src/task/reviewer.ts:288-293` |
| [`lastReviewerWrite`](#interface-lastReviewerWrite) | function | ×1 | ×1 | When a reviewer last wrote any of its session files in `dir` (epoch ms), null before any. | `packages/agent-factory/src/task/reviewer.ts:198-202` |
| [`parseVerdict`](#interface-parseVerdict) | function | ×1 | ×1 | A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with… | `packages/agent-factory/src/task/reviewer.ts:153-160` |
| [`readDiffText`](#interface-readDiffText) | function | ×1 | ×1 | `read_diff`'s text of the diff file `json` (`{paths, patch}`): all of it, or only `paths` when given. | `packages/agent-factory/src/task/reviewer.ts:91-102` |
| [`reviewPatch`](#interface-reviewPatch) | function | ×1 | ×1 | The patch as the reviewer gets it: every changed path first, then the patch cut at `maxChars`. | `packages/agent-factory/src/task/reviewer.ts:39-45` |
| [`ReviewerLaunch`](#interface-ReviewerLaunch) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:220-228` |
| [`ReviewerOutput`](#interface-ReviewerOutput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:162-168` |
| [`VERDICT_TOOL`](#interface-VERDICT_TOOL) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/reviewer.ts:25` |
| [`parseFindings`](#interface-parseFindings) | function | ×0 | ×0 | The findings of a `submit_verdict` call, or a string that says what is wrong with `value`. | `packages/agent-factory/src/task/reviewer.ts:105-122` |
| [`readReviewerOutput`](#interface-readReviewerOutput) | function | ×0 | ×0 | Reads the reviewer's run: its last valid verdict call and the usage of every message. | `packages/agent-factory/src/task/reviewer.ts:171-181` |

<a id="interface-REVIEW_DIFF_ENV"></a>

**`REVIEW_DIFF_ENV`** · `packages/agent-factory/src/task/reviewer.ts:26` · constant · ×2 files · ×2 uses

```ts
export const REVIEW_DIFF_ENV
```

<a id="interface-ReviewerRun"></a>

**`ReviewerRun`** · `packages/agent-factory/src/task/reviewer.ts:204-218` · interface · ×2 files · ×3 uses

```ts
export interface ReviewerRun
```

<a id="interface-STUB_PREFIX"></a>

**`STUB_PREFIX`** · `packages/agent-factory/src/task/reviewer.ts:28` · constant · ×2 files · ×2 uses

```ts
export const STUB_PREFIX
```

How an earlier review's tool result reaches the reviewer's model (`pi/reviewer-tool.ts`).

<a id="interface-runReviewer"></a>

**`runReviewer`** · `packages/agent-factory/src/task/reviewer.ts:231-261` · function · ×2 files · ×2 uses

```ts
export async function runReviewer(input: ReviewerLaunch): Promise<ReviewerRun>
```

One run of a reviewer child: the diff behind `read_diff`, the verdict read from its events.

<a id="interface-verdictEnding"></a>

**`verdictEnding`** · `packages/agent-factory/src/task/reviewer.ts:193-195` · function · ×2 files · ×3 uses

```ts
export function verdictEnding(isThread: boolean): string
```

How the reviewer finishes: on an engine thread with its handoff, on Pi with the verdict tool.

<a id="interface-gatesSection"></a>

**`gatesSection`** · `packages/agent-factory/src/task/reviewer.ts:288-293` · function · ×1 files · ×2 uses

```ts
export function gatesSection(gates: GateData[]): string[]
```

The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a
test step's files): the reviewer reads them instead of running them again.

<a id="interface-lastReviewerWrite"></a>

**`lastReviewerWrite`** · `packages/agent-factory/src/task/reviewer.ts:198-202` · function · ×1 files · ×1 uses

```ts
export async function lastReviewerWrite(dir: string): Promise<number | null>
```

When a reviewer last wrote any of its session files in `dir` (epoch ms), null before any.

<a id="interface-parseVerdict"></a>

**`parseVerdict`** · `packages/agent-factory/src/task/reviewer.ts:153-160` · function · ×1 files · ×1 uses

```ts
export function parseVerdict(value: unknown): Verdict | string
```

A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with it.

<a id="interface-readDiffText"></a>

**`readDiffText`** · `packages/agent-factory/src/task/reviewer.ts:91-102` · function · ×1 files · ×1 uses

```ts
export function readDiffText(json: string, paths?: readonly string[]): string
```

`read_diff`'s text of the diff file `json` (`{paths, patch}`): all of it, or only `paths` when given.

<a id="interface-reviewPatch"></a>

**`reviewPatch`** · `packages/agent-factory/src/task/reviewer.ts:39-45` · function · ×1 files · ×1 uses

```ts
export function reviewPatch(diff: Pick<TaskDiff, "paths" | "patch">, maxChars: number): string
```

The patch as the reviewer gets it: every changed path first, then the patch cut at `maxChars`.
- The header list survives any cut, capped at `PATHS_MAX`
- A cut adds a marker naming, uncapped, the file the cut falls in (its left-out and total lines) and every later
  file with its section's line count, so the reviewer knows exactly what it has not seen

<a id="interface-ReviewerLaunch"></a>

**`ReviewerLaunch`** · `packages/agent-factory/src/task/reviewer.ts:220-228` · interface · ×0 files · ×0 uses

```ts
export interface ReviewerLaunch extends RoleLaunch
```

<a id="interface-ReviewerOutput"></a>

**`ReviewerOutput`** · `packages/agent-factory/src/task/reviewer.ts:162-168` · interface · ×0 files · ×0 uses

```ts
export interface ReviewerOutput
```

<a id="interface-VERDICT_TOOL"></a>

**`VERDICT_TOOL`** · `packages/agent-factory/src/task/reviewer.ts:25` · constant · ×0 files · ×0 uses

```ts
export const VERDICT_TOOL
```

<a id="interface-parseFindings"></a>

**`parseFindings`** · `packages/agent-factory/src/task/reviewer.ts:105-122` · function · ×0 files · ×0 uses

```ts
export function parseFindings(value: unknown): Finding[] | string
```

The findings of a `submit_verdict` call, or a string that says what is wrong with `value`.

<a id="interface-readReviewerOutput"></a>

**`readReviewerOutput`** · `packages/agent-factory/src/task/reviewer.ts:171-181` · function · ×0 files · ×0 uses

```ts
export function readReviewerOutput(events: readonly PiEvent[]): ReviewerOutput
```

Reads the reviewer's run: its last valid verdict call and the usage of every message.
