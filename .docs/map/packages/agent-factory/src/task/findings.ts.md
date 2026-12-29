# `packages/agent-factory/src/task/findings.ts`

Gives review findings their ids, reads recorded ones of any age and writes them as text for agents and answers.

A finding is one problem a reviewer reports. It is the factory's one place for this and is pure.

Consumes:
- The finding, answer, ruling and severity types of `agent-definitions/contracts`

Provides:
- Stable ids for accepted and older findings, and older records and severity names read into today's form
- Markdown for fixers, reviewers and those who rule on disputes, including the earlier findings a review must settle
- Faults when a hand-over does not name each due finding id exactly once
- Which findings a review raised itself, and the published form of findings

Invariants:
- The id of an older record is hashed from its round, position and recorded values, including the severity name as recorded, so every log holding it yields the same id
- A finding a ruling closed (`must_fix` false) is not settled again
- The severity the factory gives what it keeps or downgrades (`medium`) never rejects

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/stats/figures-export.ts`](../stats/figures-export.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](../wave/finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`answeredFinding`](#interface-answeredFinding) | function | ×4 | ×4 |  | `packages/agent-factory/src/task/findings.ts:146-148` |
| [`readFindings`](#interface-readFindings) | function | ×4 | ×6 | Reads the findings recorded for a review's `round`. An older one gets the same id from every log that holds it. | `packages/agent-factory/src/task/findings.ts:29-42` |
| [`findingIdFaults`](#interface-findingIdFaults) | function | ×3 | ×3 | What is wrong with the ids `named` in `field` of a hand-over, where each of `due` has to be named exactly once. | `packages/agent-factory/src/task/findings.ts:69-79` |
| [`findingText`](#interface-findingText) | function | ×3 | ×3 | The whole finding as a Markdown list item with its id, for the agent that fixes it, rules on it or reviews again. | `packages/agent-factory/src/task/findings.ts:63-66` |
| [`newFindings`](#interface-newFindings) | function | ×3 | ×5 | What a review found itself: its findings without those carried over, which its `earlier` names. | `packages/agent-factory/src/task/findings.ts:142-144` |
| [`KEPT_SEVERITY`](#interface-KEPT_SEVERITY) | constant | ×2 | ×3 | The severity of what the factory itself keeps or downgrades: it never rejects. | `packages/agent-factory/src/task/findings.ts:15` |
| [`RecordedFinding`](#interface-RecordedFinding) | type | ×2 | ×3 |  | `packages/agent-factory/src/task/findings.ts:12` |
| [`answeredReview`](#interface-answeredReview) | function | ×2 | ×3 | A review of a task or wave as published. | `packages/agent-factory/src/task/findings.ts:151-153` |
| [`earlierFindingsSection`](#interface-earlierFindingsSection) | function | ×2 | ×2 | The prompt lines on the earlier findings a review is told of: those it has to settle, then those closed by a ruling. | `packages/agent-factory/src/task/findings.ts:97-117` |
| [`rejectingText`](#interface-rejectingText) | function | ×2 | ×2 | The findings that reject, each whole; one the reviewer kept open (`earlier`) or a ruling upheld says why. | `packages/agent-factory/src/task/findings.ts:126-133` |
| [`acceptedFindingId`](#interface-acceptedFindingId) | function | ×1 | ×1 | The id of the finding at `position` of an accepted verdict: the same one each time the hand-over is accepted. | `packages/agent-factory/src/task/findings.ts:24-26` |
| [`disputedText`](#interface-disputedText) | function | ×1 | ×1 | The disputed findings whole, each with both sides' reasons, for who rules on them. | `packages/agent-factory/src/task/findings.ts:136-139` |
| [`findingsToSettle`](#interface-findingsToSettle) | function | ×1 | ×1 | The earlier findings a review has to settle: all but those a ruling closed. | `packages/agent-factory/src/task/findings.ts:85-87` |
| [`indentedInItem`](#interface-indentedInItem) | function | ×1 | ×1 | Indents the further lines of `text`, so they stay within the Markdown list item it is written into. | `packages/agent-factory/src/task/findings.ts:58-60` |
| [`readSeverityCounts`](#interface-readSeverityCounts) | function | ×1 | ×1 | Counts by severity as an ended wave's figures recorded them, under today's names. | `packages/agent-factory/src/task/findings.ts:45-48` |

<a id="interface-answeredFinding"></a>

**`answeredFinding`** · `packages/agent-factory/src/task/findings.ts:146-148` · function · ×4 files · ×4 uses

```ts
export function answeredFinding(finding: Finding): AnsweredFinding
```

<a id="interface-readFindings"></a>

**`readFindings`** · `packages/agent-factory/src/task/findings.ts:29-42` · function · ×4 files · ×6 uses

```ts
export function readFindings(round: number, recorded: readonly RecordedFinding[]): Finding[]
```

Reads the findings recorded for a review's `round`. An older one gets the same id from every log that holds it.

<a id="interface-findingIdFaults"></a>

**`findingIdFaults`** · `packages/agent-factory/src/task/findings.ts:69-79` · function · ×3 files · ×3 uses

```ts
export function findingIdFaults(field: string, named: readonly string[], due: readonly string[]): string[]
```

What is wrong with the ids `named` in `field` of a hand-over, where each of `due` has to be named exactly once.

<a id="interface-findingText"></a>

**`findingText`** · `packages/agent-factory/src/task/findings.ts:63-66` · function · ×3 files · ×3 uses

```ts
export function findingText(finding: Finding): string
```

The whole finding as a Markdown list item with its id, for the agent that fixes it, rules on it or reviews again.

<a id="interface-newFindings"></a>

**`newFindings`** · `packages/agent-factory/src/task/findings.ts:142-144` · function · ×3 files · ×5 uses

```ts
export function newFindings({ findings, earlier = [] }: { findings: readonly Finding[]; earlier?: readonly EarlierFinding[] }): Finding[]
```

What a review found itself: its findings without those carried over, which its `earlier` names.

<a id="interface-KEPT_SEVERITY"></a>

**`KEPT_SEVERITY`** · `packages/agent-factory/src/task/findings.ts:15` · constant · ×2 files · ×3 uses

```ts
export const KEPT_SEVERITY: Severity
```

The severity of what the factory itself keeps or downgrades: it never rejects.

<a id="interface-RecordedFinding"></a>

**`RecordedFinding`** · `packages/agent-factory/src/task/findings.ts:12` · type · ×2 files · ×3 uses

```ts
export type RecordedFinding
```

<a id="interface-answeredReview"></a>

**`answeredReview`** · `packages/agent-factory/src/task/findings.ts:151-153` · function · ×2 files · ×3 uses

```ts
export function answeredReview<Review extends { findings: readonly Finding[] }>(review: Review): Omit<Review, "findings"> & { findings: AnsweredFinding[] }
```

A review of a task or wave as published.

<a id="interface-earlierFindingsSection"></a>

**`earlierFindingsSection`** · `packages/agent-factory/src/task/findings.ts:97-117` · function · ×2 files · ×2 uses

```ts
export function earlierFindingsSection(earlier: readonly FindingToSettle[]): string[]
```

The prompt lines on the earlier findings a review is told of: those it has to settle, then those closed by a ruling.

<a id="interface-rejectingText"></a>

**`rejectingText`** · `packages/agent-factory/src/task/findings.ts:126-133` · function · ×2 files · ×2 uses

```ts
export function rejectingText(findings: readonly Finding[], earlier: readonly EarlierFinding[] = [], rulings: readonly FindingRuling[] = []): string
```

The findings that reject, each whole; one the reviewer kept open (`earlier`) or a ruling upheld says why.

<a id="interface-acceptedFindingId"></a>

**`acceptedFindingId`** · `packages/agent-factory/src/task/findings.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function acceptedFindingId(handOver: HandOverId, position: number): string
```

The id of the finding at `position` of an accepted verdict: the same one each time the hand-over is accepted.

<a id="interface-disputedText"></a>

**`disputedText`** · `packages/agent-factory/src/task/findings.ts:136-139` · function · ×1 files · ×1 uses

```ts
export function disputedText(disputed: readonly Finding[], { answers = [], earlier = [] }: { answers?: readonly FindingAnswer[]; earlier?: readonly EarlierFinding[] }): string
```

The disputed findings whole, each with both sides' reasons, for who rules on them.

<a id="interface-findingsToSettle"></a>

**`findingsToSettle`** · `packages/agent-factory/src/task/findings.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function findingsToSettle(earlier: readonly FindingToSettle[]): Finding[]
```

The earlier findings a review has to settle: all but those a ruling closed.

<a id="interface-indentedInItem"></a>

**`indentedInItem`** · `packages/agent-factory/src/task/findings.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function indentedInItem(text: string): string
```

Indents the further lines of `text`, so they stay within the Markdown list item it is written into.

<a id="interface-readSeverityCounts"></a>

**`readSeverityCounts`** · `packages/agent-factory/src/task/findings.ts:45-48` · function · ×1 files · ×1 uses

```ts
export function readSeverityCounts(recorded: Readonly<Record<string, number>>): Record<Severity, number>
```

Counts by severity as an ended wave's figures recorded them, under today's names.
