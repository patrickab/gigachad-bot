# `packages/agent-factory/src/stats/reviews-export.ts`

Exports what reviews found, what became of each finding, and what the reviewers were given.

These are the `reviews.findings` and `reviews.texts` answers, for programs that keep review records. It reads the waves' and workspaces' logs, the plans' points and the reviewers' session folders, and answers null for what they do not hold.

Consumes:
- The review ids and period selection of the figures export
- Plan points, reviewer launch contexts and run facts, and the stored review diffs

Provides:
- Each finding once, for the review that raised it, with answers, settlements, ruling and plan point
- By review id: the launch release, tree, base, prompt parts, diff and report

Facts:
- Workspace review findings have no answers, settlements, ruling or point; rejecting findings have no point
- A review counts as run by a reviewer when its scope is not `unchanged` and it has wall time
- A wave reviewer's session serves several reviews, so the launch behind one is found by its time window
- A wave review's diff file written after the review ended belongs to a later run of the same round and is not served
- A workspace review has no report here

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/stats/figures-export.ts`](figures-export.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-log.ts`](../workspace/workspace-review-log.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-reviews.ts`](../actions/actions-reviews.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reviewFindingsExport`](#interface-reviewFindingsExport) | function | ×1 | ×1 | `from`: ISO; the findings of the reviews `figures.export` answers for it, by default all. | `packages/agent-factory/src/stats/reviews-export.ts:24-36` |
| [`reviewTextsExport`](#interface-reviewTextsExport) | function | ×1 | ×1 | `ids`: of reviews as `figures.export` gives them; an unknown one and one of a review marked `unchanged` have no row. | `packages/agent-factory/src/stats/reviews-export.ts:86-98` |

<a id="interface-reviewFindingsExport"></a>

**`reviewFindingsExport`** · `packages/agent-factory/src/stats/reviews-export.ts:24-36` · function · ×1 files · ×1 uses

```ts
export async function reviewFindingsExport({ from }: { from?: string } = {}): Promise<ReviewFindingsExport>
```

`from`: ISO; the findings of the reviews `figures.export` answers for it, by default all.

<a id="interface-reviewTextsExport"></a>

**`reviewTextsExport`** · `packages/agent-factory/src/stats/reviews-export.ts:86-98` · function · ×1 files · ×1 uses

```ts
export async function reviewTextsExport({ ids }: { ids: string[] }): Promise<ReviewTextsExport>
```

`ids`: of reviews as `figures.export` gives them; an unknown one and one of a review marked `unchanged` have no row.
