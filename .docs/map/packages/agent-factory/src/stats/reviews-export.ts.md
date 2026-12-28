# `packages/agent-factory/src/stats/reviews-export.ts`

The `reviews.findings` and `reviews.texts` answers (contract review-records): what reviews of waves and workspaces…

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
