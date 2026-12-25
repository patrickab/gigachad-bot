# `packages/agent-factory/src/stats/insights-summary.ts`

The `summary` section of the `insights` answer: what stands out in the recent waves, said in words by fixed rules.

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`summaryOf`](#interface-summaryOf) | function | ×1 | ×1 | `tasks` and `taskTimes`: the answer's, one per started task of `waves` in the same order; `failures`: every logged one. | `packages/agent-factory/src/stats/insights-summary.ts:62-84` |

<a id="interface-summaryOf"></a>

**`summaryOf`** · `packages/agent-factory/src/stats/insights-summary.ts:62-84` · function · ×1 files · ×1 uses

```ts
export function summaryOf(waves: readonly InsightWave[], tasks: readonly InsightTask[], taskTimes: readonly TaskTime[], failures: readonly ToolFailure[], at: string): InsightSummary
```

`tasks` and `taskTimes`: the answer's, one per started task of `waves` in the same order; `failures`: every logged one.
