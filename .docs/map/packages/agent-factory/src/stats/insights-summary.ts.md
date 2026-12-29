# `packages/agent-factory/src/stats/insights-summary.ts`

Words what stands out in the factory's recent waves against the weeks before, plus a daily trend and outliers.

The `summary` section of the `insights` answer, so a reader sees which figure moved without reading raw tables. It states figures and comparisons by fixed rules, not causes.

Consumes:
- The waves with their tables and task states, one task time per started task, and the logged tool failures, read by `insights.ts`

Provides:
- Recent is waves begun in the last 7 days, baseline the 28 days before that; findings are empty when the recent span has under 5 waves or 20 merged tasks
- Cost per merged task: all cost of a span's waves with known cost, also waves or tasks that did not merge, over their tasks in state done
- The daily trend groups by the day a wave began and leaves out days without a merged task
- Costliest: recent waves of 3+ merged tasks whose cost per task lies above q3 + 1.5 IQR, ordered by total cost; 'usual' is the median

Facts:
- The model finding names only the dearest and cheapest model of orchestrator and reviewer, over waves where one model did the role
- A cost or time change under 25 % is no finding

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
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
