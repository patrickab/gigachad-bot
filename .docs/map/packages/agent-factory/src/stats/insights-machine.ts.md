# `packages/agent-factory/src/stats/insights-machine.ts`

The `machine` section of the `insights` answer: per machine what commands and agents used and how long work was stalled…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](../base/machine-usage.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`machineInsightOf`](#interface-machineInsightOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/insights-machine.ts:27-42` |

<a id="interface-machineInsightOf"></a>

**`machineInsightOf`** · `packages/agent-factory/src/stats/insights-machine.ts:27-42` · function · ×1 files · ×1 uses

```ts
export function machineInsightOf(waves: readonly InsightWave[], facts: RunFacts, window: TimeWindow): Insights["machine"]
```
