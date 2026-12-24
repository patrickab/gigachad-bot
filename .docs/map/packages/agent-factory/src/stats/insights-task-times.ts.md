# `packages/agent-factory/src/stats/insights-task-times.ts`

The `taskTimes` section of the `insights` answer: where each task's time went, its rounds and its discarded work.

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`taskTimesOf`](#interface-taskTimesOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/insights-task-times.ts:39-43` |

<a id="interface-taskTimesOf"></a>

**`taskTimesOf`** · `packages/agent-factory/src/stats/insights-task-times.ts:39-43` · function · ×1 files · ×1 uses

```ts
export function taskTimesOf(tasks: readonly InsightTask[], waves: readonly InsightWave[], facts: RunFacts): TaskTime[]
```
