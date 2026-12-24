# `packages/agent-factory/src/stats/insights-machine.ts`

Computes the machine part of the factory's statistics: what commands and agents used, and how long work stalled.

It shows which commands, agent roles, tasks and waves (groups of tasks merged together) load each machine within a time window, and whether work waited for processor or memory. The statistics answer `insights` includes the result as its `machine` section. It only computes; the caller reads the records.

Consumes:
- Command, launch and agent-reading facts of the whole scope, and machine samples
- The waves of the scope, to match a task's id with its key and an agent with its task

Provides:
- Per machine: use by command, role, task and wave, stall shares, and a pressure curve of at most 120 points

Invariants:
- A sum, mean or peak of nothing known is null, never 0
- The window includes its start and excludes its end: a command counts by its end, a launch by its last reading
- Memory and process peaks are combined by the highest value; only processor times are summed

Facts:
- A launch without a reading counts by its start and as unmeasured, so it shows as unknown instead of vanishing
- Sums leave unknown values out: read them together with the `unmeasured` count beside them
- A launch counts whole in the window of its last reading, also what it used before the window began
- Facts name a task by id or by key; both become one entry only where a wave of the scope knows the task
- Facts without a machine name form a group of their own with machine null
- Spans of the pressure curve without a sample are left out, so its points are not evenly spaced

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
