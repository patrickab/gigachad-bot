# `packages/agent-factory/src/stats/insights-machine.ts`

Computes the machine part of the factory's statistics: what commands and agents used, and how long work stalled.

It shows which commands, agent roles, tasks and waves (groups of tasks merged together) load each machine within a time window, and whether work waited for processor or memory. The statistics answer `insights` includes the result as its `machine` section. It only computes, apart from holding the few formats that the answer's card and the plan report both print; the caller reads the records.

Consumes:
- Command, launch and agent-reading facts of the whole scope, and machine samples
- The waves of the scope, to match a task's id with its key and an agent with its task

Provides:
- Per machine: use by command, role, task and wave, stall shares, and a pressure curve of at most 120 points
- The shared text for an unknown figure and for unmeasured runs, and the bytes of a GiB, for the insights card and the plan report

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
- The insights card and the plan report round seconds, GiB and shares differently, each in its own file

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

- [`packages/agent-factory/src/stats/insights-card.ts`](insights-card.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](plan-report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BYTES_PER_GIB`](#interface-BYTES_PER_GIB) | constant | ×2 | ×2 |  | `packages/agent-factory/src/stats/insights-machine.ts:18` |
| [`lowestKnown`](#interface-lowestKnown) | function | ×2 | ×2 |  | `packages/agent-factory/src/stats/insights-machine.ts:188-191` |
| [`orUnknown`](#interface-orUnknown) | constant | ×2 | ×34 |  | `packages/agent-factory/src/stats/insights-machine.ts:20` |
| [`unmeasuredText`](#interface-unmeasuredText) | constant | ×2 | ×3 | The note behind a count of runs or launches without a reading; empty without any. | `packages/agent-factory/src/stats/insights-machine.ts:22` |
| [`UNKNOWN`](#interface-UNKNOWN) | constant | ×1 | ×3 |  | `packages/agent-factory/src/stats/insights-machine.ts:19` |
| [`machineInsightOf`](#interface-machineInsightOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/insights-machine.ts:34-49` |

<a id="interface-BYTES_PER_GIB"></a>

**`BYTES_PER_GIB`** · `packages/agent-factory/src/stats/insights-machine.ts:18` · constant · ×2 files · ×2 uses

```ts
export const BYTES_PER_GIB
```

<a id="interface-lowestKnown"></a>

**`lowestKnown`** · `packages/agent-factory/src/stats/insights-machine.ts:188-191` · function · ×2 files · ×2 uses

```ts
export function lowestKnown(values: readonly (number | null)[]): number | null
```

<a id="interface-orUnknown"></a>

**`orUnknown`** · `packages/agent-factory/src/stats/insights-machine.ts:20` · constant · ×2 files · ×34 uses

```ts
export const orUnknown
```

<a id="interface-unmeasuredText"></a>

**`unmeasuredText`** · `packages/agent-factory/src/stats/insights-machine.ts:22` · constant · ×2 files · ×3 uses

```ts
export const unmeasuredText
```

The note behind a count of runs or launches without a reading; empty without any.

<a id="interface-UNKNOWN"></a>

**`UNKNOWN`** · `packages/agent-factory/src/stats/insights-machine.ts:19` · constant · ×1 files · ×3 uses

```ts
export const UNKNOWN
```

<a id="interface-machineInsightOf"></a>

**`machineInsightOf`** · `packages/agent-factory/src/stats/insights-machine.ts:34-49` · function · ×1 files · ×1 uses

```ts
export function machineInsightOf(waves: readonly InsightWave[], facts: RunFacts, window: TimeWindow): Insights["machine"]
```
