# `packages/agent-factory/src/agents/metrics.ts`

Computes the costs, times and counts the factory shows about its agent runs, tasks, waves and plans.

Views take the cost sums of agent runs, tasks, waves and plans from here so that the same figure does not come out differently in two places; tokens, tool calls, workspace costs and the statistics' own times are added up in other modules. It also defines what counts as a model call in a session file, which everything about cost rests on.

Consumes:
- Session entries in Pi's shape
- Agent runs, task facts, gate runs and review records already collected by callers

Provides:
- The usage of a session, and cost per agent type, task and plan
- The per-done-task averages over a window of plans
- Where a wave's wall time went: coding, gates, review, merge, waiting
- Quartiles of a set of values

Invariants:
- Cost sums of agent runs, tasks, waves and plans belong here; the session figures, the workspaces and the statistics add up their own tokens, costs and times
- A run's unknown usage is null, never 0, and such runs are named separately; inside a session a call without usage is left out of the sum
- Costs are unrounded dollars and times are milliseconds
- A model call is an assistant message with usage or a separate `usage` entry (cache warming); both count towards cost, only messages count as turns
- It imports at run time only the base helpers, so modules loaded by detached runners may use it

Facts:
- Two sums exist on purpose: a displayed total skips unknown members, while a total behind an average turns null when any member is unknown
- A plan-count window takes the first plans of the list, so callers must pass plans newest first
- A wave's merge time is its tasks' merging time plus what remains of its own reviewing and merging stages after its gates and reviews
- Time a wave spends queued counts nowhere; cancelled tasks are left out of task totals
- A review entry handed to a task's session is not that session's own model call

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](session-figures.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](../plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/insights-comparison.ts`](../stats/insights-comparison.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](../stats/insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](../stats/insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](../stats/insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](../stats/insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](../stats/insights-task-times.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](../wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sumKnown`](#interface-sumKnown) | function | ×12 | ×31 | The sum of the known values; null when none is known. | `packages/agent-factory/src/agents/metrics.ts:62-65` |
| [`cost`](#interface-cost) | function | ×7 | ×17 | The runs' known costs summed; null when none is known. A run of unknown usage is never summed as 0: `unknownRuns` names… | `packages/agent-factory/src/agents/metrics.ts:78-80` |
| [`known`](#interface-known) | function | ×7 | ×18 |  | `packages/agent-factory/src/agents/metrics.ts:183-185` |
| [`callUsage`](#interface-callUsage) | function | ×5 | ×6 | The usage of the model call `entry` holds, null for any other entry. | `packages/agent-factory/src/agents/metrics.ts:31-33` |
| [`fiveNumbers`](#interface-fiveNumbers) | function | ×5 | ×14 | Min, quartiles (`quantile`) and max of `values`; null for none. | `packages/agent-factory/src/agents/metrics.ts:188-192` |
| [`unknownRuns`](#interface-unknownRuns) | function | ×5 | ×5 | The runs whose usage is unknown, named. | `packages/agent-factory/src/agents/metrics.ts:83-85` |
| [`runsUsage`](#interface-runsUsage) | function | ×4 | ×5 | The known usages summed; null when none is known. | `packages/agent-factory/src/agents/metrics.ts:73-75` |
| [`sumAll`](#interface-sumAll) | function | ×4 | ×7 | The sum, null as soon as one value is unknown: a mean over it must not leave a member out. | `packages/agent-factory/src/agents/metrics.ts:68-70` |
| [`Kept`](#interface-Kept) | interface | ×2 | ×8 | A final wave's kept record: its runs and task facts, not sums, and its table. `began`: its start event, else its… | `packages/agent-factory/src/agents/metrics.ts:50-56` |
| [`modelCall`](#interface-modelCall) | function | ×2 | ×4 | The record of the model call `entry` holds (its `usage`, `provider`, `model`): the message's or the `usage` entry's;… | `packages/agent-factory/src/agents/metrics.ts:23-28` |
| [`taskCost`](#interface-taskCost) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/metrics.ts:108-110` |
| [`taskCount`](#interface-taskCount) | function | ×2 | ×3 | Done tasks, and every task but the cancelled ones: the one rule for a look and a kept record alike. | `packages/agent-factory/src/agents/metrics.ts:99-101` |
| [`DoneTasks`](#interface-DoneTasks) | type | ×1 | ×4 | Done tasks summed: how many, their own cost (dollars) and time (ms); a sum with an unknown member is null. | `packages/agent-factory/src/agents/metrics.ts:113` |
| [`PerTask`](#interface-PerTask) | interface | ×1 | ×1 | Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,… | `packages/agent-factory/src/agents/metrics.ts:133-141` |
| [`PlanTasks`](#interface-PlanTasks) | type | ×1 | ×1 | A plan as `perTask` reads it: its done tasks, its whole cost (dollars) and its duration (ms). | `packages/agent-factory/src/agents/metrics.ts:127` |
| [`TaskFact`](#interface-TaskFact) | interface | ×1 | ×1 | A task's fact: `time` from its first state to done (or to its last state), all states, ms; `pending`: never started. | `packages/agent-factory/src/agents/metrics.ts:41-47` |
| [`addDoneTasks`](#interface-addDoneTasks) | function | ×1 | ×1 | Several waves' done tasks as one. | `packages/agent-factory/src/agents/metrics.ts:122-124` |
| [`byType`](#interface-byType) | function | ×1 | ×1 | The runs by type, in the order of each type's first run. | `packages/agent-factory/src/agents/metrics.ts:88-96` |
| [`doneTasks`](#interface-doneTasks) | function | ×1 | ×2 | The done ones of `tasks`, summed. | `packages/agent-factory/src/agents/metrics.ts:116-119` |
| [`perTask`](#interface-perTask) | function | ×1 | ×1 | `plans`: newest first. | `packages/agent-factory/src/agents/metrics.ts:144-157` |
| [`sessionUsage`](#interface-sessionUsage) | function | ×1 | ×1 | The usage of every model call among a session file's entries; zero without one. | `packages/agent-factory/src/agents/metrics.ts:36-38` |
| [`taskUsage`](#interface-taskUsage) | function | ×1 | ×1 | A task's whole usage: its own run and its scouts' (the runs of its id) and its review records (contract review-records). | `packages/agent-factory/src/agents/metrics.ts:104-106` |
| [`waveTime`](#interface-waveTime) | function | ×1 | ×1 | Where the wave's wall time went. `tasks`: each started task's time by state (`spentUntil`). The wave's `reviewing` and… | `packages/agent-factory/src/agents/metrics.ts:166-181` |
| [`TypeTotals`](#interface-TypeTotals) | type | ×0 | ×0 | Per agent type: how many, their cost (dollars) and time (ms), each summed as `sumKnown`. | `packages/agent-factory/src/agents/metrics.ts:59` |
| [`WaveSpans`](#interface-WaveSpans) | type | ×0 | ×0 | A wave as `waveTime` reads it: its time by stage (`waveSpentUntil`), its gate runs and its reviews. | `packages/agent-factory/src/agents/metrics.ts:160` |

<a id="interface-sumKnown"></a>

**`sumKnown`** · `packages/agent-factory/src/agents/metrics.ts:62-65` · function · ×12 files · ×31 uses

```ts
export function sumKnown(values: readonly (number | null)[]): number | null
```

The sum of the known values; null when none is known.

<a id="interface-cost"></a>

**`cost`** · `packages/agent-factory/src/agents/metrics.ts:78-80` · function · ×7 files · ×17 uses

```ts
export function cost(runs: readonly Pick<AgentRun, "usage">[]): number | null
```

The runs' known costs summed; null when none is known. A run of unknown usage is never summed as 0: `unknownRuns` names it.

<a id="interface-known"></a>

**`known`** · `packages/agent-factory/src/agents/metrics.ts:183-185` · function · ×7 files · ×18 uses

```ts
export function known(values: readonly (number | null)[]): number[]
```

<a id="interface-callUsage"></a>

**`callUsage`** · `packages/agent-factory/src/agents/metrics.ts:31-33` · function · ×5 files · ×6 uses

```ts
export function callUsage(entry: Entry): Usage | null
```

The usage of the model call `entry` holds, null for any other entry.

<a id="interface-fiveNumbers"></a>

**`fiveNumbers`** · `packages/agent-factory/src/agents/metrics.ts:188-192` · function · ×5 files · ×14 uses

```ts
export function fiveNumbers(values: readonly number[]): FiveNumbers | null
```

Min, quartiles (`quantile`) and max of `values`; null for none.

<a id="interface-unknownRuns"></a>

**`unknownRuns`** · `packages/agent-factory/src/agents/metrics.ts:83-85` · function · ×5 files · ×5 uses

```ts
export function unknownRuns(runs: readonly Pick<AgentRun, "id" | "usage">[]): Unknown[]
```

The runs whose usage is unknown, named.

<a id="interface-runsUsage"></a>

**`runsUsage`** · `packages/agent-factory/src/agents/metrics.ts:73-75` · function · ×4 files · ×5 uses

```ts
export function runsUsage(runs: readonly { usage: Usage | null }[]): Usage | null
```

The known usages summed; null when none is known.

<a id="interface-sumAll"></a>

**`sumAll`** · `packages/agent-factory/src/agents/metrics.ts:68-70` · function · ×4 files · ×7 uses

```ts
export function sumAll(values: readonly (number | null)[]): number | null
```

The sum, null as soon as one value is unknown: a mean over it must not leave a member out.

<a id="interface-Kept"></a>

**`Kept`** · `packages/agent-factory/src/agents/metrics.ts:50-56` · interface · ×2 files · ×8 uses

```ts
export interface Kept
```

A final wave's kept record: its runs and task facts, not sums, and its table. `began`: its start event, else its declaration; `ended`: its final stage.

<a id="interface-modelCall"></a>

**`modelCall`** · `packages/agent-factory/src/agents/metrics.ts:23-28` · function · ×2 files · ×4 uses

```ts
export function modelCall(entry: Entry): Entry | null
```

The record of the model call `entry` holds (its `usage`, `provider`, `model`): the message's or the `usage` entry's; null for any other entry.

<a id="interface-taskCost"></a>

**`taskCost`** · `packages/agent-factory/src/agents/metrics.ts:108-110` · function · ×2 files · ×2 uses

```ts
export function taskCost(runs: readonly Pick<AgentRun, "task" | "usage">[], reviews: readonly { usage: Usage | null }[], taskId: string): number | null
```

<a id="interface-taskCount"></a>

**`taskCount`** · `packages/agent-factory/src/agents/metrics.ts:99-101` · function · ×2 files · ×3 uses

```ts
export function taskCount(tasks: readonly { state: State | "pending" }[]): { done: number; total: number }
```

Done tasks, and every task but the cancelled ones: the one rule for a look and a kept record alike.

<a id="interface-DoneTasks"></a>

**`DoneTasks`** · `packages/agent-factory/src/agents/metrics.ts:113` · type · ×1 files · ×4 uses

```ts
export type DoneTasks
```

Done tasks summed: how many, their own cost (dollars) and time (ms); a sum with an unknown member is null.

<a id="interface-PerTask"></a>

**`PerTask`** · `packages/agent-factory/src/agents/metrics.ts:133-141` · interface · ×1 files · ×1 uses

```ts
export interface PerTask
```

Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,
`allInCost` the plans' whole cost, `throughput` the plans' durations; null without a done task or with an unknown member.

<a id="interface-PlanTasks"></a>

**`PlanTasks`** · `packages/agent-factory/src/agents/metrics.ts:127` · type · ×1 files · ×1 uses

```ts
export type PlanTasks
```

A plan as `perTask` reads it: its done tasks, its whole cost (dollars) and its duration (ms).

<a id="interface-TaskFact"></a>

**`TaskFact`** · `packages/agent-factory/src/agents/metrics.ts:41-47` · interface · ×1 files · ×1 uses

```ts
export interface TaskFact
```

A task's fact: `time` from its first state to done (or to its last state), all states, ms; `pending`: never started.

<a id="interface-addDoneTasks"></a>

**`addDoneTasks`** · `packages/agent-factory/src/agents/metrics.ts:122-124` · function · ×1 files · ×1 uses

```ts
export function addDoneTasks(parts: readonly DoneTasks[]): DoneTasks
```

Several waves' done tasks as one.

<a id="interface-byType"></a>

**`byType`** · `packages/agent-factory/src/agents/metrics.ts:88-96` · function · ×1 files · ×1 uses

```ts
export function byType(runs: readonly Pick<AgentRun, "type" | "usage" | "time">[]): TypeTotals
```

The runs by type, in the order of each type's first run.

<a id="interface-doneTasks"></a>

**`doneTasks`** · `packages/agent-factory/src/agents/metrics.ts:116-119` · function · ×1 files · ×2 uses

```ts
export function doneTasks(tasks: readonly { state: State | "pending"; cost: number | null; time: number | null }[]): DoneTasks
```

The done ones of `tasks`, summed.

<a id="interface-perTask"></a>

**`perTask`** · `packages/agent-factory/src/agents/metrics.ts:144-157` · function · ×1 files · ×1 uses

```ts
export function perTask(plans: readonly PlanTasks[], window: Window): PerTask
```

`plans`: newest first.

<a id="interface-sessionUsage"></a>

**`sessionUsage`** · `packages/agent-factory/src/agents/metrics.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function sessionUsage(entries: readonly Entry[]): Usage
```

The usage of every model call among a session file's entries; zero without one.

<a id="interface-taskUsage"></a>

**`taskUsage`** · `packages/agent-factory/src/agents/metrics.ts:104-106` · function · ×1 files · ×1 uses

```ts
export function taskUsage(runs: readonly Pick<AgentRun, "task" | "usage">[], reviews: readonly { usage: Usage | null }[], taskId: string): Usage | null
```

A task's whole usage: its own run and its scouts' (the runs of its id) and its review records (contract review-records).

<a id="interface-waveTime"></a>

**`waveTime`** · `packages/agent-factory/src/agents/metrics.ts:166-181` · function · ×1 files · ×1 uses

```ts
export function waveTime(wave: WaveSpans, tasks: readonly Partial<Record<State | "gates", number>>[]): WaveTime
```

Where the wave's wall time went. `tasks`: each started task's time by state (`spentUntil`). The wave's
`reviewing` and `merging` time not spent in its gates or reviews is its rebase and landing (`merge`); `queued` counts nowhere.

<a id="interface-TypeTotals"></a>

**`TypeTotals`** · `packages/agent-factory/src/agents/metrics.ts:59` · type · ×0 files · ×0 uses

```ts
export type TypeTotals
```

Per agent type: how many, their cost (dollars) and time (ms), each summed as `sumKnown`.

<a id="interface-WaveSpans"></a>

**`WaveSpans`** · `packages/agent-factory/src/agents/metrics.ts:160` · type · ×0 files · ×0 uses

```ts
export type WaveSpans
```

A wave as `waveTime` reads it: its time by stage (`waveSpentUntil`), its gate runs and its reviews.
