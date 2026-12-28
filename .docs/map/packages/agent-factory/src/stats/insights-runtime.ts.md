# `packages/agent-factory/src/stats/insights-runtime.ts`

Splits each wave's elapsed time into agents, checks, landing, and the waits in queues, for reviews and for answers.

Many things overlap while a wave (one batch of tasks) runs, so every moment is given to exactly one activity by a fixed precedence. The result answers where the time of a wave went, next to the raw durations of its checks and their steps.

Consumes:
- Time spans, gate runs and launches from the run facts
- Each wave's start and end from insights.ts

Provides:
- Per covered wave and in total: milliseconds and share per activity, gate times by kind, step times by name
- The sweep that cuts a time window into segments by precedence, which the standstill figure uses too

Invariants:
- The parts sum exactly to the wall time; what no interval covers is `unaccounted`
- The order of `RUNTIME_PARTS` is the precedence: reordering it changes the figures
- A wave the run facts do not cover gets null, not zeros

Facts:
- Agent time before the first coder or documenter launch counts as orchestrating; when none launched, all of it does
- Gate and step times are raw sums, not cut to the wall time: parallel gates overlap, so they can exceed it
- Over all waves, gates run for a plan outside any wave are added to the total's gates and steps only, not to its time parts

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/figures-export.ts`](figures-export.ts.md)
- [`packages/agent-factory/src/stats/insights-standstills.ts`](insights-standstills.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runtimeOf`](#interface-runtimeOf) | function | ×2 | ×2 | The `RuntimeInsight` of `waves`; a live wave's wall time runs to `at`. | `packages/agent-factory/src/stats/insights-runtime.ts:26-40` |
| [`Interval`](#interface-Interval) | type | ×1 | ×4 | A stretch of time claimed by `part`. | `packages/agent-factory/src/stats/insights-runtime.ts:23` |
| [`Window`](#interface-Window) | type | ×1 | ×3 | ms since the epoch. | `packages/agent-factory/src/stats/insights-runtime.ts:21` |
| [`clip`](#interface-clip) | function | ×1 | ×1 | `interval` cut to `window`; nothing when no time of it is left. | `packages/agent-factory/src/stats/insights-runtime.ts:69-72` |
| [`gateDurations`](#interface-gateDurations) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/insights-runtime.ts:126-129` |
| [`isFailedCheck`](#interface-isFailedCheck) | function | ×1 | ×1 | Whether a check failed: a killed run or a broken environment says nothing about the change. | `packages/agent-factory/src/stats/insights-runtime.ts:132-135` |
| [`segmentsOf`](#interface-segmentsOf) | function | ×1 | ×1 | `window` in the segments between the intervals' boundaries, in order, each given to the first active part in… | `packages/agent-factory/src/stats/insights-runtime.ts:75-95` |

<a id="interface-runtimeOf"></a>

**`runtimeOf`** · `packages/agent-factory/src/stats/insights-runtime.ts:26-40` · function · ×2 files · ×2 uses

```ts
export function runtimeOf(waves: readonly InsightWave[], facts: RunFacts, at: string, scope: "all" | "wave"): RuntimeInsight
```

The `RuntimeInsight` of `waves`; a live wave's wall time runs to `at`.

<a id="interface-Interval"></a>

**`Interval`** · `packages/agent-factory/src/stats/insights-runtime.ts:23` · type · ×1 files · ×4 uses

```ts
export type Interval<Part extends string>
```

A stretch of time claimed by `part`.

<a id="interface-Window"></a>

**`Window`** · `packages/agent-factory/src/stats/insights-runtime.ts:21` · type · ×1 files · ×3 uses

```ts
export type Window
```

ms since the epoch.

<a id="interface-clip"></a>

**`clip`** · `packages/agent-factory/src/stats/insights-runtime.ts:69-72` · function · ×1 files · ×1 uses

```ts
export function clip<Part extends string>({ part, startMs, endMs }: Interval<Part>, window: Window): Interval<Part>[]
```

`interval` cut to `window`; nothing when no time of it is left.

<a id="interface-gateDurations"></a>

**`gateDurations`** · `packages/agent-factory/src/stats/insights-runtime.ts:126-129` · function · ×1 files · ×1 uses

```ts
export function gateDurations({ queuedAt, startedAt, endedAt }: GateFact): { queueMs: number; runMs: number }
```

<a id="interface-isFailedCheck"></a>

**`isFailedCheck`** · `packages/agent-factory/src/stats/insights-runtime.ts:132-135` · function · ×1 files · ×1 uses

```ts
export function isFailedCheck({ passed, steps }: GateFact): boolean
```

Whether a check failed: a killed run or a broken environment says nothing about the change.

<a id="interface-segmentsOf"></a>

**`segmentsOf`** · `packages/agent-factory/src/stats/insights-runtime.ts:75-95` · function · ×1 files · ×1 uses

```ts
export function segmentsOf<Part extends string>(intervals: readonly Interval<Part>[], precedence: readonly Part[], window: Window): (Window & { part: Part | null })[]
```

`window` in the segments between the intervals' boundaries, in order, each given to the first active part in `precedence`; `part` null: none is active.
