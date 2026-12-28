# `packages/agent-factory/src/stats/insights.ts`

Builds the factory's statistics answer: cost, time, tokens and outliers per role, task and plan.

It covers either every finished wave with a kept record (one batch of tasks each) or a single wave, which may still run. A thin reading part gathers records, facts and failure logs; a pure core turns them into the answer and hands the special sections to the neighbouring files.

Consumes:
- Kept records of finished waves; a wave without one is computed now from its live state
- Each wave's log, for its merge, its waits and reviews and the times it rested on purpose
- The run facts, read once per answer, and the tool-failure logs of the plans in scope
- Plan states, for when a plan landed

Provides:
- The versioned `insights` answer, with values in dollars and milliseconds, unrounded
- A core free of file access that also builds the answer's sample
- Over all waves with a given split, the comparison of the merged waves before and after a time or a release
- The rule of which waves count over all waves, the reading of one wave, its per-task figures and the ISO time check, which the figures export (`figures-export.ts`) uses too

Invariants:
- An unknown cost or time is null, never 0, but a role's token, turn, failed-call and probe sums count a row without figures as 0; `lanes`, `trend` and `specifications` are null when they do not belong to the scope
- Over all waves only kept records are used and no session file is read: this keeps the answer fast over the whole history
- The machine samples read are those of exactly the window the answer names

Facts:
- The asked time window bounds the `machine` section alone; by default it is a wave's start to its end or now, over all waves the 7 days before its end
- A given time is brought to the facts' ISO format, because facts are compared as text
- A running or unrecorded wave is missing from the answer over all waves
- Lanes exist only for one wave; trend and specifications only over all waves
- An outlier lies strictly above the third quartile plus 1.5 times the interquartile range of its role
- A single wave's tool failures are those of its launched sessions, so a wave without run facts has them as null
- A split together with one wave is refused as invalid
- A wave's merge, its waits for earlier waves, its reviews and its rests come from its log, not from its kept record
- A wave with a kept record counts as at rest for the standstill figure; a live one only when final, blocked, interrupted or standing still

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/stats/insights-comparison.ts`](insights-comparison.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-hand-overs.ts`](insights-hand-overs.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights-standstills.ts`](insights-standstills.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](insights-task-times.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/actions/actions-insights.ts`](../actions/actions-insights.ts.md)
- [`packages/agent-factory/src/stats/figures-export.ts`](figures-export.ts.md)
- [`packages/agent-factory/src/stats/insights-comparison.ts`](insights-comparison.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights-standstills.ts`](insights-standstills.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](insights-task-times.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](plan-report.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsightWave`](#interface-InsightWave) | type | ×12 | ×41 | One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key. | `packages/agent-factory/src/stats/insights.ts:44-64` |
| [`insightWaveOf`](#interface-insightWaveOf) | function | ×3 | ×3 | The wave from its kept record, else computed now from `look` (read here when the caller has none). | `packages/agent-factory/src/stats/insights.ts:184-205` |
| [`insightsOf`](#interface-insightsOf) | function | ×2 | ×2 | The `Insights` of `input`'s waves. | `packages/agent-factory/src/stats/insights.ts:80-122` |
| [`insights`](#interface-insights) | function | ×1 | ×1 | The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when… | `packages/agent-factory/src/stats/insights.ts:128-144` |
| [`isKeptWave`](#interface-isKeptWave) | function | ×1 | ×1 | Whether the wave counts over all waves: it ended and its record was kept. | `packages/agent-factory/src/stats/insights.ts:147-149` |
| [`isoTime`](#interface-isoTime) | function | ×1 | ×1 | `value` in the one format the facts' times have, so both compare as text. | `packages/agent-factory/src/stats/insights.ts:161-165` |
| [`tasksOf`](#interface-tasksOf) | function | ×1 | ×1 | The wave's tasks that left `pending`. | `packages/agent-factory/src/stats/insights.ts:231-236` |
| [`InsightsInput`](#interface-InsightsInput) | type | ×0 | ×0 | `at`: ISO, now; a live wave's wall time runs to it. `facts`: the scope's run facts; `failures`: the scope's… | `packages/agent-factory/src/stats/insights.ts:72` |
| [`PlanLanding`](#interface-PlanLanding) | type | ×0 | ×0 | A landed plan store and when it landed (ISO). | `packages/agent-factory/src/stats/insights.ts:66` |

<a id="interface-InsightWave"></a>

**`InsightWave`** · `packages/agent-factory/src/stats/insights.ts:44-64` · type · ×12 files · ×41 uses

```ts
export type InsightWave
```

One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key.

<a id="interface-insightWaveOf"></a>

**`insightWaveOf`** · `packages/agent-factory/src/stats/insights.ts:184-205` · function · ×3 files · ×3 uses

```ts
export async function insightWaveOf(file: WaveFile, look?: WaveLook): Promise<InsightWave>
```

The wave from its kept record, else computed now from `look` (read here when the caller has none).

<a id="interface-insightsOf"></a>

**`insightsOf`** · `packages/agent-factory/src/stats/insights.ts:80-122` · function · ×2 files · ×2 uses

```ts
export function insightsOf(input: InsightsInput): Insights
```

The `Insights` of `input`'s waves.

<a id="interface-insights"></a>

**`insights`** · `packages/agent-factory/src/stats/insights.ts:128-144` · function · ×1 files · ×1 uses

```ts
export async function insights({ wave, split, ...asked }: { wave?: string; split?: string } & Partial<TimeWindow>): Promise<Insights>
```

The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when
none). `from` and `to` as `machineWindow` takes them, `split` as `comparisonOf` does, never with `wave`.

<a id="interface-isKeptWave"></a>

**`isKeptWave`** · `packages/agent-factory/src/stats/insights.ts:147-149` · function · ×1 files · ×1 uses

```ts
export function isKeptWave(file: WaveFile): file is WaveFile & { fold: EndedFold }
```

Whether the wave counts over all waves: it ended and its record was kept.

<a id="interface-isoTime"></a>

**`isoTime`** · `packages/agent-factory/src/stats/insights.ts:161-165` · function · ×1 files · ×1 uses

```ts
export function isoTime(name: string, value: string): string
```

`value` in the one format the facts' times have, so both compare as text.

<a id="interface-tasksOf"></a>

**`tasksOf`** · `packages/agent-factory/src/stats/insights.ts:231-236` · function · ×1 files · ×1 uses

```ts
export function tasksOf(wave: InsightWave): WaveTasks
```

The wave's tasks that left `pending`.

<a id="interface-InsightsInput"></a>

**`InsightsInput`** · `packages/agent-factory/src/stats/insights.ts:72` · type · ×0 files · ×0 uses

```ts
export type InsightsInput
```

`at`: ISO, now; a live wave's wall time runs to it. `facts`: the scope's run facts; `failures`: the scope's
tool-failure entries, null when no log covers the scope; `window`: of the `machine` section, its samples in `facts`;
`split`: the time or release (`comparisonOf`) that divides the waves; `facts` then holds the launches of all waves.

<a id="interface-PlanLanding"></a>

**`PlanLanding`** · `packages/agent-factory/src/stats/insights.ts:66` · type · ×0 files · ×0 uses

```ts
export type PlanLanding
```

A landed plan store and when it landed (ISO).
