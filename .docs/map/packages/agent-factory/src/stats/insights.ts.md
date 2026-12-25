# `packages/agent-factory/src/stats/insights.ts`

Builds the factory's statistics answer: cost, time, tokens and outliers per role, task and plan.

It covers either every finished wave with a kept record (one batch of tasks each) or a single wave, which may still run. A thin reading part gathers records, facts and failure logs; a pure core turns them into the answer and hands the special sections to the neighbouring files.

Consumes:
- Kept records of finished waves; a wave without one is computed now from its live state
- The run facts, read once per answer, and the tool-failure logs of the plans in scope
- Plan states, for when a plan landed

Provides:
- The versioned `insights` answer, with values in dollars and milliseconds, unrounded
- A core free of file access that also builds the answer's sample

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
- [`packages/agent-factory/src/stats/insights-errors.ts`](insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](insights-task-times.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-insights.ts`](../actions/actions-insights.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](insights-task-times.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](plan-report.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsightWave`](#interface-InsightWave) | type | ×8 | ×28 | One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key. | `packages/agent-factory/src/stats/insights.ts:40-51` |
| [`insightsOf`](#interface-insightsOf) | function | ×2 | ×2 | The `Insights` of `input`'s waves. | `packages/agent-factory/src/stats/insights.ts:66-102` |
| [`insightWaveOf`](#interface-insightWaveOf) | function | ×1 | ×1 | The wave from its kept record, else computed now from `look` (read here when the caller has none). | `packages/agent-factory/src/stats/insights.ts:158-162` |
| [`insights`](#interface-insights) | function | ×1 | ×1 | The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when… | `packages/agent-factory/src/stats/insights.ts:108-123` |
| [`InsightsInput`](#interface-InsightsInput) | type | ×0 | ×0 | `at`: ISO, now; a live wave's wall time runs to it. `facts`: the scope's run facts; `failures`: the scope's… | `packages/agent-factory/src/stats/insights.ts:58` |
| [`PlanLanding`](#interface-PlanLanding) | type | ×0 | ×0 | A landed plan store and when it landed (ISO). | `packages/agent-factory/src/stats/insights.ts:53` |

<a id="interface-InsightWave"></a>

**`InsightWave`** · `packages/agent-factory/src/stats/insights.ts:40-51` · type · ×8 files · ×28 uses

```ts
export type InsightWave
```

One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key.

<a id="interface-insightsOf"></a>

**`insightsOf`** · `packages/agent-factory/src/stats/insights.ts:66-102` · function · ×2 files · ×2 uses

```ts
export function insightsOf(input: InsightsInput): Insights
```

The `Insights` of `input`'s waves.

<a id="interface-insightWaveOf"></a>

**`insightWaveOf`** · `packages/agent-factory/src/stats/insights.ts:158-162` · function · ×1 files · ×1 uses

```ts
export async function insightWaveOf(fold: WaveFold, look?: WaveLook): Promise<InsightWave>
```

The wave from its kept record, else computed now from `look` (read here when the caller has none).

<a id="interface-insights"></a>

**`insights`** · `packages/agent-factory/src/stats/insights.ts:108-123` · function · ×1 files · ×1 uses

```ts
export async function insights({ wave, ...asked }: { wave?: string } & Partial<TimeWindow>): Promise<Insights>
```

The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when
none). `from` and `to` as `machineWindow` takes them.

<a id="interface-InsightsInput"></a>

**`InsightsInput`** · `packages/agent-factory/src/stats/insights.ts:58` · type · ×0 files · ×0 uses

```ts
export type InsightsInput
```

`at`: ISO, now; a live wave's wall time runs to it. `facts`: the scope's run facts; `failures`: the scope's
tool-failure entries, null when no log covers the scope; `window`: of the `machine` section, its samples in `facts`.

<a id="interface-PlanLanding"></a>

**`PlanLanding`** · `packages/agent-factory/src/stats/insights.ts:53` · type · ×0 files · ×0 uses

```ts
export type PlanLanding
```

A landed plan store and when it landed (ISO).
