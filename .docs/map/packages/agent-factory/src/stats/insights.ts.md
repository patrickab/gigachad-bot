# `packages/agent-factory/src/stats/insights.ts`

The `insights` answer (contract insights-answer): what the waves' tables hold, aggregated per role, per task and per…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](insights-specs.ts.md)
- [`packages/agent-factory/src/stats/tool-failures.ts`](tool-failures.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-insights.ts`](../actions/actions-insights.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](insights-specs.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsightWave`](#interface-InsightWave) | type | ×5 | ×19 | One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key. | `packages/agent-factory/src/stats/insights.ts:34-45` |
| [`insights`](#interface-insights) | function | ×1 | ×1 | The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when… | `packages/agent-factory/src/stats/insights.ts:94-105` |
| [`insightsOf`](#interface-insightsOf) | function | ×1 | ×1 | The `Insights` of `input`'s waves. | `packages/agent-factory/src/stats/insights.ts:60-91` |
| [`InsightsInput`](#interface-InsightsInput) | type | ×0 | ×0 | `at`: ISO, now; a live wave's wall time runs to it. `facts`: the scope's run facts; `failures`: the scope's… | `packages/agent-factory/src/stats/insights.ts:52` |
| [`PlanLanding`](#interface-PlanLanding) | type | ×0 | ×0 | A landed plan store and when it landed (ISO). | `packages/agent-factory/src/stats/insights.ts:47` |

<a id="interface-InsightWave"></a>

**`InsightWave`** · `packages/agent-factory/src/stats/insights.ts:34-45` · type · ×5 files · ×19 uses

```ts
export type InsightWave
```

One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key.

<a id="interface-insights"></a>

**`insights`** · `packages/agent-factory/src/stats/insights.ts:94-105` · function · ×1 files · ×1 uses

```ts
export async function insights(wave?: string): Promise<Insights>
```

The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when none).

<a id="interface-insightsOf"></a>

**`insightsOf`** · `packages/agent-factory/src/stats/insights.ts:60-91` · function · ×1 files · ×1 uses

```ts
export function insightsOf(input: InsightsInput): Insights
```

The `Insights` of `input`'s waves.

<a id="interface-InsightsInput"></a>

**`InsightsInput`** · `packages/agent-factory/src/stats/insights.ts:52` · type · ×0 files · ×0 uses

```ts
export type InsightsInput
```

`at`: ISO, now; a live wave's wall time runs to it. `facts`: the scope's run facts; `failures`: the scope's
tool-failure entries, null when no log covers the scope.

<a id="interface-PlanLanding"></a>

**`PlanLanding`** · `packages/agent-factory/src/stats/insights.ts:47` · type · ×0 files · ×0 uses

```ts
export type PlanLanding
```

A landed plan store and when it landed (ISO).
