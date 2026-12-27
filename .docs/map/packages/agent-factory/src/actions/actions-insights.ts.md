# `packages/agent-factory/src/actions/actions-insights.ts`

Action that answers aggregated figures of the factory's waves: cost, time, outliers, failures and trends

A wave is a group of tasks built and merged together. The action answers for every ended wave at once, or for one wave, live ones included.

Consumes:
- The aggregation over the waves' kept tables and run facts

Provides:
- The insights answer and its card

Facts:
- Only a call over all waves carries the trend per landed plan and the specifications' inputs against their outcome
- The optional start and end time bound only the machine section, not the other figures
- Figures drawn from run facts are null or unknown for waves that predate them, not zero
- The split parameter compares all waves and is refused together with a wave

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/stats/insights-card.ts`](../stats/insights-card.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INSIGHTS`](#interface-INSIGHTS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-insights.ts:7-24` |

<a id="interface-INSIGHTS"></a>

**`INSIGHTS`** · `packages/agent-factory/src/actions/actions-insights.ts:7-24` · constant · ×0 files · ×0 uses

```ts
export const INSIGHTS
```
