# `packages/agent-factory/src/stats/insights-card.ts`

The card of the `insights` answer (`insights.ts`, action `actions/actions-insights.ts`): totals and roles, then a block…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](insights-machine.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-insights.ts`](../actions/actions-insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`insightsCard`](#interface-insightsCard) | function | ×1 | ×1 | The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a… | `packages/agent-factory/src/stats/insights-card.ts:63-102` |

<a id="interface-insightsCard"></a>

**`insightsCard`** · `packages/agent-factory/src/stats/insights-card.ts:63-102` · function · ×1 files · ×1 uses

```ts
export function insightsCard(answer: Insights): FactoryCard
```

The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a line per landed plan; then a block per section.
