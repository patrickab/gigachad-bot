# `packages/agent-factory/src/stats/insights-card.ts`

Writes the factory's insights answer as the text card an agent reads: totals, roles and a block per section.

Consumes:
- A computed `insights` answer; it computes no figures from logs itself

Provides:
- The card of the `insights` action: comparison, totals, standout findings, standstills, per-role lines, cost, runtime, failures, machine use and discarded work

Invariants:
- An unknown figure reads as `unknown` or `?`, never as 0
- A wave's own measures show only when the card is for one wave, so the text over all waves does not grow with them

Facts:
- Long lists are cut in the text (outliers 3 per role and metric, standstills and provider errors 10, tools, steps and discarded tasks 5); the answer keeps all of them
- The runtime, parallelism and first-task parts still list each wave of the scope
- A machine section without any fact naming a machine reads as unknown: facts without a name predate the machine facts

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
| [`insightsCard`](#interface-insightsCard) | function | ×1 | ×1 | The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a… | `packages/agent-factory/src/stats/insights-card.ts:68-111` |

<a id="interface-insightsCard"></a>

**`insightsCard`** · `packages/agent-factory/src/stats/insights-card.ts:68-111` · function · ×1 files · ×1 uses

```ts
export function insightsCard(answer: Insights): FactoryCard
```

The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a line per landed plan; then a block per section.
