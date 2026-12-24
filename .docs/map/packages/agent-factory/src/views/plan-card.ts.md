# `packages/agent-factory/src/views/plan-card.ts`

Builds the short card that tells the supervisor a plan has landed on its target branch.

It names the landing commit, the plan's cost and time, and only counts of deviations, decisions and open points, pointing to the plan report for the details. A plan can land more than once, so the counts cover just the waves of this landing and the notice stays short.

Consumes:
- The landing's scope: which waves it covers first and how many owner notes are new
- The plan report's per-wave facts (runs, time window, deviations, decisions) and the plan's open points
- Git, for the subject of the landing commit

Provides:
- The landing card for the supervisor, without any wave tag or id

Invariants:
- Refused for a plan that has not landed, `not_found` for a store without a plan

Facts:
- The cost covers all waves of this plan store and the plan's own agents there, the time runs from the first start to the last end of those waves without the plan's own agents, while the counts cover only this landing's waves
- Decisions are counted distinct across the covered waves
- The owner notes row holds the file's real path

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/owner-notes.ts`](../plan/owner-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`planCard`](#interface-planCard) | function | ×1 | ×1 | The plan's landing card for the supervisor; no wave tag or id. | `packages/agent-factory/src/views/plan-card.ts:22-54` |

<a id="interface-planCard"></a>

**`planCard`** · `packages/agent-factory/src/views/plan-card.ts:22-54` · function · ×1 files · ×1 uses

```ts
export async function planCard(store: string, scope: LandingScope): Promise<FactoryCard>
```

The plan's landing card for the supervisor; no wave tag or id.
