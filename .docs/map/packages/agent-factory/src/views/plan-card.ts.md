# `packages/agent-factory/src/views/plan-card.ts`

The plan's landing card for the supervisor (`planCard`): landing commit, the plan's cost and time, and for the waves…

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
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`planCard`](#interface-planCard) | function | ×1 | ×1 | The plan's landing card for the supervisor; no wave tag or id. | `packages/agent-factory/src/views/plan-card.ts:23-56` |

<a id="interface-planCard"></a>

**`planCard`** · `packages/agent-factory/src/views/plan-card.ts:23-56` · function · ×1 files · ×1 uses

```ts
export async function planCard(store: string, scope: LandingScope): Promise<FactoryCard>
```

The plan's landing card for the supervisor; no wave tag or id.
