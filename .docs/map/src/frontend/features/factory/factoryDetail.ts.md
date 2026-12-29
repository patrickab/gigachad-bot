# `src/frontend/features/factory/factoryDetail.ts`

Writes the markdown overviews that the agent windows show for orchestrators, reviewers, scouts and plans

Consumes:
- The factory's typed orchestrator, wave detail, plan and scout answers
- The factory's shared detail texts for orchestrators, reviews and a plan's stage, copied into `lib/factory-answers`

Provides:
- One markdown string per overview, read by the agent window

Facts:
- A wave counts whole in every specification it serves, so specification costs need not add up to the plan's
- An unknown cost renders as the unknown mark, never 0

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/detail-text.ts`](../../lib/factory-answers/detail-text.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPage.tsx`](AgentPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`orchestratorDetail`](#interface-orchestratorDetail) | function | ×1 | ×1 |  | `src/frontend/features/factory/factoryDetail.ts:8-10` |
| [`planDetail`](#interface-planDetail) | function | ×1 | ×1 | The plan's stage, then by specification what was asked and where it stands, then the waves serving none. A wave counts… | `src/frontend/features/factory/factoryDetail.ts:65-75` |
| [`reviewerDetail`](#interface-reviewerDetail) | function | ×1 | ×1 | A wave's task reviews by time, then the reviews of the wave itself. | `src/frontend/features/factory/factoryDetail.ts:13-18` |
| [`scoutDetail`](#interface-scoutDetail) | function | ×1 | ×1 |  | `src/frontend/features/factory/factoryDetail.ts:53-62` |

<a id="interface-orchestratorDetail"></a>

**`orchestratorDetail`** · `src/frontend/features/factory/factoryDetail.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function orchestratorDetail(orchestrator: FactoryOrchestrator): string
```

<a id="interface-planDetail"></a>

**`planDetail`** · `src/frontend/features/factory/factoryDetail.ts:65-75` · function · ×1 files · ×1 uses

```ts
export function planDetail(plan: FactoryPlan): string
```

The plan's stage, then by specification what was asked and where it stands, then the waves serving none. A wave counts whole in each specification it serves.

<a id="interface-reviewerDetail"></a>

**`reviewerDetail`** · `src/frontend/features/factory/factoryDetail.ts:13-18` · function · ×1 files · ×1 uses

```ts
export function reviewerDetail(wave: FactoryWaveDetail): string
```

A wave's task reviews by time, then the reviews of the wave itself.

<a id="interface-scoutDetail"></a>

**`scoutDetail`** · `src/frontend/features/factory/factoryDetail.ts:53-62` · function · ×1 files · ×1 uses

```ts
export function scoutDetail({ concern, questions, state, error, report }: Pick<FactoryScout, "concern" | "questions" | "state" | "error" | "report">): string
```
