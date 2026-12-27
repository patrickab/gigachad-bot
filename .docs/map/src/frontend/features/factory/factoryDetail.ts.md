# `src/frontend/features/factory/factoryDetail.ts`

Writes the markdown overviews that the agent windows show for orchestrators, reviewers, scouts and plans

Consumes:
- The factory's typed orchestrator, wave detail and plan answers
- The factory's shared detail texts for orchestrators and reviews, copied into `lib/factory-answers`
- A scout shape written by hand, as `scouts.get` is not in the copied answer types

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

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryScout`](#interface-FactoryScout) | interface | ×1 | ×1 | The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types. | `src/frontend/features/factory/factoryDetail.ts:13-22` |
| [`orchestratorDetail`](#interface-orchestratorDetail) | function | ×1 | ×1 | An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked… | `src/frontend/features/factory/factoryDetail.ts:25-27` |
| [`planDetail`](#interface-planDetail) | function | ×1 | ×1 | The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification. | `src/frontend/features/factory/factoryDetail.ts:90-100` |
| [`reviewerDetail`](#interface-reviewerDetail) | function | ×1 | ×1 | A wave's reviewer: its task reviews by time, then its wave reviews. | `src/frontend/features/factory/factoryDetail.ts:30-35` |
| [`scoutDetail`](#interface-scoutDetail) | function | ×1 | ×1 | A scout: its state, concern and questions, then its report once written. | `src/frontend/features/factory/factoryDetail.ts:71-80` |

<a id="interface-FactoryScout"></a>

**`FactoryScout`** · `src/frontend/features/factory/factoryDetail.ts:13-22` · interface · ×1 files · ×1 uses

```ts
export interface FactoryScout
```

The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types.

<a id="interface-orchestratorDetail"></a>

**`orchestratorDetail`** · `src/frontend/features/factory/factoryDetail.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function orchestratorDetail(orchestrator: FactoryOrchestrator): string
```

An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked with its answers.

<a id="interface-planDetail"></a>

**`planDetail`** · `src/frontend/features/factory/factoryDetail.ts:90-100` · function · ×1 files · ×1 uses

```ts
export function planDetail(plan: FactoryPlan): string
```

The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification.

<a id="interface-reviewerDetail"></a>

**`reviewerDetail`** · `src/frontend/features/factory/factoryDetail.ts:30-35` · function · ×1 files · ×1 uses

```ts
export function reviewerDetail(wave: FactoryWaveDetail): string
```

A wave's reviewer: its task reviews by time, then its wave reviews.

<a id="interface-scoutDetail"></a>

**`scoutDetail`** · `src/frontend/features/factory/factoryDetail.ts:71-80` · function · ×1 files · ×1 uses

```ts
export function scoutDetail({ concern, questions, state, error, report }: FactoryScout): string
```

A scout: its state, concern and questions, then its report once written.
