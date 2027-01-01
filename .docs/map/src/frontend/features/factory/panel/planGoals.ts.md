# `src/frontend/features/factory/panel/planGoals.ts`

The goals of a plan as the tree, the plan's page and a goal's own page show them: each specification with the wave that…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Goal`](#interface-Goal) | interface | ×2 | ×10 |  | `src/frontend/features/factory/panel/planGoals.ts:7-17` |
| [`planGoals`](#interface-planGoals) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/planGoals.ts:30-47` |
| [`byLook`](#interface-byLook) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGoals.ts:49-52` |
| [`currentWaveOf`](#interface-currentWaveOf) | function | ×1 | ×1 | The newest wave that is not cancelled, else the newest: what the factory counts as the goal's current one. | `src/frontend/features/factory/panel/planGoals.ts:25-28` |
| [`isPartOfGoal`](#interface-isPartOfGoal) | constant | ×1 | ×1 | Whether `id` names the goal or a task of its waves. | `src/frontend/features/factory/panel/planGoals.ts:55-56` |

<a id="interface-Goal"></a>

**`Goal`** · `src/frontend/features/factory/panel/planGoals.ts:7-17` · interface · ×2 files · ×10 uses

```ts
export interface Goal
```

<a id="interface-planGoals"></a>

**`planGoals`** · `src/frontend/features/factory/panel/planGoals.ts:30-47` · function · ×2 files · ×2 uses

```ts
export function planGoals(card: PlanCard, work: WorkGraph, factsById: ReadonlyMap<string, NodeFacts>): Goal[]
```

<a id="interface-byLook"></a>

**`byLook`** · `src/frontend/features/factory/panel/planGoals.ts:49-52` · function · ×1 files · ×1 uses

```ts
export function byLook<Item>(items: readonly Item[], lookOf: (item: Item) => StateLook): Item[]
```

<a id="interface-currentWaveOf"></a>

**`currentWaveOf`** · `src/frontend/features/factory/panel/planGoals.ts:25-28` · function · ×1 files · ×1 uses

```ts
export function currentWaveOf(specification: SpecificationLine, nodeById: ReadonlyMap<string, WorkNode>): WorkNode | null
```

The newest wave that is not cancelled, else the newest: what the factory counts as the goal's current one.

<a id="interface-isPartOfGoal"></a>

**`isPartOfGoal`** · `src/frontend/features/factory/panel/planGoals.ts:55-56` · constant · ×1 files · ×1 uses

```ts
export const isPartOfGoal
```

Whether `id` names the goal or a task of its waves.
