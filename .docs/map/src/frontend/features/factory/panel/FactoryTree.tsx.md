# `src/frontend/features/factory/panel/FactoryTree.tsx`

The rows of the factory's tree: a plan with the tree of its work below it, an idea and a fast-lane task. Each says its…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ListRow.tsx`](../../../components/ui/ListRow.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/planGoals.ts`](planGoals.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](planGraph/StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FastLaneRow`](#interface-FastLaneRow) | function | ×1 | ×1 | A fast-lane task opens its agent. Its question is the supervisor's, so it never waits for the owner. | `src/frontend/features/factory/panel/FactoryTree.tsx:128-139` |
| [`IdeaRow`](#interface-IdeaRow) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryTree.tsx:112-125` |
| [`NodeRow`](#interface-NodeRow) | function | ×1 | ×2 | A goal, by its wave, or a task. `node` is null while nothing works on it. | `src/frontend/features/factory/panel/FactoryTree.tsx:53-61` |
| [`PlanRow`](#interface-PlanRow) | function | ×1 | ×1 | `isOpenAtFirst`: its work shows without a press. `landedMs`: when it landed, null while it did not or that is unknown. | `src/frontend/features/factory/panel/FactoryTree.tsx:70-110` |

<a id="interface-FastLaneRow"></a>

**`FastLaneRow`** · `src/frontend/features/factory/panel/FactoryTree.tsx:128-139` · function · ×1 files · ×1 uses

```tsx
export function FastLaneRow({ card, selectedId, nowMs }: { card: FastLaneCard; selectedId: string | null; nowMs: number })
```

A fast-lane task opens its agent. Its question is the supervisor's, so it never waits for the owner.

<a id="interface-IdeaRow"></a>

**`IdeaRow`** · `src/frontend/features/factory/panel/FactoryTree.tsx:112-125` · function · ×1 files · ×1 uses

```tsx
export function IdeaRow({ card, selectedId, refusal, onDismissRefusal, actions }: CardRowProps & { card: IdeaCard })
```

<a id="interface-NodeRow"></a>

**`NodeRow`** · `src/frontend/features/factory/panel/FactoryTree.tsx:53-61` · function · ×1 files · ×2 uses

```tsx
export function NodeRow({ title, node, look, isShown = false, treeWork, onOpen }: {
  title: string; node: WorkNode | null; look: StateLook; isShown?: boolean; treeWork: TreeWork; onOpen: () => void
})
```

A goal, by its wave, or a task. `node` is null while nothing works on it.

<a id="interface-PlanRow"></a>

**`PlanRow`** · `src/frontend/features/factory/panel/FactoryTree.tsx:70-110` · function · ×1 files · ×1 uses

```tsx
export function PlanRow({ card, treeWork, isOpenAtFirst, landedMs, nowMs, selectedId, refusal, onDismissRefusal, actions }: CardRowProps & {
  card: PlanCard; treeWork: TreeWork; isOpenAtFirst: boolean; landedMs: number | null; nowMs: number
})
```

`isOpenAtFirst`: its work shows without a press. `landedMs`: when it landed, null while it did not or that is unknown.
