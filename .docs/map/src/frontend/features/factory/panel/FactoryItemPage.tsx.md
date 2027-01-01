# `src/frontend/features/factory/panel/FactoryItemPage.tsx`

Page of one plan, idea, wave or task of the factory: its document and state, or its plan's tree or graph

Consumes:
- The repository's brainstorm (plans, ideas and their work graph), kept current only while shown
- An entry id with its document tab and view, all held by the caller

Provides:
- Reading and acting on a plan's or idea's document, and answering the node's open decisions
- Tree, Graph and Details views of a plan, and opening the entry's coder or orchestrator agent

Invariants:
- The details view is hidden rather than unmounted, so a half-typed answer outlasts a look at the graph

State:
- The expanded decision and refused card actions in component state; tree or graph is remembered per device

Facts:
- Tree and Graph exist only for entries that belong to a plan and only in the `work` view
- The graph has no specifications and shows one as its latest wave; the tree has no waves and shows one as its specification
- An entry that is neither a document nor a work node reads as gone

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/NodeDetails.tsx`](NodeDetails.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/cardRuns.ts`](cardRuns.ts.md)
- [`src/frontend/features/factory/panel/planGoals.ts`](planGoals.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../../pi/factory/ThreadItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryItemPage`](#interface-FactoryItemPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryItemPage.tsx:28-91` |

<a id="interface-FactoryItemPage"></a>

**`FactoryItemPage`** · `src/frontend/features/factory/panel/FactoryItemPage.tsx:28-91` · function · ×1 files · ×1 uses

```tsx
export function FactoryItemPage({ brainstormRef, origin, itemId, isShown, discussion, onOpenItem }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, goal, wave or task. */
  itemId: string
  isShown: boolean
  discussion: PlanDiscussion | null
  onOpenItem: (id: string, title: string) => void
})
```
