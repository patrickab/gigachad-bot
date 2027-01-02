# `src/frontend/features/factory/panel/PlanTree.tsx`

Draws the tree of a plan card: its header, branches, tasks and agents with figures or a timeline

Consumes:
- The tree model of `planTree.ts`
- The user setting `plan_tree_view`, shared by every card
- The agent window host, to open an agent's row

Provides:
- The plan card's tree with collapsible plan and branches; a finished one is closed at first, unless a focus is given (plan) or lies in it (branch)
- A header drawn from the caller's card head data, or a plain title without it; an editor passed by the caller takes its place

Invariants:
- `unloadedPart` loads the plan by being mounted, so it is mounted only while the plan is open

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/TreeGuides.tsx`](../../../components/ui/TreeGuides.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/planGoals.ts`](planGoals.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](planGraph/StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](FactoryTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeWork`](#interface-TreeWork) | interface | ×4 | ×10 | What the rows read of the repository's work. | `src/frontend/features/factory/panel/PlanTree.tsx:20-24` |
| [`PlanTree`](#interface-PlanTree) | function | ×1 | ×1 | `unloadedPart` stands in for the goals of an ended plan until they are read. | `src/frontend/features/factory/panel/PlanTree.tsx:203-255` |

<a id="interface-TreeWork"></a>

**`TreeWork`** · `src/frontend/features/factory/panel/PlanTree.tsx:20-24` · interface · ×4 files · ×10 uses

```tsx
export interface TreeWork
```

What the rows read of the repository's work.

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/factory/panel/PlanTree.tsx:203-255` · function · ×1 files · ×1 uses

```tsx
export function PlanTree({ node, look, goals, title, chevron, unloadedPart, treeWork, selectedId, onOpenItem }: SharedRowProps & {
  /** The plan's; null while nothing worked on it. */
  node: WorkNode | null
  look: StateLook
  goals: readonly Goal[]
  title: string
  /** Closes the tree. */
  chevron: ReactNode
  unloadedPart?: ReactNode
})
```

`unloadedPart` stands in for the goals of an ended plan until they are read.
