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

- [`src/frontend/components/ui/ListRow.tsx`](../../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/TreeGuides.tsx`](../../../components/ui/TreeGuides.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/planTree.ts`](planTree.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../pi/session-page/Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../pi/session-page/SessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConventionalTitle`](#interface-ConventionalTitle) | function | ×3 | ×3 | A conventional commit title with its scope, else its type, as a tag. | `src/frontend/features/factory/panel/PlanTree.tsx:343-351` |
| [`PlanTree`](#interface-PlanTree) | function | ×2 | ×3 |  | `src/frontend/features/factory/panel/PlanTree.tsx:446-544` |
| [`SlimTreeContext`](#interface-SlimTreeContext) | constant | ×1 | ×2 | Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways. | `src/frontend/features/factory/panel/PlanTree.tsx:52` |
| [`useTreeViewAction`](#interface-useTreeViewAction) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/PlanTree.tsx:156-162` |

<a id="interface-ConventionalTitle"></a>

**`ConventionalTitle`** · `src/frontend/features/factory/panel/PlanTree.tsx:343-351` · function · ×3 files · ×3 uses

```tsx
export function ConventionalTitle({ title, className }: { title: string; className?: string })
```

A conventional commit title with its scope, else its type, as a tag.

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/factory/panel/PlanTree.tsx:446-544` · function · ×2 files · ×3 uses

```tsx
export function PlanTree({ tree, unloadedPart, planTitle, planHeader, planHeaderEditor, focusId, belowPlanRow, onOpenSpecification }: {
  tree: PlanTreeModel
  // Mounted only while the plan is open
  unloadedPart?: ReactNode
  planTitle: string
  /** Without it the plan row is the plain title with the view switch. */
  planHeader?: Omit<ListRowProps, "className">
  planHeaderEditor?: ReactNode
  /** The plan, or the specification, wave or task of it, the tree opens for and scrolls to. */
  focusId?: string
  belowPlanRow?: ReactNode
  onOpenSpecification?: (specification: BrainstormSpecification) => void
})
```

<a id="interface-SlimTreeContext"></a>

**`SlimTreeContext`** · `src/frontend/features/factory/panel/PlanTree.tsx:52` · constant · ×1 files · ×2 uses

```tsx
export const SlimTreeContext
```

Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways.

<a id="interface-useTreeViewAction"></a>

**`useTreeViewAction`** · `src/frontend/features/factory/panel/PlanTree.tsx:156-162` · function · ×1 files · ×2 uses

```tsx
export function useTreeViewAction(): RowAction | null
```
