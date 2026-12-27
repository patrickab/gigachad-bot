# `src/frontend/features/factory/panel/PlanTree.tsx`

A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ListRow.tsx`](../../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../../components/ui/PillPopover.tsx.md)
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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConventionalTitle`](#interface-ConventionalTitle) | function | ×1 | ×1 | A title in a card's header like a specification's row: its conventional prefix as a tag, the rest truncated, whole on… | `src/frontend/features/factory/panel/PlanTree.tsx:379-387` |
| [`PlanTree`](#interface-PlanTree) | function | ×1 | ×2 | One plan's tree: the plan row (the card's only title), what waits below it, its agents and branches, then its landing… | `src/frontend/features/factory/panel/PlanTree.tsx:517-610` |
| [`useTreeViewAction`](#interface-useTreeViewAction) | function | ×1 | ×2 | Switches the view of every plan card, as an action of a card's head. | `src/frontend/features/factory/panel/PlanTree.tsx:193-198` |
| [`TreeView`](#interface-TreeView) | type | ×0 | ×0 | Figures: the tree with its figure columns and no bars. Timeline: the bars take the figure columns' width. | `src/frontend/features/factory/panel/PlanTree.tsx:80` |
| [`TreeViewSwitch`](#interface-TreeViewSwitch) | function | ×0 | ×0 | Two icon buttons choosing the view of every plan card; the caller places it in the card's title row, after the status… | `src/frontend/features/factory/panel/PlanTree.tsx:201-215` |
| [`useTreeView`](#interface-useTreeView) | function | ×0 | ×0 | The one view every plan card shows: the per-user `plan_tree_view` setting. | `src/frontend/features/factory/panel/PlanTree.tsx:82-84` |

<a id="interface-ConventionalTitle"></a>

**`ConventionalTitle`** · `src/frontend/features/factory/panel/PlanTree.tsx:379-387` · function · ×1 files · ×1 uses

```tsx
export function ConventionalTitle({ title, className }: { title: string; className?: string })
```

A title in a card's header like a specification's row: its conventional prefix as a tag, the rest truncated, whole on hover.

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/factory/panel/PlanTree.tsx:517-610` · function · ×1 files · ×2 uses

```tsx
export function PlanTree({ tree, unloadedPart, planTitle, planHeader, belowPlanRow, onOpenSpecification }: {
  tree: PlanTreeModel
  /** What the open plan shows in place of the agents and branches `tree` does not hold yet; mounted only while the plan is open. */
  unloadedPart?: ReactNode
  planTitle: string
  /** Replaces the plan row's status mark and plain title: the caller's title row with its controls (rename,
   * delete), starting with its status dot in a 12 px box (`PLAN_TEXT_PX`). */
  planHeader?: ReactNode
  /** Shown under the plan row, outside it: an unstarted plan's approval controls, the card's refusal and the open questions waiting on the owner. */
  belowPlanRow?: ReactNode
  /** Makes a specification branch's title open that specification; minors branches stay inert. */
  onOpenSpecification?: (specification: BrainstormSpecification) => void
})
```

One plan's tree: the plan row (the card's only title), what waits below it, its agents and branches, then its landing commit.

<a id="interface-useTreeViewAction"></a>

**`useTreeViewAction`** · `src/frontend/features/factory/panel/PlanTree.tsx:193-198` · function · ×1 files · ×2 uses

```tsx
export function useTreeViewAction(): RowAction
```

Switches the view of every plan card, as an action of a card's head.

<a id="interface-TreeView"></a>

**`TreeView`** · `src/frontend/features/factory/panel/PlanTree.tsx:80` · type · ×0 files · ×0 uses

```tsx
export type TreeView
```

Figures: the tree with its figure columns and no bars. Timeline: the bars take the figure columns' width.

<a id="interface-TreeViewSwitch"></a>

**`TreeViewSwitch`** · `src/frontend/features/factory/panel/PlanTree.tsx:201-215` · function · ×0 files · ×0 uses

```tsx
export function TreeViewSwitch()
```

Two icon buttons choosing the view of every plan card; the caller places it in the card's title row, after the status dot.

<a id="interface-useTreeView"></a>

**`useTreeView`** · `src/frontend/features/factory/panel/PlanTree.tsx:82-84` · function · ×0 files · ×0 uses

```tsx
export function useTreeView(): [TreeView, (view: TreeView) => void]
```

The one view every plan card shows: the per-user `plan_tree_view` setting.
