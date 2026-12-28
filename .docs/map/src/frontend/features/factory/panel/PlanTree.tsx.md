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
- [`src/frontend/components/ui/PillPopover.tsx`](../../../components/ui/PillPopover.tsx.md)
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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanTree`](#interface-PlanTree) | function | ×2 | ×3 | One plan's tree: the plan row (the card's only title), what waits below it, its agents and branches, then its landing… | `src/frontend/features/factory/panel/PlanTree.tsx:530-638` |
| [`ConventionalTitle`](#interface-ConventionalTitle) | function | ×1 | ×1 | A title in a card's header like a specification's row: its conventional prefix as a tag, the rest truncated, whole on… | `src/frontend/features/factory/panel/PlanTree.tsx:391-399` |
| [`SlimTreeContext`](#interface-SlimTreeContext) | constant | ×1 | ×2 | Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways. | `src/frontend/features/factory/panel/PlanTree.tsx:87` |
| [`useTreeViewAction`](#interface-useTreeViewAction) | function | ×1 | ×2 | Switches the view of every plan card, as an action of a card's head. | `src/frontend/features/factory/panel/PlanTree.tsx:202-208` |
| [`TreeView`](#interface-TreeView) | type | ×0 | ×0 | Figures: the tree with its figure columns and no bars. Timeline: the bars take the figure columns' width. | `src/frontend/features/factory/panel/PlanTree.tsx:81` |
| [`TreeViewSwitch`](#interface-TreeViewSwitch) | function | ×0 | ×0 | Two icon buttons choosing the view of every plan card; the caller places it in the card's title row, after the status… | `src/frontend/features/factory/panel/PlanTree.tsx:211-225` |
| [`useTreeView`](#interface-useTreeView) | function | ×0 | ×0 | The one view every plan card shows: the per-user `plan_tree_view` setting. | `src/frontend/features/factory/panel/PlanTree.tsx:83-85` |

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/factory/panel/PlanTree.tsx:530-638` · function · ×2 files · ×3 uses

```tsx
export function PlanTree({ tree, unloadedPart, planTitle, planHeader, focusId, belowPlanRow, onOpenSpecification }: {
  tree: PlanTreeModel
  /** What the open plan shows in place of the agents and branches `tree` does not hold yet; mounted only while the plan is open. */
  unloadedPart?: ReactNode
  planTitle: string
  /** Replaces the plan row's status mark and plain title: the caller's title row with its controls (rename,
   * delete), starting with its status dot in a 12 px box (`PLAN_TEXT_PX`). */
  planHeader?: ReactNode
  /** The plan, or the specification, wave or task of it, the tree opens for and scrolls to. */
  focusId?: string
  /** Shown under the plan row, outside it: an unstarted plan's approval controls, the card's refusal and the open questions waiting on the owner. */
  belowPlanRow?: ReactNode
  /** Makes a specification branch's title open that specification; minors branches stay inert. */
  onOpenSpecification?: (specification: BrainstormSpecification) => void
})
```

One plan's tree: the plan row (the card's only title), what waits below it, its agents and branches, then its landing commit.

<a id="interface-ConventionalTitle"></a>

**`ConventionalTitle`** · `src/frontend/features/factory/panel/PlanTree.tsx:391-399` · function · ×1 files · ×1 uses

```tsx
export function ConventionalTitle({ title, className }: { title: string; className?: string })
```

A title in a card's header like a specification's row: its conventional prefix as a tag, the rest truncated, whole on hover.

<a id="interface-SlimTreeContext"></a>

**`SlimTreeContext`** · `src/frontend/features/factory/panel/PlanTree.tsx:87` · constant · ×1 files · ×2 uses

```tsx
export const SlimTreeContext
```

Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways.

<a id="interface-useTreeViewAction"></a>

**`useTreeViewAction`** · `src/frontend/features/factory/panel/PlanTree.tsx:202-208` · function · ×1 files · ×2 uses

```tsx
export function useTreeViewAction(): RowAction | null
```

Switches the view of every plan card, as an action of a card's head.

<a id="interface-TreeView"></a>

**`TreeView`** · `src/frontend/features/factory/panel/PlanTree.tsx:81` · type · ×0 files · ×0 uses

```tsx
export type TreeView
```

Figures: the tree with its figure columns and no bars. Timeline: the bars take the figure columns' width.

<a id="interface-TreeViewSwitch"></a>

**`TreeViewSwitch`** · `src/frontend/features/factory/panel/PlanTree.tsx:211-225` · function · ×0 files · ×0 uses

```tsx
export function TreeViewSwitch()
```

Two icon buttons choosing the view of every plan card; the caller places it in the card's title row, after the status dot.

<a id="interface-useTreeView"></a>

**`useTreeView`** · `src/frontend/features/factory/panel/PlanTree.tsx:83-85` · function · ×0 files · ×0 uses

```tsx
export function useTreeView(): [TreeView, (view: TreeView) => void]
```

The one view every plan card shows: the per-user `plan_tree_view` setting.
