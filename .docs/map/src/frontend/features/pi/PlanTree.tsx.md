# `src/frontend/features/pi/PlanTree.tsx`

Draws a factory plan's card as a tree of branches, tasks and agents with their status, token use and timeline bars.

Shows how far a plan of the agent factory (background coding agents) has come and which agent did what, when and at what token use. The tree's structure, states and sums arrive ready-made; here cache read and write are added up to the cached figure and running times are measured to now. Clicking an agent opens that agent's floating window.

Consumes:
- The plan tree model (contract plan-tree-model) with statuses, time spans and token sums already computed
- The per-user setting plan_tree_view, which selects figures or timeline for every plan card at once
- The agent window host: without one around the tree, agent rows are not clickable
- The shared tree look (guides, mark slots, figure columns), also used by the Docs tab's map tree

Provides:
- The plan card's body, with slots for the caller's own title row and for content waiting on the owner
- The figures/timeline switch, which the caller places in its title row
- A title that shows a conventional commit's scope, else its type, as a small tag and the text after the prefix, whole on hover when truncated

Invariants:
- All rows share one three-column grid with fixed outer columns; the now line and the crosshair are placed by those widths, so a row with its own columns misaligns them
- Every cell names its grid column, because auto-placement would put it into another cell's column
- The time axis ends at now while the plan runs or its span is still open, else at the end of the plan's span

State:
- Which plan and branches are open is kept in the component and lost on unmount; without a user's choice, done ones are closed and all others open
- The figures/timeline choice is the user setting plan_tree_view, not component state

Facts:
- The header comment says the view is kept in localStorage; the code reads and writes it through the user settings
- A specification branch whose title opens the specification cannot be one button: only its chevron toggles it
- The full-title hover card is portalled to the body, because the tree's horizontal scroll would clip it
- An unknown figure shows as a dash; cached tokens are unknown as soon as cache read or cache write is

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/TreeGuides.tsx`](../../components/ui/TreeGuides.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/planTree.ts`](planTree.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConventionalTitle`](#interface-ConventionalTitle) | function | ×1 | ×1 | A title in a card's header like a specification's row: its conventional prefix as a tag, the rest truncated, whole on… | `src/frontend/features/pi/PlanTree.tsx:367-375` |
| [`PlanTree`](#interface-PlanTree) | function | ×1 | ×2 | One plan's tree: the plan row (the card's only title), what waits below it, its agents and branches, then its landing… | `src/frontend/features/pi/PlanTree.tsx:505-595` |
| [`TreeViewSwitch`](#interface-TreeViewSwitch) | function | ×1 | ×2 | Two icon buttons choosing the view of every plan card; the caller places it in the card's title row, after the status… | `src/frontend/features/pi/PlanTree.tsx:189-203` |
| [`TreeView`](#interface-TreeView) | type | ×0 | ×0 | Figures: the tree with its figure columns and no bars. Timeline: the bars take the figure columns' width. | `src/frontend/features/pi/PlanTree.tsx:78` |
| [`useTreeView`](#interface-useTreeView) | function | ×0 | ×0 | The one view every plan card shows: the per-user `plan_tree_view` setting. | `src/frontend/features/pi/PlanTree.tsx:80-82` |

<a id="interface-ConventionalTitle"></a>

**`ConventionalTitle`** · `src/frontend/features/pi/PlanTree.tsx:367-375` · function · ×1 files · ×1 uses

```tsx
export function ConventionalTitle({ title, className }: { title: string; className?: string })
```

A title in a card's header like a specification's row: its conventional prefix as a tag, the rest truncated, whole on hover.

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/pi/PlanTree.tsx:505-595` · function · ×1 files · ×2 uses

```tsx
export function PlanTree({ tree, planTitle, planHeader, belowPlanRow, onOpenSpecification }: {
  tree: PlanTreeModel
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

<a id="interface-TreeViewSwitch"></a>

**`TreeViewSwitch`** · `src/frontend/features/pi/PlanTree.tsx:189-203` · function · ×1 files · ×2 uses

```tsx
export function TreeViewSwitch()
```

Two icon buttons choosing the view of every plan card; the caller places it in the card's title row, after the status dot.

<a id="interface-TreeView"></a>

**`TreeView`** · `src/frontend/features/pi/PlanTree.tsx:78` · type · ×0 files · ×0 uses

```tsx
export type TreeView
```

Figures: the tree with its figure columns and no bars. Timeline: the bars take the figure columns' width.

<a id="interface-useTreeView"></a>

**`useTreeView`** · `src/frontend/features/pi/PlanTree.tsx:80-82` · function · ×0 files · ×0 uses

```tsx
export function useTreeView(): [TreeView, (view: TreeView) => void]
```

The one view every plan card shows: the per-user `plan_tree_view` setting.
