# `src/frontend/features/pi/PlanTree.tsx`

A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/planTree.ts`](planTree.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanTree`](#interface-PlanTree) | function | ×1 | ×1 | One plan's tree: the plan row (the card's only title), what waits below it, its agents and branches, then its landing… | `src/frontend/features/pi/PlanTree.tsx:435-522` |

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/pi/PlanTree.tsx:435-522` · function · ×1 files · ×1 uses

```tsx
export function PlanTree({ tree, planTitle, planHeader, belowPlanRow, onOpenSpecification }: {
  tree: PlanTreeModel
  planTitle: string
  /** Replaces the plan row's status mark and plain title: the caller's title row with its controls (rename, delete,
   * approval), starting with its status dot in a 12 px box (`PLAN_TEXT_PX`). */
  planHeader?: ReactNode
  /** Shown under the plan row, outside it: the card's refusal and the open questions waiting on the owner. */
  belowPlanRow?: ReactNode
  /** Makes a specification branch's title open that specification; minors branches stay inert. */
  onOpenSpecification?: (specification: BrainstormSpecification) => void
})
```

One plan's tree: the plan row (the card's only title), what waits below it, its agents and branches, then its landing commit.
