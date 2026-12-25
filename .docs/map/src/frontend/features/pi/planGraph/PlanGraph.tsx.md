# `src/frontend/features/pi/planGraph/PlanGraph.tsx`

The plan graph of the factory panel: the drawing of plans, waves and tasks with a details strip for the selected card.

Joins the drawing surface with the strip that shows and changes the selected card, side by side or stacked by the width there is. It owns the selection and moves the keyboard focus between the two parts.

Consumes:
- The factory's work graph and the ids of the plans to show
- A change function that settles after the re-read and rejects with the factory's refusal
- An opener for a node's existing details, or null when it has none
- The owner's open decisions by node, and a function that renders the rows to answer them; the latter is accepted but not used yet

Provides:
- A graph view that fills its parent's box, with a hint when no plan is to be shown

Invariants:
- The set of shown plan ids must stay the same object while its content does: a new one lays the graph out again
- A plan's strip stays mounted, hidden when not selected, from the start of a change until the factory accepts one: its lock blocks a second change and its refusal is still there on return
- The map of decisions must stay the same object while its content does: a new one computes the facts of all nodes again

State:
- The selected card and the plans with an unsettled change, in component state

Facts:
- After a refusal the plan counts as unsettled until a later change of it is accepted
- Following a link in the strip replaces the strip, so the focus is moved to the new one; closing it returns the focus to the selected card

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/LazyPlanGraph.ts`](LazyPlanGraph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraph`](#interface-PlanGraph) | function | ×0 | ×0 | The plans of `shownPlanIds` with their waves and tasks. | `src/frontend/features/pi/planGraph/PlanGraph.tsx:32-86` |

<a id="interface-PlanGraph"></a>

**`PlanGraph`** · `src/frontend/features/pi/planGraph/PlanGraph.tsx:32-86` · function · ×0 files · ×0 uses

```tsx
export function PlanGraph({ work, graphNodes, shownPlanIds, changePlan, detailsOpenerOf }: PlanGraphProps): ReactElement
```

The plans of `shownPlanIds` with their waves and tasks.
