# `src/frontend/features/pi/planGraph/PlanGraph.tsx`

The plan graph of the factory panel: the drawing of plans, waves and tasks with a details panel for the selected card.

Joins the drawing surface with the shared details panel of the app's diagrams, which lies beside the drawing or below it by the width there is. It owns the selection and runs the owner's changes of a plan, so that these outlive a change of the selection.

Consumes:
- The factory's work graph and the ids of the plans to show
- A change function that settles after the re-read and rejects with the factory's refusal
- An opener for a node's existing details, or null when it has none
- The owner's open decisions by node, and a function that renders the rows to answer them

Provides:
- A graph view that fills its parent's box, with a hint when no plan is to be shown
- One change per plan at a time, whichever card is selected meanwhile

Invariants:
- The set of shown plan ids must stay the same object while its content does: a new one lays the graph out again
- The map of decisions must stay the same object while its content does: a new one computes the facts of all nodes again

State:
- The selected card, in component state
- Per plan: whether a change runs, the last refusal and the new link typed so far, in component state

Facts:
- A refusal stays with its plan until the next change of that plan starts
- Before a change the focus moves from the pressed button to the details: the button gets disabled and would take the focus, and Escape with it, out of the panel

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
