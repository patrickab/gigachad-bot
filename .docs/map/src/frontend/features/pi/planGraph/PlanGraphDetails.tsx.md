# `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`

The content of the plan graph's details panel: what a selected plan, wave or task does, needs and allows.

Cards of the plan graph cut their text and show links only as lines; this gives the owner everything about one of them in full, the most pressing first: state and reason, open decisions, what holds it up inside, progress, figures, links, and its agents. For a plan it also offers the changes the factory allows at that moment. The box around it, with closing and focus, is the shared panel mounted by the plan graph.

Consumes:
- The node's `actions`, which alone decide what is offered
- The facts, links, link candidates, blockers and state words of the graph's model
- A function that runs a change and tells whether it was accepted, and where the plan's changes stand
- The rows that answer the owner's decisions, rendered by the caller
- The window host for agents; without one the agents are not listed

Provides:
- Approval, withdrawal and links of a plan as changes for the caller to run
- Navigation to linked nodes, running parts and causes of a hold-up, also when their card is not drawn
- An agent's window from its row

Invariants:
- The selected and each linked node are named by the model's rule for a node's state, never by the bare state, else panel and card disagree
- The links shown come from the work graph, never from a local copy, so a refused change has nothing to undo
- A change of links sends the plan's whole list, built from its stored links
- An unknown figure reads as unknown, never as 0; an ended node without a known end has an unknown run time
- Agents at work whose role the graph leaves out are counted as of unknown job

State:
- Which long lists are shown whole, in component state, lost with the selection

Facts:
- The answer field of a decision blurs itself on Escape and stops the event; the panel takes the focus a frame later, else the next Escape would not reach it
- The decision rows are made for a denser list: their buttons and fields get the size of a press target from here
- A stuck node that only waits behind others reads as waiting and links to the blocked nodes at the start of that chain, not to those between; without facts it reads as blocked
- A link to a deleted plan is missing from the work graph and so has no row; sending the shown links again drops it, which a stuck plan with editable links offers as a button
- A decision that is the plan's approval gets no row: the panel's Approve button answers it
- Escape closes the plan picker, then the new link; only the next one reaches the panel
- The rows of agents leave out the token counts, which would take the room of the name
- An action this version does not know is only named as text

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/pi/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](../FactorySidebar.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanChanges`](#interface-PlanChanges) | interface | ×2 | ×3 |  | `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:24` |
| [`PlanGraphDetails`](#interface-PlanGraphDetails) | function | ×1 | ×1 | The selected node's strip. | `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:48-134` |

<a id="interface-PlanChanges"></a>

**`PlanChanges`** · `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:24` · interface · ×2 files · ×3 uses

```tsx
export interface PlanChanges
```

<a id="interface-PlanGraphDetails"></a>

**`PlanGraphDetails`** · `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:48-134` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphDetails({ work, node, figures, onSelect, onClose, changePlan, openDetails }: PlanGraphDetailsProps): ReactElement
```

The selected node's strip.
