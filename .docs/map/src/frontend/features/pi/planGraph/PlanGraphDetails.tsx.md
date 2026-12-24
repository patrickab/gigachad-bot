# `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`

The details strip of the plan graph's selected card: full text, links both ways, and the changes allowed on a plan.

Cards cut their text and show links only as lines; the strip gives both in full. For a plan the owner can approve it, withdraw the approval, or add and remove the plans it waits for, as far as the factory allows it at that moment.

Consumes:
- The node's `actions`, which alone decide what is offered
- A change function that rejects with the factory's refusal, shown as given
- Links, link candidates and state words from the graph's model

Provides:
- Changes of a plan's approval or links, one at a time per mounted strip
- Navigation to a linked node, and to the node's existing details when it has some

Invariants:
- The links shown come from the work graph, never from a local copy, so a refused change has nothing to undo
- A change of links sends the plan's whole list, built from its stored links

State:
- The running change, the last refusal and the plan picked for a new link, in component state; they are lost when the strip unmounts

Facts:
- A link to a deleted plan is missing from the work graph and so has no row; sending the shown links again drops it, which a stuck plan with editable links offers as a button
- Before a change the focus moves from the pressed button to the strip: the button gets disabled and would take the focus, and Escape with it, out of the strip
- Escape closes the innermost open part: the plan picker, then the new link, then the strip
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
