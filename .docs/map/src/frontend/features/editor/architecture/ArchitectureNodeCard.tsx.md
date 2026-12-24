# `src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`

One element card of the architecture diagram: title, kind and description, edited in place, resized and connected.

An element is a card with its title first, its kind below it and its description as bullets; an element with children is a frame with a header strip. The frame's look comes from the shared diagram card.

Consumes:
- Its node's data, which carries the change and remove callbacks of the surface
- React Flow's class names for handles and resize controls, which the card's stylesheet turns into dots with larger hit areas

Provides:
- Title, bullet, kind and size edits as patches; a resize reports its position relative to the parent node
- Connection handles on all four sides, usable even while invisible, for pen and touch

Invariants:
- The card itself must not clip, because the kind list opens past its edge; the title and the body cut themselves
- The text ignores the pointer until the card is selected or holds focus, so a first click selects it; the keyboard still reaches the text

Facts:
- Every text field lies over an invisible copy of its text: the copy gives the card its layout, so copy and field must share font and wrapping
- The title's line limit is computed from the card's height with the heights of the text classes; changing those classes means changing the constants
- A card that frames others hides its bullets, since its body is where the children sit; they stay editable as text
- The kind cannot be changed on an untitled draft
- Resizes are snapped by edges, not by size, so both the position and the far edge land on the grid, which for a nested card starts at its parent's corner
- The remove button is rendered only while the card is hovered or selected, from the card's own hover state
- The bullet area is focusable so a click in it keeps focus inside the card instead of committing the text

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/architectureSketch.ts`](architectureSketch.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/features/editor/architecture/useCardFit.ts`](useCardFit.ts.md)
- [`src/frontend/features/editor/architecture/useCardText.ts`](useCardText.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureNodeCard`](#interface-ArchitectureNodeCard) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx:32-115` |

<a id="interface-ArchitectureNodeCard"></a>

**`ArchitectureNodeCard`** · `src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx:32-115` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureNodeCard({ data, selected }: NodeProps<GraphFlowNode>)
```
