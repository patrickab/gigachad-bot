# `src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`

One element card of the architecture diagram: title, kind and description, edited in place, resized and connected.

An element is a card with its title first, its kind below it and its description as bullets; an element with children is a frame with a header strip. The frame's look comes from the shared diagram card. Zoomed out, a card shows only its title, larger the further out. In a read-only view the card only shows its text.

Consumes:
- Its node's data, which carries the change and remove callbacks of the surface; without a change callback the card is read-only
- The detail level of the surrounding diagram surface, and the zoom from React Flow's store
- React Flow's class names for handles and resize controls, which the card's stylesheet turns into dots with larger hit areas

Provides:
- Kind and size edits as patches, and a text edit as one patch with text and size when the focus leaves the card; a resize reports its position relative to the parent node
- Connection handles on all four sides, usable even while invisible, for pen and touch, as long as the card is large enough on the screen
- A read-only card with plain title and bullets: nothing takes focus or opens an input, and there are no resize grips

Invariants:
- The card itself must not clip, because the kind list opens past its edge; the title and the body cut themselves
- The text ignores the pointer until the card is selected or holds focus, so a first click selects it; the keyboard still reaches an editable card's text
- The text elements stay in the DOM at every detail level and only the stylesheet hides them, so measuring finds the whole text
- Handles that do not fit are hidden, not unmounted: React Flow anchors connections to them

Facts:
- Every text field lies over an invisible copy of its text: the copy gives the card its layout, so copy and field must share font and wrapping; a read-only card shows the copy itself
- Text sizes and paddings per detail level are constants of the component: the title's line limit is computed from them, and the stylesheet reads them as CSS variables
- A draft without a kind keeps an empty kind line, since its measured size is saved with it and the kind appears on saving
- While its text is edited, a card shows it all whatever the zoom
- Controls keep their screen size when zoomed out; handles, grips and the X disappear below card sizes that are larger for a coarse pointer; the component picks the sizes at each render, so a switch between mouse and touch shows at the card's next one
- Whether grips fit is judged by the saved size, so a grip does not vanish while it is dragged
- A titled draft has no resize grips, since a resize made while its element is being created is not written
- A card that frames others shows no bullets, since its body is where the children sit
- The kind cannot be changed on a draft
- Resizes are snapped by edges, not by size, so both the position and the far edge land on the grid, which for a nested card starts at its parent's corner
- An editable card's bullet area is focusable so a click in it keeps focus inside the card instead of committing the text

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/diagram/DiagramCard.tsx`](../../../components/diagram/DiagramCard.tsx.md)
- [`src/frontend/components/diagram/nestedNodes.ts`](../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useDiagramDetail.ts`](../../../components/diagram/useDiagramDetail.ts.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.css`](ArchitectureNodeCard.css.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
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
| [`ArchitectureNodeCard`](#interface-ArchitectureNodeCard) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx:91-202` |

<a id="interface-ArchitectureNodeCard"></a>

**`ArchitectureNodeCard`** · `src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx:91-202` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureNodeCard({ data, selected, width: measuredWidth }: NodeProps<GraphFlowNode>)
```
