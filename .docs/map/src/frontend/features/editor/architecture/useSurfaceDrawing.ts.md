# `src/frontend/features/editor/architecture/useSurfaceDrawing.ts`

Pen drawing and lasso selection on the architecture diagram: a closed loop becomes a box or a selection.

Consumes:
- Pointer events of an element that fills the canvas box, and React Flow's conversion from screen to diagram coordinates
- React Flow's class names for the pane, nodes and undraggable parts, to tell where a pen touched

Provides:
- A new node's box for a closed pen stroke; open strokes and taps are ignored
- A lasso that selects the cards whose centres it encloses and the connections between them
- The path of the stroke in progress, for the preview

Invariants:
- Whether a gesture was a tap is judged in screen pixels, so it does not change with zoom
- The pointer handler of the canvas starts a stroke only for a pen; touch and mouse pan

State:
- The stroke's points, kept in a ref and copied to the preview once per frame
- Whether the lasso is on

Facts:
- The pen can also draw on an unselected card, creating an element inside it; the click that ends such a stroke is swallowed so the card is not selected
- The pen's start is prevented by default, because its compatibility mouse event would start React Flow's pan
- The lasso turns itself off once it caught something, since its overlay would block dragging the selection

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/pointer.ts`](../../../lib/pointer.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSurfaceDrawing`](#interface-useSurfaceDrawing) | function | ×1 | ×1 | Pen drawing, which needs no tool, and the lasso, which selects the nodes whose centres it encloses. The elements that… | `src/frontend/features/editor/architecture/useSurfaceDrawing.ts:43-134` |
| [`drawnBox`](#interface-drawnBox) | function | ×0 | ×0 | The box around a freehand loop; null for an open stroke or a loop too small to be meant. | `src/frontend/features/editor/architecture/useSurfaceDrawing.ts:17-30` |

<a id="interface-useSurfaceDrawing"></a>

**`useSurfaceDrawing`** · `src/frontend/features/editor/architecture/useSurfaceDrawing.ts:43-134` · function · ×1 files · ×1 uses

```ts
export function useSurfaceDrawing({ flow, readOnly, cards, selectNodes, setEdges, addDraft }: {
  flow: GraphFlowInstance | null
  readOnly: boolean
  cards: readonly RouteCard[]
  selectNodes: (ids: ReadonlySet<string>) => void
  setEdges: Dispatch<SetStateAction<GraphFlowEdge[]>>
  addDraft: (box: Rect) => void
})
```

Pen drawing, which needs no tool, and the lasso, which selects the nodes whose centres it encloses.
The elements that take `onPanePointerDown` and `lassoOverlay` must fill the canvas box: `preview`, an SVG path, is placed by them.

<a id="interface-drawnBox"></a>

**`drawnBox`** · `src/frontend/features/editor/architecture/useSurfaceDrawing.ts:17-30` · function · ×0 files · ×0 uses

```ts
export function drawnBox(points: Point[]): Rect | null
```

The box around a freehand loop; null for an open stroke or a loop too small to be meant.
