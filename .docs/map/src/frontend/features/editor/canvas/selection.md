# `src/frontend/features/editor/canvas/selection`

Selecting, moving and resizing things on the canvas: lasso for ink, drags for frames, windows and text notes.

The toolbar or the pen's side button switches the canvas from drawing to lasso or screenshot for one drag, which `useRubberBand.ts` tracks. A finished lasso goes to `useCanvasSelection.ts`, which picks the strokes lying mostly inside it and lets them be moved, scaled, copied, deleted or dropped into another canvas. All moves and resizes run through the one drag session in `useCanvasDrag.ts`, which follows only the pointer that pressed, across the window, until it is released or cancelled, and always calculates from the positions at the press, so nothing drifts. While selected ink is dragged only a preview changes; the document is written when the drag ends. Selection, tool and preview live in the open editor and are not saved.

## Where to change

- Change which strokes a lasso catches or how a selection scales: `src/frontend/features/editor/canvas/selection/canvasSelection.ts`
- Add an action for selected ink beside copy and delete: `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`, `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`
- Change how the pen's side button or middle mouse button switches tools: `src/frontend/features/editor/canvas/selection/useRubberBand.ts`

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                                    | Description |
| ----------------------------------------------------------------------- | --- |
| [`CanvasSelectionOverlay.tsx`](selection/CanvasSelectionOverlay.tsx.md) | Draws the canvas's selection visuals: lasso outline, copy and delete buttons, and the capture rectangle. |
| [`canvasSelection.ts`](selection/canvasSelection.ts.md)                 | Geometry of the ink selection: which strokes a lasso catches and how they move and scale. |
| [`useCanvasDrag.ts`](selection/useCanvasDrag.ts.md)                     | Moves and resizes frames, windows and text notes on the canvas by dragging, one undo step per drag. |
| [`useCanvasSelection.ts`](selection/useCanvasSelection.ts.md)           | Selects ink strokes with a lasso and moves, scales, copies, deletes or hands them to another canvas. |
| [`useRubberBand.ts`](selection/useRubberBand.ts.md)                     | Switches the canvas between drawing, lasso selection and screenshot, and tracks the shape being dragged. |

## Imports from

- [`src/frontend/features/editor/canvas/attachments/`](attachments.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](attachments.md)
- [`src/frontend/features/editor/canvas/ink/`](ink.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DragPress`](selection/useCanvasDrag.ts.md#interface-DragPress) | type | ×4 | ×5 | The press that starts a drag. | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:16` |
| [`Band`](selection/useRubberBand.ts.md#interface-Band) | type | ×2 | ×2 | A rubber-band drag in canvas units: the lasso traces every point, the screenshot rectangle uses its first and last. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:16` |
| [`RubberBand`](selection/useRubberBand.ts.md#interface-RubberBand) | interface | ×2 | ×2 | The pointer tool and its band, as the editor and the ink surface use it. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:24-39` |
| [`CanvasLassoTrace`](selection/CanvasSelectionOverlay.tsx.md#interface-CanvasLassoTrace) | function | ×1 | ×1 | In-progress lasso — the pen-button or toolbar drag traces the selection outline freehand (canvas space). | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:100-110` |
| [`CanvasScreenshotBox`](selection/CanvasSelectionOverlay.tsx.md#interface-CanvasScreenshotBox) | function | ×1 | ×1 | Screenshot drag rectangle between two canvas points, above live attachments so it stays visible over a PDF (screen… | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:113-126` |
| [`CanvasSelectionActions`](selection/CanvasSelectionOverlay.tsx.md#interface-CanvasSelectionActions) | function | ×1 | ×1 | Duplicate / delete buttons, anchored just above the lasso's bounds (in screen space). | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:69-97` |
| [`CanvasSelectionOutline`](selection/CanvasSelectionOverlay.tsx.md#interface-CanvasSelectionOutline) | function | ×1 | ×1 | Stroke selection in canvas space — highlighted outlines plus the freehand lasso fill, which is what you drag to move… | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:27-66` |
| [`CanvasTool`](selection/useRubberBand.ts.md#interface-CanvasTool) | type | ×1 | ×2 | The pointer tool: `draw` is the default; select (lasso) and screenshot are modal and exclusive. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:13` |
| [`isToolButton`](selection/useRubberBand.ts.md#interface-isToolButton) | function | ×1 | ×2 | The middle mouse button or a pen's side button: both drive the hold and double-click tool gestures. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:19-21` |
| [`useCanvasDrag`](selection/useCanvasDrag.ts.md#interface-useCanvasDrag) | function | ×1 | ×1 | Window-level pointer drags: one session at a time follows its pointer until release or cancel, which also closes the… | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:50-98` |
| [`useCanvasSelection`](selection/useCanvasSelection.ts.md#interface-useCanvasSelection) | function | ×1 | ×1 | Select, move, scale, duplicate and hand over strokes. A freehand lasso picks strokes by id; once released it becomes… | `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts:29-142` |
| [`useRubberBand`](selection/useRubberBand.ts.md#interface-useRubberBand) | function | ×1 | ×1 | The pointer tool and its rubber band: a lasso (select) or a rectangle (screenshot) dragged on the canvas. The pen side… | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:46-109` |

**`DragPress`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:16` · type · ×4 files · ×5 uses

```ts
export type DragPress
```

The press that starts a drag.

**`Band`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:16` · type · ×2 files · ×2 uses

```ts
export type Band
```

A rubber-band drag in canvas units: the lasso traces every point, the screenshot rectangle uses its first and last.

**`RubberBand`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:24-39` · interface · ×2 files · ×2 uses

```ts
export interface RubberBand
```

The pointer tool and its band, as the editor and the ink surface use it.

**`CanvasLassoTrace`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:100-110` · function · ×1 files · ×1 uses

```tsx
export function CanvasLassoTrace({ points, scale }: { points: Poly; scale: number })
```

In-progress lasso — the pen-button or toolbar drag traces the selection outline freehand (canvas space).

**`CanvasScreenshotBox`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:113-126` · function · ×1 files · ×1 uses

```tsx
export function CanvasScreenshotBox({ from, to, scale, offset }: { from: [number, number]; to: [number, number]; scale: number; offset: Point })
```

Screenshot drag rectangle between two canvas points, above live attachments so it stays visible over a PDF (screen space).

**`CanvasSelectionActions`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:69-97` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionActions({ bounds, scale, offset, onCopy, onDelete }: {
  bounds: SelBox
  scale: number
  offset: Point
  onCopy: () => void
  onDelete: () => void
})
```

Duplicate / delete buttons, anchored just above the lasso's bounds (in screen space).

**`CanvasSelectionOutline`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:27-66` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionOutline({ lasso, bounds: b, strokes, selectedIds, preview, scale, onDragStart }: CanvasSelectionOutlineProps)
```

Stroke selection in canvas space — highlighted outlines plus the freehand lasso fill, which is
what you drag to move them together. One handle at the shape's bottom-right scales it
diagonally; it is sized in `u` so it stays a constant, thumb-findable size at any zoom.

**`CanvasTool`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:13` · type · ×1 files · ×2 uses

```ts
export type CanvasTool
```

The pointer tool: `draw` is the default; select (lasso) and screenshot are modal and exclusive.

**`isToolButton`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function isToolButton(e: { button: number; pointerType: string }): boolean
```

The middle mouse button or a pen's side button: both drive the hold and double-click tool gestures.

**`useCanvasDrag`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:50-98` · function · ×1 files · ×1 uses

```ts
export function useCanvasDrag({ liveRef, scaleRef, snapshotOnce, applyChange, endGesture }: CanvasDragOptions)
```

Window-level pointer drags: one session at a time follows its pointer until release or cancel, which also closes the history gesture.
`startDrag` moves or resizes frames, attachments and text notes, one undo step per drag.

**`useCanvasSelection`** · `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts:29-142` · function · ×1 files · ×1 uses

```ts
export function useCanvasSelection({ liveRef, containerRef, scaleRef, offsetRef, commit, beginDrag }: CanvasSelectionOptions)
```

Select, move, scale, duplicate and hand over strokes. A freehand lasso picks strokes by id; once
released it becomes the bounding box of what it caught, which is what you then drag, resize or copy.

**`useRubberBand`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:46-109` · function · ×1 files · ×1 uses

```ts
export function useRubberBand(screenToCanvas: (clientX: number, clientY: number) => [number, number]): RubberBand
```

The pointer tool and its rubber band: a lasso (select) or a rectangle (screenshot) dragged on the canvas.
The pen side button picks the tool: hold activates selection and starts the lasso on the same press, a double-click activates screenshot.
Its timers are cleared on unmount.
