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
| [`DragPress`](selection/useCanvasDrag.ts.md#interface-DragPress) | type | ×4 | ×5 | The press that starts a drag. | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:14` |
| [`Band`](selection/useRubberBand.ts.md#interface-Band) | type | ×2 | ×2 | A rubber-band drag in canvas units: the lasso traces every point, the screenshot rectangle uses its first and last. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:13` |
| [`RubberBand`](selection/useRubberBand.ts.md#interface-RubberBand) | interface | ×2 | ×2 |  | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:20-35` |
| [`CanvasLassoTrace`](selection/CanvasSelectionOverlay.tsx.md#interface-CanvasLassoTrace) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:92-102` |
| [`CanvasScreenshotBox`](selection/CanvasSelectionOverlay.tsx.md#interface-CanvasScreenshotBox) | function | ×1 | ×1 | Screenshot rectangle between two canvas points, in screen coordinates. | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:105-118` |
| [`CanvasSelectionActions`](selection/CanvasSelectionOverlay.tsx.md#interface-CanvasSelectionActions) | function | ×1 | ×1 | Copy and delete buttons just above the selection, in screen coordinates. | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:62-90` |
| [`CanvasSelectionOutline`](selection/CanvasSelectionOverlay.tsx.md#interface-CanvasSelectionOutline) | function | ×1 | ×1 | The selected strokes and their lasso, which is dragged to move them; its bottom-right handle scales them. | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:22-59` |
| [`CanvasTool`](selection/useRubberBand.ts.md#interface-CanvasTool) | type | ×1 | ×2 |  | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:10` |
| [`isToolButton`](selection/useRubberBand.ts.md#interface-isToolButton) | function | ×1 | ×2 | The middle mouse button or a pen's side button. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:16-18` |
| [`useCanvasDrag`](selection/useCanvasDrag.ts.md#interface-useCanvasDrag) | function | ×1 | ×1 | One drag at a time follows the pointer that pressed it until its release or cancel; other pointers' presses are… | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:47-94` |
| [`useCanvasSelection`](selection/useCanvasSelection.ts.md#interface-useCanvasSelection) | function | ×1 | ×1 | A drag only previews the strokes: the document is written on release or cancel. | `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts:24-120` |
| [`useRubberBand`](selection/useRubberBand.ts.md#interface-useRubberBand) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:37-99` |

**`DragPress`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:14` · type · ×4 files · ×5 uses

```ts
export type DragPress
```

The press that starts a drag.

**`Band`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:13` · type · ×2 files · ×2 uses

```ts
export type Band
```

A rubber-band drag in canvas units: the lasso traces every point, the screenshot rectangle uses its first and last.

**`RubberBand`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:20-35` · interface · ×2 files · ×2 uses

```ts
export interface RubberBand
```

**`CanvasLassoTrace`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:92-102` · function · ×1 files · ×1 uses

```tsx
export function CanvasLassoTrace({ points, scale }: { points: Poly; scale: number })
```

**`CanvasScreenshotBox`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:105-118` · function · ×1 files · ×1 uses

```tsx
export function CanvasScreenshotBox({ from, to, scale, offset }: { from: [number, number]; to: [number, number]; scale: number; offset: Point })
```

Screenshot rectangle between two canvas points, in screen coordinates.

**`CanvasSelectionActions`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:62-90` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionActions({ bounds, scale, offset, onCopy, onDelete }: {
  bounds: SelBox
  scale: number
  offset: Point
  onCopy: () => void
  onDelete: () => void
})
```

Copy and delete buttons just above the selection, in screen coordinates.

**`CanvasSelectionOutline`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:22-59` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionOutline({ lasso, bounds: b, strokes, selectedIds, preview, scale, onDragStart }: CanvasSelectionOutlineProps)
```

The selected strokes and their lasso, which is dragged to move them; its bottom-right handle scales them.

**`CanvasTool`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:10` · type · ×1 files · ×2 uses

```ts
export type CanvasTool
```

**`isToolButton`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:16-18` · function · ×1 files · ×2 uses

```ts
export function isToolButton(e: { button: number; pointerType: string }): boolean
```

The middle mouse button or a pen's side button.

**`useCanvasDrag`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:47-94` · function · ×1 files · ×1 uses

```ts
export function useCanvasDrag({ liveRef, scaleRef, snapshotOnce, applyChange, endGesture }: CanvasDragOptions)
```

One drag at a time follows the pointer that pressed it until its release or cancel; other pointers' presses are ignored.
A move or resize by `startDrag` is one undo step.

**`useCanvasSelection`** · `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts:24-120` · function · ×1 files · ×1 uses

```ts
export function useCanvasSelection({ liveRef, containerRef, scaleRef, offsetRef, commit, beginDrag }: CanvasSelectionOptions)
```

A drag only previews the strokes: the document is written on release or cancel.

**`useRubberBand`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:37-99` · function · ×1 files · ×1 uses

```ts
export function useRubberBand(screenToCanvas: (clientX: number, clientY: number) => [number, number]): RubberBand
```
