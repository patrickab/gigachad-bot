# `src/frontend/features/editor/canvas/ink`

Handwriting on the canvas: turns pen, mouse and eraser input into strokes and draws the finished ones.

The PDF viewer uses the same ink rules, so writing on a PDF feels like writing on a canvas. A press on the drawing layer, except on frame controls and the selection shape, reaches `useInkSurface.ts` first, which asks the rules in `canvasInk.ts` whether it draws or erases. A press it does not claim goes on to the canvas: there a mouse drag or one with Space held pans, and the middle mouse button or the pen's side button switches tools. The running stroke is drawn straight into the SVG, without a render per pointer move, and is committed to the document on release as one undo step. `CanvasStrokeLayer.tsx` then draws it with all other finished strokes, a layer that stays untouched while the canvas pans or zooms. The same input handling drives the drag of a lasso or screenshot box while one of those tools is active.

## Boundaries

- The ink rules and presets stay free of UI, because the canvas and the PDF viewer share them
- Finished strokes are never mutated: their bounds are cached per stroke object

## Where to change

- Change which device or button draws, erases or does nothing, on canvas and PDFs: `src/frontend/features/editor/canvas/ink/canvasInk.ts`
- Change gestures made while drawing, such as hold to straighten or the long-press menu: `src/frontend/features/editor/canvas/ink/useInkSurface.ts`

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`CanvasStrokeLayer.tsx`](ink/CanvasStrokeLayer.tsx.md) | Draws all finished pen and highlighter strokes of the canvas. |
| [`canvasInk.ts`](ink/canvasInk.ts.md)                   | Ink rules for canvas and PDF writing: colours, widths, which pointer draws or erases, and how erasing hits. |
| [`useInkSurface.ts`](ink/useInkSurface.ts.md)           | Handles pointer input on the drawing layer: pen strokes, erasing, and dragging a lasso or capture box. |

## Imports from

- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/canvas/selection/`](selection.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasContextMenuAt`](ink/useInkSurface.ts.md#interface-CanvasContextMenuAt) | type | ×1 | ×1 | Where the long-press menu opens, in container px, and the canvas point it acts on. | `src/frontend/features/editor/canvas/ink/useInkSurface.ts:21` |
| [`CanvasStrokeLayer`](ink/CanvasStrokeLayer.tsx.md#interface-CanvasStrokeLayer) | constant | ×1 | ×1 | The committed ink is by far the biggest thing on the canvas, and it does not change when you pan, zoom, type in a note… | `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:12-25` |
| [`ERASER_RADIUS_PX`](ink/canvasInk.ts.md#interface-ERASER_RADIUS_PX) | constant | ×1 | ×1 | Eraser radius in screen px. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:33` |
| [`HIGHLIGHT_COLORS`](ink/canvasInk.ts.md#interface-HIGHLIGHT_COLORS) | constant | ×1 | ×2 | Highlighter presets, the first is the default. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:14-19` |
| [`InkTool`](ink/canvasInk.ts.md#interface-InkTool) | type | ×1 | ×4 | Selected ink tool. None selected: the stylus writes with the pen, the mouse keeps its default (pan, read). | `src/frontend/features/editor/canvas/ink/canvasInk.ts:22` |
| [`PRESET_COLORS`](ink/canvasInk.ts.md#interface-PRESET_COLORS) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:6-11` |
| [`StrokeSize`](ink/canvasInk.ts.md#interface-StrokeSize) | type | ×1 | ×4 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:24` |
| [`appendPointerSamples`](ink/canvasInk.ts.md#interface-appendPointerSamples) | function | ×1 | ×1 | Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-54` |
| [`finishStroke`](ink/canvasInk.ts.md#interface-finishStroke) | function | ×1 | ×1 | Closes a stroke's points and returns them, or null when too short to keep. pointercancel and lostpointercapture carry… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:61-64` |
| [`newStroke`](ink/canvasInk.ts.md#interface-newStroke) | function | ×1 | ×1 | New stroke of the given ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:82-84` |
| [`pointerInkRole`](ink/canvasInk.ts.md#interface-pointerInkRole) | function | ×1 | ×1 | What a press does with ink, shared by the canvas and the PDF viewer. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:73-79` |
| [`pointerSample`](ink/canvasInk.ts.md#interface-pointerSample) | function | ×1 | ×1 | Stroke sample at a pointer position: its point in stroke units plus the pen pressure. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:46-49` |
| [`strokeWidth`](ink/canvasInk.ts.md#interface-strokeWidth) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:28-30` |
| [`strokesAfterErase`](ink/canvasInk.ts.md#interface-strokesAfterErase) | function | ×1 | ×1 | Strokes that survive an eraser of radius `threshold` centred at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:113-124` |
| [`useInkSurface`](ink/useInkSurface.ts.md#interface-useInkSurface) | function | ×1 | ×1 | Pointer handling of the canvas's drawing layer: pen strokes, the eraser and rubber bands. | `src/frontend/features/editor/canvas/ink/useInkSurface.ts:54-232` |

**`CanvasContextMenuAt`** · `src/frontend/features/editor/canvas/ink/useInkSurface.ts:21` · type · ×1 files · ×1 uses

```ts
export type CanvasContextMenuAt
```

Where the long-press menu opens, in container px, and the canvas point it acts on.

**`CanvasStrokeLayer`** · `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:12-25` · constant · ×1 files · ×1 uses

```tsx
export const CanvasStrokeLayer
```

The committed ink is by far the biggest thing on the canvas, and it does not change
when you pan, zoom, type in a note or drag a frame — memoizing it keeps those off an
O(strokes) reconciliation. `hidden` lets a drag preview take a few strokes over
without touching the layer, so a selection drag re-renders k strokes, not all of them.
Highlights share one translucent group under the pen ink, so overlaps don't stack darker.

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:33` · constant · ×1 files · ×1 uses

```ts
export const ERASER_RADIUS_PX
```

Eraser radius in screen px.

**`HIGHLIGHT_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:14-19` · constant · ×1 files · ×2 uses

```ts
export const HIGHLIGHT_COLORS
```

Highlighter presets, the first is the default.

**`InkTool`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:22` · type · ×1 files · ×4 uses

```ts
export type InkTool
```

Selected ink tool. None selected: the stylus writes with the pen, the mouse keeps its default (pan, read).

**`PRESET_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:6-11` · constant · ×1 files · ×1 uses

```ts
export const PRESET_COLORS
```

**`StrokeSize`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:24` · type · ×1 files · ×4 uses

```ts
export type StrokeSize
```

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point per frame.

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:61-64` · function · ×1 files · ×1 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

Closes a stroke's points and returns them, or null when too short to keep. pointercancel and
lostpointercapture carry no usable final position (often 0, 0, a diagonal to the origin), so
only pointerup appends one and the latest move sample is otherwise the end.

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:82-84` · function · ×1 files · ×1 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

New stroke of the given ink.

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:73-79` · function · ×1 files · ×1 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink, shared by the canvas and the PDF viewer.

- Touch never inks, it pans and zooms
- The pen's eraser end always erases
- Otherwise only the primary button inks: the selected tool decides, a stylus writes even without one, the mouse needs one

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:46-49` · function · ×1 files · ×1 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

Stroke sample at a pointer position: its point in stroke units plus the pen pressure.

**`strokeWidth`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function strokeWidth(size: StrokeSize, highlight: boolean): number
```

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:113-124` · function · ×1 files · ×1 uses

```ts
export function strokesAfterErase<Stroke extends StrokeData>(strokes: Stroke[], ex: number, ey: number, threshold: number): Stroke[]
```

Strokes that survive an eraser of radius `threshold` centred at (ex, ey), all in canvas units.

**`useInkSurface`** · `src/frontend/features/editor/canvas/ink/useInkSurface.ts:54-232` · function · ×1 files · ×1 uses

```ts
export function useInkSurface({
  containerRef, screenToCanvas, scaleRef, liveRef, applyChange, commit, snapshotOnce, endGesture,
  ink, rubberBand, spaceDown, clearSelection, onBandFinished,
}: InkSurfaceOptions)
```

Pointer handling of the canvas's drawing layer: pen strokes, the eraser and rubber bands.

- The in-progress stroke lives in a ref and renders imperatively through `livePathRef`, so a pointermove never re-renders the editor
- Holding the pen still mid-stroke snaps the stroke into a straight line from its start
- A long press opens the context menu; its timers are cleared on unmount
