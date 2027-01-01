# `src/frontend/features/editor/canvas/ink`

Handwriting on the canvas: pen settings and controls, pointer input turned into strokes, and drawing the finished ones.

The PDF viewer uses the same ink rules and the toolbar controls of `InkTools.tsx`, so writing on a PDF feels like writing on a canvas. A press on the drawing layer, except on frame controls and the selection shape, reaches `useInkSurface.ts` first, which asks the rules in `canvasInk.ts` whether it draws or erases. A press it does not claim goes on to the canvas: there a mouse drag or one with Space held pans, and the middle mouse button or the pen's side button switches tools. The running stroke is drawn straight into the SVG, without a render per pointer move, and is committed to the document on release as one undo step. `CanvasStrokeLayer.tsx` then draws it with all other finished strokes, a layer that stays untouched while the canvas pans or zooms. The same input handling drives the drag of a lasso or screenshot box while one of those tools is active.

## Boundaries

- The ink rules and presets in `canvasInk.ts` stay free of UI, because the canvas and the PDF viewer share them
- Finished strokes are never mutated: their bounds are cached per stroke object

## Where to change

- Change which device or button draws, erases or does nothing, on canvas and PDFs: `src/frontend/features/editor/canvas/ink/canvasInk.ts`
- Change the pen, highlighter, width or colour controls, on canvas and PDFs: `src/frontend/features/editor/canvas/ink/InkTools.tsx`
- Change gestures made while drawing, such as hold to straighten: `src/frontend/features/editor/canvas/ink/useInkSurface.ts`

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`CanvasStrokeLayer.tsx`](ink/CanvasStrokeLayer.tsx.md) | Draws all finished pen and highlighter strokes of the canvas. |
| [`InkTools.tsx`](ink/InkTools.tsx.md)                   | Pen, highlighter and eraser controls, with colour and width, for the drawing canvas and PDF viewer. |
| [`canvasInk.ts`](ink/canvasInk.ts.md)                   | Ink rules for canvas and PDF writing: colours, widths, which pointer draws or erases, and how erasing hits. |
| [`recognizeShape.ts`](ink/recognizeShape.ts.md)         | Tells which shape a hand-drawn outline stands for. |
| [`useInkSurface.ts`](ink/useInkSurface.ts.md)           | Handles pointer input on the drawing layer: pen strokes, erasing, and dragging a lasso or capture box. |

## Imports from

- [`src/frontend/components/ui/`](../../../components/ui.md)
- [`src/frontend/features/editor/canvas/diagram/`](diagram.md)
- [`src/frontend/features/editor/canvas/selection/`](selection.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/canvas/camera/`](camera.md)
- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasStrokeLayer`](ink/CanvasStrokeLayer.tsx.md#interface-CanvasStrokeLayer) | constant | ×2 | ×2 | Memoized: the ink is the biggest thing on the canvas. Highlights share one translucent group, so overlaps don't stack… | `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:29-42` |
| [`useInkSettings`](ink/InkTools.tsx.md#interface-useInkSettings) | function | ×2 | ×2 | Pen and highlighter keep their own colour, the size applies to both. | `src/frontend/features/editor/canvas/ink/InkTools.tsx:95-110` |
| [`ERASER_RADIUS_PX`](ink/canvasInk.ts.md#interface-ERASER_RADIUS_PX) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:39` |
| [`InkSettings`](ink/InkTools.tsx.md#interface-InkSettings) | interface | ×1 | ×1 | `color` and `width` are what a new stroke gets. | `src/frontend/features/editor/canvas/ink/InkTools.tsx:80-92` |
| [`InkTool`](ink/canvasInk.ts.md#interface-InkTool) | type | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:25` |
| [`InkTools`](ink/InkTools.tsx.md#interface-InkTools) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/InkTools.tsx:126-136` |
| [`StrokeControls`](ink/InkTools.tsx.md#interface-StrokeControls) | function | ×1 | ×1 | Width and colour of the next stroke. | `src/frontend/features/editor/canvas/ink/InkTools.tsx:113-124` |
| [`appendPointerSamples`](ink/canvasInk.ts.md#interface-appendPointerSamples) | function | ×1 | ×1 | Coalesced events carry the pen's full sample rate instead of one point per frame | `src/frontend/features/editor/canvas/ink/canvasInk.ts:54-56` |
| [`finishStroke`](ink/canvasInk.ts.md#interface-finishStroke) | function | ×1 | ×1 | The finished stroke's points, or null when too short to keep. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:59-63` |
| [`isInkTool`](ink/canvasInk.ts.md#interface-isInkTool) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:27-29` |
| [`newStroke`](ink/canvasInk.ts.md#interface-newStroke) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-81` |
| [`pointerInkRole`](ink/canvasInk.ts.md#interface-pointerInkRole) | function | ×1 | ×1 | What a press does with ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:71-77` |
| [`pointerSample`](ink/canvasInk.ts.md#interface-pointerSample) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:48-51` |
| [`strokesAfterErase`](ink/canvasInk.ts.md#interface-strokesAfterErase) | function | ×1 | ×1 | The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:101-107` |
| [`useInkSurface`](ink/useInkSurface.ts.md#interface-useInkSurface) | function | ×1 | ×1 | The stroke being drawn is written to `livePathRef` without rendering. Holding the pen still turns a closed outline into… | `src/frontend/features/editor/canvas/ink/useInkSurface.ts:60-224` |

**`CanvasStrokeLayer`** · `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:29-42` · constant · ×2 files · ×2 uses

```tsx
export const CanvasStrokeLayer
```

Memoized: the ink is the biggest thing on the canvas. Highlights share one translucent group, so overlaps don't stack darker.

**`useInkSettings`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:95-110` · function · ×2 files · ×2 uses

```tsx
export function useInkSettings(): InkSettings
```

Pen and highlighter keep their own colour, the size applies to both.

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:39` · constant · ×1 files · ×1 uses

```ts
export const ERASER_RADIUS_PX
```

**`InkSettings`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:80-92` · interface · ×1 files · ×1 uses

```tsx
export interface InkSettings
```

`color` and `width` are what a new stroke gets.

**`InkTool`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:25` · type · ×1 files · ×1 uses

```ts
export type InkTool
```

**`InkTools`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:126-136` · function · ×1 files · ×1 uses

```tsx
export function InkTools({ ink }: { ink: InkSettings })
```

**`StrokeControls`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:113-124` · function · ×1 files · ×1 uses

```tsx
export function StrokeControls({ ink }: { ink: InkSettings })
```

Width and colour of the next stroke.

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:54-56` · function · ×1 files · ×1 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Coalesced events carry the pen's full sample rate instead of one point per frame

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:59-63` · function · ×1 files · ×1 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

The finished stroke's points, or null when too short to keep.

**`isInkTool`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function isInkTool(tool: string | null): tool is InkTool
```

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-81` · function · ×1 files · ×1 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:71-77` · function · ×1 files · ×1 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink.

- Touch never inks, the pen's eraser end always erases
- Otherwise only the primary button inks: a stylus even without a selected tool, the mouse needs one

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:48-51` · function · ×1 files · ×1 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:101-107` · function · ×1 files · ×1 uses

```ts
export function strokesAfterErase<Stroke extends StrokeData>(strokes: Stroke[], ex: number, ey: number, threshold: number): Stroke[]
```

The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units.

**`useInkSurface`** · `src/frontend/features/editor/canvas/ink/useInkSurface.ts:60-224` · function · ×1 files · ×1 uses

```ts
export function useInkSurface({
  screenToCanvas, scaleRef, liveRef, applyChange, commit, snapshotOnce, endGesture,
  ink, connectionLines, rubberBand, spaceDown, clearSelection, onBandFinished,
}: InkSurfaceOptions)
```

The stroke being drawn is written to `livePathRef` without rendering. Holding the pen still turns a closed outline into
its shape and straightens any other stroke, which connects two shapes when it leads from one to the other.
