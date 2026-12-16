# `src/frontend/features/editor/canvas/ink`

?

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`CanvasStrokeLayer.tsx`](ink/CanvasStrokeLayer.tsx.md) | ? |
| [`canvasInk.ts`](ink/canvasInk.ts.md)                   | ? |
| [`useInkSurface.ts`](ink/useInkSurface.ts.md)           | ? |

## Imports from

- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/canvas/selection/`](selection.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/canvas/selection/`](selection.md)
- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`inkColor`](ink/canvasInk.ts.md#interface-inkColor) | function | ×4 | ×6 | Display colour of stored ink. The default pen (stored black) follows the theme's text colour (--ink, as the selected… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:37-39` |
| [`DEFAULT_PEN_COLOR`](ink/canvasInk.ts.md#interface-DEFAULT_PEN_COLOR) | constant | ×2 | ×2 | Stored colour of the default pen, displayed in the theme's text colour. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:31` |
| [`splitHighlights`](ink/canvasInk.ts.md#interface-splitHighlights) | function | ×2 | ×2 | Strokes split into the translucent highlight layer and the pen ink drawn over it. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:93-95` |
| [`CanvasContextMenuAt`](ink/useInkSurface.ts.md#interface-CanvasContextMenuAt) | type | ×1 | ×1 | Where the long-press menu opens, in container px, and the canvas point it acts on. | `src/frontend/features/editor/canvas/ink/useInkSurface.ts:21` |
| [`CanvasStrokeLayer`](ink/CanvasStrokeLayer.tsx.md#interface-CanvasStrokeLayer) | constant | ×1 | ×1 | The committed ink is by far the biggest thing on the canvas, and it does not change when you pan, zoom, type in a note… | `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:12-25` |
| [`ERASER_RADIUS_PX`](ink/canvasInk.ts.md#interface-ERASER_RADIUS_PX) | constant | ×1 | ×1 | Eraser radius in screen px. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:34` |
| [`HIGHLIGHT_COLORS`](ink/canvasInk.ts.md#interface-HIGHLIGHT_COLORS) | constant | ×1 | ×2 | Highlighter presets, the first is the default. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:12-17` |
| [`InkTool`](ink/canvasInk.ts.md#interface-InkTool) | type | ×1 | ×4 | Selected ink tool. None selected: the stylus writes with the pen, the mouse keeps its default (pan, read). | `src/frontend/features/editor/canvas/ink/canvasInk.ts:20` |
| [`PRESET_COLORS`](ink/canvasInk.ts.md#interface-PRESET_COLORS) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:4-9` |
| [`StrokeSize`](ink/canvasInk.ts.md#interface-StrokeSize) | type | ×1 | ×3 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:22` |
| [`appendPointerSamples`](ink/canvasInk.ts.md#interface-appendPointerSamples) | function | ×1 | ×1 | Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:58-60` |
| [`finishStroke`](ink/canvasInk.ts.md#interface-finishStroke) | function | ×1 | ×1 | Closes a stroke's points and returns them, or null when too short to keep. pointercancel and lostpointercapture carry… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:67-70` |
| [`newStroke`](ink/canvasInk.ts.md#interface-newStroke) | function | ×1 | ×1 | New stroke of the given ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:88-90` |
| [`pointerInkRole`](ink/canvasInk.ts.md#interface-pointerInkRole) | function | ×1 | ×1 | What a press does with ink, shared by the canvas and the PDF viewer. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-85` |
| [`pointerSample`](ink/canvasInk.ts.md#interface-pointerSample) | function | ×1 | ×1 | Stroke sample at a pointer position: its point in stroke units plus the pen pressure. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-55` |
| [`strokeWidth`](ink/canvasInk.ts.md#interface-strokeWidth) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:26-28` |
| [`strokesAfterErase`](ink/canvasInk.ts.md#interface-strokesAfterErase) | function | ×1 | ×1 | Strokes that survive an eraser of radius `threshold` centred at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:124-135` |
| [`useInkSurface`](ink/useInkSurface.ts.md#interface-useInkSurface) | function | ×1 | ×1 | Pointer handling of the canvas's drawing layer: pen strokes, the eraser and rubber bands. | `src/frontend/features/editor/canvas/ink/useInkSurface.ts:54-232` |

**`inkColor`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:37-39` · function · ×4 files · ×6 uses

```ts
export function inkColor(color: string): string
```

Display colour of stored ink. The default pen (stored black) follows the theme's text colour (--ink, as the selected sidebar file).

**`DEFAULT_PEN_COLOR`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:31` · constant · ×2 files · ×2 uses

```ts
export const DEFAULT_PEN_COLOR
```

Stored colour of the default pen, displayed in the theme's text colour.

**`splitHighlights`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:93-95` · function · ×2 files · ×2 uses

```ts
export function splitHighlights<Stroke extends StrokeData>(strokes: readonly Stroke[]): { highlights: Stroke[]; pen: Stroke[] }
```

Strokes split into the translucent highlight layer and the pen ink drawn over it.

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

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:34` · constant · ×1 files · ×1 uses

```ts
export const ERASER_RADIUS_PX
```

Eraser radius in screen px.

**`HIGHLIGHT_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:12-17` · constant · ×1 files · ×2 uses

```ts
export const HIGHLIGHT_COLORS
```

Highlighter presets, the first is the default.

**`InkTool`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:20` · type · ×1 files · ×4 uses

```ts
export type InkTool
```

Selected ink tool. None selected: the stylus writes with the pen, the mouse keeps its default (pan, read).

**`PRESET_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:4-9` · constant · ×1 files · ×1 uses

```ts
export const PRESET_COLORS
```

**`StrokeSize`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:22` · type · ×1 files · ×3 uses

```ts
export type StrokeSize
```

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point per frame.

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:67-70` · function · ×1 files · ×1 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

Closes a stroke's points and returns them, or null when too short to keep. pointercancel and
lostpointercapture carry no usable final position (often 0, 0, a diagonal to the origin), so
only pointerup appends one and the latest move sample is otherwise the end.

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:88-90` · function · ×1 files · ×1 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

New stroke of the given ink.

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-85` · function · ×1 files · ×1 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink, shared by the canvas and the PDF viewer.

- Touch never inks, it pans and zooms
- The pen's eraser end always erases
- Otherwise only the primary button inks: the selected tool decides, a stylus writes even without one, the mouse needs one

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-55` · function · ×1 files · ×1 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

Stroke sample at a pointer position: its point in stroke units plus the pen pressure.

**`strokeWidth`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function strokeWidth(size: StrokeSize, highlight: boolean): number
```

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:124-135` · function · ×1 files · ×1 uses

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
