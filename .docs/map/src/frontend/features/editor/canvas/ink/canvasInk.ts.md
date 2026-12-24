# `src/frontend/features/editor/canvas/ink/canvasInk.ts`

Ink rules for canvas and PDF writing: colours, widths, which pointer draws or erases, and how erasing hits.

Pure functions and presets without any UI. They turn raw pointer events into strokes and decide what a press means, so that drawing feels the same on the canvas and on PDFs.

Provides:
- One rule for what a press does: touch never inks, the pen's eraser end always erases, a stylus writes without a selected tool, the mouse needs one
- Strokes built from the pen's full sample rate instead of one point per frame
- The strokes that remain after an eraser pass; a touched stroke is removed whole

Invariants:
- Finished strokes must never be mutated: their bounds are cached per object for the eraser
- Only a pointer release adds a last point: cancel and lost capture often report 0, 0 and would draw a line to the origin

State:
- A weak cache of stroke bounds, freed when a stroke is dropped

Facts:
- The eraser tests the segments between points, because a straightened line has only two of them
- A stroke with fewer than two points is discarded

## Directory

- [`src/frontend/features/editor/canvas/ink/`](../ink.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](useInkSurface.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ERASER_RADIUS_PX`](#interface-ERASER_RADIUS_PX) | constant | ×2 | ×2 | Eraser radius in screen px. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:33` |
| [`appendPointerSamples`](#interface-appendPointerSamples) | function | ×2 | ×2 | Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-54` |
| [`finishStroke`](#interface-finishStroke) | function | ×2 | ×2 | Closes a stroke's points and returns them, or null when too short to keep. pointercancel and lostpointercapture carry… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:61-64` |
| [`newStroke`](#interface-newStroke) | function | ×2 | ×2 | New stroke of the given ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:82-84` |
| [`pointerInkRole`](#interface-pointerInkRole) | function | ×2 | ×2 | What a press does with ink, shared by the canvas and the PDF viewer. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:73-79` |
| [`pointerSample`](#interface-pointerSample) | function | ×2 | ×3 | Stroke sample at a pointer position: its point in stroke units plus the pen pressure. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:46-49` |
| [`strokesAfterErase`](#interface-strokesAfterErase) | function | ×2 | ×2 | Strokes that survive an eraser of radius `threshold` centred at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:113-124` |
| [`HIGHLIGHT_COLORS`](#interface-HIGHLIGHT_COLORS) | constant | ×1 | ×2 | Highlighter presets, the first is the default. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:14-19` |
| [`InkTool`](#interface-InkTool) | type | ×1 | ×4 | Selected ink tool. None selected: the stylus writes with the pen, the mouse keeps its default (pan, read). | `src/frontend/features/editor/canvas/ink/canvasInk.ts:22` |
| [`PRESET_COLORS`](#interface-PRESET_COLORS) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:6-11` |
| [`StrokeSize`](#interface-StrokeSize) | type | ×1 | ×3 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:24` |
| [`strokeWidth`](#interface-strokeWidth) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:28-30` |
| [`appendStrokePoint`](#interface-appendStrokePoint) | function | ×0 | ×0 | Preserve the latest position supplied by either coalesced input or pointerup. A captured pen can cross a child or… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:39-43` |

<a id="interface-ERASER_RADIUS_PX"></a>

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:33` · constant · ×2 files · ×2 uses

```ts
export const ERASER_RADIUS_PX
```

Eraser radius in screen px.

<a id="interface-appendPointerSamples"></a>

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-54` · function · ×2 files · ×2 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point per frame.

<a id="interface-finishStroke"></a>

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:61-64` · function · ×2 files · ×2 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

Closes a stroke's points and returns them, or null when too short to keep. pointercancel and
lostpointercapture carry no usable final position (often 0, 0, a diagonal to the origin), so
only pointerup appends one and the latest move sample is otherwise the end.

<a id="interface-newStroke"></a>

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:82-84` · function · ×2 files · ×2 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

New stroke of the given ink.

<a id="interface-pointerInkRole"></a>

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:73-79` · function · ×2 files · ×2 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink, shared by the canvas and the PDF viewer.

- Touch never inks, it pans and zooms
- The pen's eraser end always erases
- Otherwise only the primary button inks: the selected tool decides, a stylus writes even without one, the mouse needs one

<a id="interface-pointerSample"></a>

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:46-49` · function · ×2 files · ×3 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

Stroke sample at a pointer position: its point in stroke units plus the pen pressure.

<a id="interface-strokesAfterErase"></a>

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:113-124` · function · ×2 files · ×2 uses

```ts
export function strokesAfterErase<Stroke extends StrokeData>(strokes: Stroke[], ex: number, ey: number, threshold: number): Stroke[]
```

Strokes that survive an eraser of radius `threshold` centred at (ex, ey), all in canvas units.

<a id="interface-HIGHLIGHT_COLORS"></a>

**`HIGHLIGHT_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:14-19` · constant · ×1 files · ×2 uses

```ts
export const HIGHLIGHT_COLORS
```

Highlighter presets, the first is the default.

<a id="interface-InkTool"></a>

**`InkTool`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:22` · type · ×1 files · ×4 uses

```ts
export type InkTool
```

Selected ink tool. None selected: the stylus writes with the pen, the mouse keeps its default (pan, read).

<a id="interface-PRESET_COLORS"></a>

**`PRESET_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:6-11` · constant · ×1 files · ×1 uses

```ts
export const PRESET_COLORS
```

<a id="interface-StrokeSize"></a>

**`StrokeSize`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:24` · type · ×1 files · ×3 uses

```ts
export type StrokeSize
```

<a id="interface-strokeWidth"></a>

**`strokeWidth`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function strokeWidth(size: StrokeSize, highlight: boolean): number
```

<a id="interface-appendStrokePoint"></a>

**`appendStrokePoint`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:39-43` · function · ×0 files · ×0 uses

```ts
export function appendStrokePoint(points: number[][], point: number[]): void
```

Preserve the latest position supplied by either coalesced input or pointerup. A
captured pen can cross a child or canvas boundary without ending its stroke.
