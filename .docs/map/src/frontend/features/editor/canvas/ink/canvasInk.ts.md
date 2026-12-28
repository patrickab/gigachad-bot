# `src/frontend/features/editor/canvas/ink/canvasInk.ts`

Ink rules for canvas and PDF writing: colours, widths, which pointer draws or erases, and how erasing hits.

Functions and presets without any UI. They turn raw pointer events into strokes and decide what a press means, so that drawing feels the same on the canvas and on PDFs.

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

- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](useInkSurface.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ERASER_RADIUS_PX`](#interface-ERASER_RADIUS_PX) | constant | ×2 | ×2 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:31` |
| [`appendPointerSamples`](#interface-appendPointerSamples) | function | ×2 | ×2 | Coalesced events carry the pen's full sample rate instead of one point per frame | `src/frontend/features/editor/canvas/ink/canvasInk.ts:46-48` |
| [`finishStroke`](#interface-finishStroke) | function | ×2 | ×2 | The finished stroke's points, or null when too short to keep. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:51-55` |
| [`newStroke`](#interface-newStroke) | function | ×2 | ×2 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:71-73` |
| [`pointerInkRole`](#interface-pointerInkRole) | function | ×2 | ×2 | What a press does with ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:63-69` |
| [`pointerSample`](#interface-pointerSample) | function | ×2 | ×3 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:40-43` |
| [`strokesAfterErase`](#interface-strokesAfterErase) | function | ×2 | ×2 | The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:97-108` |
| [`HIGHLIGHT_COLORS`](#interface-HIGHLIGHT_COLORS) | constant | ×1 | ×2 | The first is the default. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:13-18` |
| [`InkTool`](#interface-InkTool) | type | ×1 | ×4 | With none selected a stylus still writes, the mouse does not ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:21` |
| [`PRESET_COLORS`](#interface-PRESET_COLORS) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:5-10` |
| [`StrokeSize`](#interface-StrokeSize) | type | ×1 | ×4 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:23` |
| [`strokeWidth`](#interface-strokeWidth) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:27-29` |
| [`appendStrokePoint`](#interface-appendStrokePoint) | function | ×0 | ×0 | Appends unless the pen has not moved since the last point. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:34-38` |

<a id="interface-ERASER_RADIUS_PX"></a>

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:31` · constant · ×2 files · ×2 uses

```ts
export const ERASER_RADIUS_PX
```

<a id="interface-appendPointerSamples"></a>

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:46-48` · function · ×2 files · ×2 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Coalesced events carry the pen's full sample rate instead of one point per frame

<a id="interface-finishStroke"></a>

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:51-55` · function · ×2 files · ×2 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

The finished stroke's points, or null when too short to keep.

<a id="interface-newStroke"></a>

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:71-73` · function · ×2 files · ×2 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

<a id="interface-pointerInkRole"></a>

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:63-69` · function · ×2 files · ×2 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink.

- Touch never inks, the pen's eraser end always erases
- Otherwise only the primary button inks: a stylus even without a selected tool, the mouse needs one

<a id="interface-pointerSample"></a>

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:40-43` · function · ×2 files · ×3 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

<a id="interface-strokesAfterErase"></a>

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:97-108` · function · ×2 files · ×2 uses

```ts
export function strokesAfterErase<Stroke extends StrokeData>(strokes: Stroke[], ex: number, ey: number, threshold: number): Stroke[]
```

The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units.

<a id="interface-HIGHLIGHT_COLORS"></a>

**`HIGHLIGHT_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:13-18` · constant · ×1 files · ×2 uses

```ts
export const HIGHLIGHT_COLORS
```

The first is the default.

<a id="interface-InkTool"></a>

**`InkTool`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:21` · type · ×1 files · ×4 uses

```ts
export type InkTool
```

With none selected a stylus still writes, the mouse does not ink.

<a id="interface-PRESET_COLORS"></a>

**`PRESET_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:5-10` · constant · ×1 files · ×1 uses

```ts
export const PRESET_COLORS
```

<a id="interface-StrokeSize"></a>

**`StrokeSize`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:23` · type · ×1 files · ×4 uses

```ts
export type StrokeSize
```

<a id="interface-strokeWidth"></a>

**`strokeWidth`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function strokeWidth(size: StrokeSize, highlight: boolean): number
```

<a id="interface-appendStrokePoint"></a>

**`appendStrokePoint`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:34-38` · function · ×0 files · ×0 uses

```ts
export function appendStrokePoint(points: number[][], point: number[]): void
```

Appends unless the pen has not moved since the last point.
