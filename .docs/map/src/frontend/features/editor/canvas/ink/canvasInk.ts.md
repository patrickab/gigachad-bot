# `src/frontend/features/editor/canvas/ink/canvasInk.ts`

Ink rules for canvas and PDF writing: colours, widths, which pointer draws or erases, and how erasing hits.

Functions and presets without any UI. They turn raw pointer events into strokes and decide what a press means, so that drawing feels the same on the canvas and on PDFs.

Consumes:
- The stroke format and the cached bounds of a stroke from the drawing helpers
- The outline points and connection lines of diagrams, for the eraser

Provides:
- One rule for what a press does: touch never inks, the pen's eraser end always erases, otherwise only the primary button inks; a stylus writes without a selected tool, the mouse needs one
- Strokes built from the pen's full sample rate instead of one point per frame
- The strokes that remain after an eraser pass; a touched stroke is removed whole
- The diagram shapes and connections an eraser touches; a shape counts only at its outline, so ink written inside it can be erased alone

Invariants:
- Finished strokes must never be mutated: their bounds, which the eraser reads, are cached per object
- Only a pointer release adds a last point: cancel and lost capture often report 0, 0 and would draw a line to the origin

Facts:
- The eraser tests the segments between points, because a straightened line has only two of them
- A stroke with fewer than two points is discarded

## Directory

- [`src/frontend/features/editor/canvas/ink/`](../ink.md)

## Imports

- [`src/frontend/lib/diagramDrawing.ts`](../../../../lib/diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](../../../../lib/domain/diagramGeometry.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolMenu.tsx`](../CanvasToolMenu.tsx.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](useInkSurface.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ERASER_RADIUS_PX`](#interface-ERASER_RADIUS_PX) | constant | ×2 | ×2 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:39` |
| [`InkTool`](#interface-InkTool) | type | ×2 | ×6 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:25` |
| [`appendPointerSamples`](#interface-appendPointerSamples) | function | ×2 | ×2 | Coalesced events carry the pen's full sample rate instead of one point per frame | `src/frontend/features/editor/canvas/ink/canvasInk.ts:54-56` |
| [`finishStroke`](#interface-finishStroke) | function | ×2 | ×2 | The finished stroke's points, or null when too short to keep. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:59-63` |
| [`newStroke`](#interface-newStroke) | function | ×2 | ×2 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-81` |
| [`pointerInkRole`](#interface-pointerInkRole) | function | ×2 | ×2 | What a press does with ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:71-77` |
| [`pointerSample`](#interface-pointerSample) | function | ×2 | ×3 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:48-51` |
| [`strokesAfterErase`](#interface-strokesAfterErase) | function | ×2 | ×2 | The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:101-107` |
| [`HIGHLIGHT_COLORS`](#interface-HIGHLIGHT_COLORS) | constant | ×1 | ×2 | The first is the default. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:15-20` |
| [`PRESET_COLORS`](#interface-PRESET_COLORS) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:7-12` |
| [`StrokeSize`](#interface-StrokeSize) | type | ×1 | ×4 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:31` |
| [`diagramTouchedByEraser`](#interface-diagramTouchedByEraser) | function | ×1 | ×1 | Ids of the shapes and connections an eraser of radius `threshold` touches at (ex, ey), all in canvas units. A shape is… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:113-117` |
| [`isInkTool`](#interface-isInkTool) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:27-29` |
| [`strokeWidth`](#interface-strokeWidth) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:35-37` |
| [`appendStrokePoint`](#interface-appendStrokePoint) | function | ×0 | ×0 | Appends unless the pen has not moved since the last point. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:42-46` |

<a id="interface-ERASER_RADIUS_PX"></a>

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:39` · constant · ×2 files · ×2 uses

```ts
export const ERASER_RADIUS_PX
```

<a id="interface-InkTool"></a>

**`InkTool`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:25` · type · ×2 files · ×6 uses

```ts
export type InkTool
```

<a id="interface-appendPointerSamples"></a>

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:54-56` · function · ×2 files · ×2 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Coalesced events carry the pen's full sample rate instead of one point per frame

<a id="interface-finishStroke"></a>

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:59-63` · function · ×2 files · ×2 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

The finished stroke's points, or null when too short to keep.

<a id="interface-newStroke"></a>

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-81` · function · ×2 files · ×2 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

<a id="interface-pointerInkRole"></a>

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:71-77` · function · ×2 files · ×2 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink.

- Touch never inks, the pen's eraser end always erases
- Otherwise only the primary button inks: a stylus even without a selected tool, the mouse needs one

<a id="interface-pointerSample"></a>

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:48-51` · function · ×2 files · ×3 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

<a id="interface-strokesAfterErase"></a>

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:101-107` · function · ×2 files · ×2 uses

```ts
export function strokesAfterErase<Stroke extends StrokeData>(strokes: Stroke[], ex: number, ey: number, threshold: number): Stroke[]
```

The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units.

<a id="interface-HIGHLIGHT_COLORS"></a>

**`HIGHLIGHT_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:15-20` · constant · ×1 files · ×2 uses

```ts
export const HIGHLIGHT_COLORS
```

The first is the default.

<a id="interface-PRESET_COLORS"></a>

**`PRESET_COLORS`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:7-12` · constant · ×1 files · ×1 uses

```ts
export const PRESET_COLORS
```

<a id="interface-StrokeSize"></a>

**`StrokeSize`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:31` · type · ×1 files · ×4 uses

```ts
export type StrokeSize
```

<a id="interface-diagramTouchedByEraser"></a>

**`diagramTouchedByEraser`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:113-117` · function · ×1 files · ×1 uses

```ts
export function diagramTouchedByEraser(shapes: readonly CanvasShape[], lines: ReadonlyMap<string, ConnectionLine>, ex: number, ey: number, threshold: number): Set<string>
```

Ids of the shapes and connections an eraser of radius `threshold` touches at (ex, ey), all in canvas units.
A shape is touched at its outline only, so ink written inside it can be erased without it.

<a id="interface-isInkTool"></a>

**`isInkTool`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function isInkTool(tool: string | null): tool is InkTool
```

<a id="interface-strokeWidth"></a>

**`strokeWidth`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function strokeWidth(size: StrokeSize, highlight: boolean): number
```

<a id="interface-appendStrokePoint"></a>

**`appendStrokePoint`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:42-46` · function · ×0 files · ×0 uses

```ts
export function appendStrokePoint(points: number[][], point: number[]): void
```

Appends unless the pen has not moved since the last point.
