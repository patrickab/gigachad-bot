# `src/frontend/lib/drawing.ts`

Freehand ink shared by every canvas: stroke data, outlines, bounds, colours and stored precision

The desktop editor, PDF annotations, the phone viewer and image exports all draw the same handwriting. This file defines what a stroke is and how it becomes a shape, so ink looks the same everywhere.

Consumes:
- The perfect-freehand library, which computes stroke outlines from points and pressure

Provides:
- Outline paths for pen and highlighter strokes, cached for committed ones
- The bounds of a committed stroke's points, cached, without the pen's width
- Stroke points rounded for storage
- The display colour of stored ink, the highlighter's opacity and the lasso's point-in-shape test

Invariants:
- Committed strokes must never be mutated: their outline and bounds are cached per stroke object and would go stale

Facts:
- The pen's preset colours (black, red, green, blue) are stored as for white paper and shown in theme colours, so a stroke of exactly such a value cannot keep it on a dark canvas
- Points are rounded (x and y to 0.01 units, pressure to 0.001)
- Highlighters keep a constant width whatever the pressure
- Pointers reporting no pressure count as half pressure
- Very short strokes give an empty outline

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/app/layout.tsx`](../app/layout.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../features/editor/canvas/attachments/canvasTransfer.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`](../features/editor/canvas/ink/CanvasStrokeLayer.tsx.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](../features/editor/canvas/ink/InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../features/editor/canvas/ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/recognizeShape.ts`](../features/editor/canvas/ink/recognizeShape.ts.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](../features/editor/canvas/ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](../features/editor/canvas/selection/CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/canvasSelection.ts`](../features/editor/canvas/selection/canvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../features/editor/canvas/selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/annotatedPdfExport.ts`](../features/editor/pdf/annotatedPdfExport.ts.md)
- [`src/frontend/features/editor/pdf/pdfInk.ts`](../features/editor/pdf/pdfInk.ts.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/canvas/canvasGeometry.ts`](../features/mobile/canvas/canvasGeometry.ts.md)
- [`src/frontend/lib/canvasExport.ts`](canvasExport.ts.md)
- [`src/frontend/lib/domain/canvasBounds.ts`](domain/canvasBounds.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](domain/canvasDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StrokeData`](#interface-StrokeData) | interface | ×12 | ×38 |  | `src/frontend/lib/drawing.ts:4-14` |
| [`inkColor`](#interface-inkColor) | function | ×6 | ×8 | Display colour of stored ink: the pen's presets follow the theme, so that they stay readable on a dark canvas. | `src/frontend/lib/drawing.ts:37-39` |
| [`pointsBounds`](#interface-pointsBounds) | function | ×6 | ×9 |  | `src/frontend/lib/drawing.ts:113-122` |
| [`strokePath`](#interface-strokePath) | function | ×6 | ×8 |  | `src/frontend/lib/drawing.ts:90-97` |
| [`Bounds`](#interface-Bounds) | interface | ×5 | ×11 |  | `src/frontend/lib/drawing.ts:111` |
| [`inkPoint`](#interface-inkPoint) | function | ×4 | ×4 | A stroke point as stored: x/y rounded to 0.01 units, pressure to 0.001. | `src/frontend/lib/drawing.ts:107-109` |
| [`splitHighlights`](#interface-splitHighlights) | function | ×4 | ×4 |  | `src/frontend/lib/drawing.ts:43-45` |
| [`DEFAULT_PEN_COLOR`](#interface-DEFAULT_PEN_COLOR) | constant | ×3 | ×3 |  | `src/frontend/lib/drawing.ts:26` |
| [`HIGHLIGHT_OPACITY`](#interface-HIGHLIGHT_OPACITY) | constant | ×3 | ×3 |  | `src/frontend/lib/drawing.ts:41` |
| [`strokeBounds`](#interface-strokeBounds) | function | ×3 | ×4 | The space of a stroke's points, without its width; null for one without points. | `src/frontend/lib/drawing.ts:133-140` |
| [`boundsOverlap`](#interface-boundsOverlap) | function | ×2 | ×3 | Whether two spaces share any point, touching edges included. | `src/frontend/lib/drawing.ts:125-127` |
| [`inkOutlinePath`](#interface-inkOutlinePath) | function | ×2 | ×2 |  | `src/frontend/lib/drawing.ts:83-85` |
| [`penPressure`](#interface-penPressure) | function | ×2 | ×2 | Pen pressure of a pointer event, with a mid value for mice and pens that report none. | `src/frontend/lib/drawing.ts:100-102` |
| [`pointInPolygon`](#interface-pointInPolygon) | function | ×2 | ×3 |  | `src/frontend/lib/drawing.ts:16-24` |
| [`STROKE_OPTIONS`](#interface-STROKE_OPTIONS) | constant | ×1 | ×1 |  | `src/frontend/lib/drawing.ts:47-52` |
| [`strokeOutlinePath`](#interface-strokeOutlinePath) | function | ×1 | ×2 | SVG path of a freehand stroke's outline, "" when the stroke is too short to outline. | `src/frontend/lib/drawing.ts:79-81` |

<a id="interface-StrokeData"></a>

**`StrokeData`** · `src/frontend/lib/drawing.ts:4-14` · interface · ×12 files · ×38 uses

```ts
export interface StrokeData
```

<a id="interface-inkColor"></a>

**`inkColor`** · `src/frontend/lib/drawing.ts:37-39` · function · ×6 files · ×8 uses

```ts
export function inkColor(color: string): string
```

Display colour of stored ink: the pen's presets follow the theme, so that they stay readable on a dark canvas.

<a id="interface-pointsBounds"></a>

**`pointsBounds`** · `src/frontend/lib/drawing.ts:113-122` · function · ×6 files · ×9 uses

```ts
export function pointsBounds(points: Iterable<readonly number[]>): Bounds | null
```

<a id="interface-strokePath"></a>

**`strokePath`** · `src/frontend/lib/drawing.ts:90-97` · function · ×6 files · ×8 uses

```ts
export function strokePath(stroke: StrokeData): string
```

<a id="interface-Bounds"></a>

**`Bounds`** · `src/frontend/lib/drawing.ts:111` · interface · ×5 files · ×11 uses

```ts
export interface Bounds
```

<a id="interface-inkPoint"></a>

**`inkPoint`** · `src/frontend/lib/drawing.ts:107-109` · function · ×4 files · ×4 uses

```ts
export function inkPoint(x: number, y: number, pressure: number): number[]
```

A stroke point as stored: x/y rounded to 0.01 units, pressure to 0.001.

<a id="interface-splitHighlights"></a>

**`splitHighlights`** · `src/frontend/lib/drawing.ts:43-45` · function · ×4 files · ×4 uses

```ts
export function splitHighlights<Stroke extends StrokeData>(strokes: readonly Stroke[]): { highlights: Stroke[]; pen: Stroke[] }
```

<a id="interface-DEFAULT_PEN_COLOR"></a>

**`DEFAULT_PEN_COLOR`** · `src/frontend/lib/drawing.ts:26` · constant · ×3 files · ×3 uses

```ts
export const DEFAULT_PEN_COLOR
```

<a id="interface-HIGHLIGHT_OPACITY"></a>

**`HIGHLIGHT_OPACITY`** · `src/frontend/lib/drawing.ts:41` · constant · ×3 files · ×3 uses

```ts
export const HIGHLIGHT_OPACITY
```

<a id="interface-strokeBounds"></a>

**`strokeBounds`** · `src/frontend/lib/drawing.ts:133-140` · function · ×3 files · ×4 uses

```ts
export function strokeBounds(stroke: StrokeData): Bounds | null
```

The space of a stroke's points, without its width; null for one without points.

<a id="interface-boundsOverlap"></a>

**`boundsOverlap`** · `src/frontend/lib/drawing.ts:125-127` · function · ×2 files · ×3 uses

```ts
export function boundsOverlap(first: Bounds, second: Bounds): boolean
```

Whether two spaces share any point, touching edges included.

<a id="interface-inkOutlinePath"></a>

**`inkOutlinePath`** · `src/frontend/lib/drawing.ts:83-85` · function · ×2 files · ×2 uses

```ts
export function inkOutlinePath(points: number[][], size: number, highlight: boolean): string
```

<a id="interface-penPressure"></a>

**`penPressure`** · `src/frontend/lib/drawing.ts:100-102` · function · ×2 files · ×2 uses

```ts
export function penPressure(e: { pressure: number }): number
```

Pen pressure of a pointer event, with a mid value for mice and pens that report none.

<a id="interface-pointInPolygon"></a>

**`pointInPolygon`** · `src/frontend/lib/drawing.ts:16-24` · function · ×2 files · ×3 uses

```ts
export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean
```

<a id="interface-STROKE_OPTIONS"></a>

**`STROKE_OPTIONS`** · `src/frontend/lib/drawing.ts:47-52` · constant · ×1 files · ×1 uses

```ts
export const STROKE_OPTIONS
```

<a id="interface-strokeOutlinePath"></a>

**`strokeOutlinePath`** · `src/frontend/lib/drawing.ts:79-81` · function · ×1 files · ×2 uses

```ts
export function strokeOutlinePath(points: number[][], size: number, options: Parameters<typeof getStroke>[1] = STROKE_OPTIONS): string
```

SVG path of a freehand stroke's outline, "" when the stroke is too short to outline.
