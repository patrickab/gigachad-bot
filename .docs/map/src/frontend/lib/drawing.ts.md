# `src/frontend/lib/drawing.ts`

Freehand ink shared by every canvas: stroke data, outlines, bounds, colours and stored precision

The desktop editor, PDF annotations, the phone viewer and image exports all draw the same handwriting. This file defines what a stroke is and how it becomes a shape, so ink looks the same everywhere.

Consumes:
- The perfect-freehand library, which computes stroke outlines from points and pressure

Provides:
- Outline paths for pen and highlighter strokes, cached for committed ones
- Stroke points rounded for storage
- The display colour of stored ink, bounding boxes and the lasso's point-in-shape test

Invariants:
- Committed strokes must never be mutated: their outline is cached per stroke object and would go stale

Facts:
- Stored black means the default pen and is shown in the theme's text colour, so real black ink cannot be told apart from it
- Points are rounded to 0.01 units because full precision made ink about three times larger to store and send
- Highlighters keep a constant width whatever the pressure
- Pointers reporting no pressure count as half pressure
- Very short strokes give an empty outline

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../features/editor/canvas/attachments/canvasTransfer.ts.md)
- [`src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`](../features/editor/canvas/ink/CanvasStrokeLayer.tsx.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](../features/editor/canvas/ink/InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../features/editor/canvas/ink/canvasInk.ts.md)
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
- [`src/frontend/lib/domain/canvasDocument.ts`](domain/canvasDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StrokeData`](#interface-StrokeData) | interface | ×13 | ×41 |  | `src/frontend/lib/drawing.ts:6-16` |
| [`inkColor`](#interface-inkColor) | function | ×6 | ×9 | Display colour of stored ink. The default pen (stored black) follows the theme's text colour (--ink, as the selected… | `src/frontend/lib/drawing.ts:33-35` |
| [`pointsBounds`](#interface-pointsBounds) | function | ×6 | ×6 | Bounding box of `[x, y, ...]` points, or null when there are none. | `src/frontend/lib/drawing.ts:118-127` |
| [`strokePath`](#interface-strokePath) | function | ×6 | ×8 | Outline path of a committed stroke, cached per stroke object. | `src/frontend/lib/drawing.ts:89-96` |
| [`inkPoint`](#interface-inkPoint) | function | ×4 | ×4 | Stored stroke point: x/y to 0.01 units, pressure to 0.001. | `src/frontend/lib/drawing.ts:111-113` |
| [`splitHighlights`](#interface-splitHighlights) | function | ×4 | ×4 | Strokes split into the translucent highlight layer and the pen ink drawn over it. | `src/frontend/lib/drawing.ts:38-40` |
| [`Bounds`](#interface-Bounds) | interface | ×3 | ×9 |  | `src/frontend/lib/drawing.ts:115` |
| [`DEFAULT_PEN_COLOR`](#interface-DEFAULT_PEN_COLOR) | constant | ×2 | ×2 | Stored colour of the default pen, displayed in the theme's text colour. | `src/frontend/lib/drawing.ts:30` |
| [`inkOutlinePath`](#interface-inkOutlinePath) | function | ×2 | ×2 | SVG outline of a pen or highlighter stroke. | `src/frontend/lib/drawing.ts:80-82` |
| [`penPressure`](#interface-penPressure) | function | ×2 | ×2 | Pen pressure of a pointer event, with a mid value for mice and pens that report none. | `src/frontend/lib/drawing.ts:99-101` |
| [`pointInPolygon`](#interface-pointInPolygon) | function | ×2 | ×2 | Ray-casting point-in-polygon test, used by the lasso selection tools. | `src/frontend/lib/drawing.ts:19-27` |
| [`STROKE_OPTIONS`](#interface-STROKE_OPTIONS) | constant | ×1 | ×1 |  | `src/frontend/lib/drawing.ts:42-47` |
| [`strokeOutlinePath`](#interface-strokeOutlinePath) | function | ×1 | ×2 | SVG path of a freehand stroke's outline. Returns "" when the stroke is too short to outline. | `src/frontend/lib/drawing.ts:75-77` |

<a id="interface-StrokeData"></a>

**`StrokeData`** · `src/frontend/lib/drawing.ts:6-16` · interface · ×13 files · ×41 uses

```ts
export interface StrokeData
```

<a id="interface-inkColor"></a>

**`inkColor`** · `src/frontend/lib/drawing.ts:33-35` · function · ×6 files · ×9 uses

```ts
export function inkColor(color: string): string
```

Display colour of stored ink. The default pen (stored black) follows the theme's text colour (--ink, as the selected sidebar file).

<a id="interface-pointsBounds"></a>

**`pointsBounds`** · `src/frontend/lib/drawing.ts:118-127` · function · ×6 files · ×6 uses

```ts
export function pointsBounds(points: Iterable<readonly number[]>): Bounds | null
```

Bounding box of `[x, y, ...]` points, or null when there are none.

<a id="interface-strokePath"></a>

**`strokePath`** · `src/frontend/lib/drawing.ts:89-96` · function · ×6 files · ×8 uses

```ts
export function strokePath(stroke: StrokeData): string
```

Outline path of a committed stroke, cached per stroke object.

<a id="interface-inkPoint"></a>

**`inkPoint`** · `src/frontend/lib/drawing.ts:111-113` · function · ×4 files · ×4 uses

```ts
export function inkPoint(x: number, y: number, pressure: number): number[]
```

Stored stroke point: x/y to 0.01 units, pressure to 0.001.

- Below 0.03 screen px at max zoom, the outline path is drawn at 0.01 anyway
- Full float64 digits made ink about 3× larger to store, send and parse

<a id="interface-splitHighlights"></a>

**`splitHighlights`** · `src/frontend/lib/drawing.ts:38-40` · function · ×4 files · ×4 uses

```ts
export function splitHighlights<Stroke extends StrokeData>(strokes: readonly Stroke[]): { highlights: Stroke[]; pen: Stroke[] }
```

Strokes split into the translucent highlight layer and the pen ink drawn over it.

<a id="interface-Bounds"></a>

**`Bounds`** · `src/frontend/lib/drawing.ts:115` · interface · ×3 files · ×9 uses

```ts
export interface Bounds
```

<a id="interface-DEFAULT_PEN_COLOR"></a>

**`DEFAULT_PEN_COLOR`** · `src/frontend/lib/drawing.ts:30` · constant · ×2 files · ×2 uses

```ts
export const DEFAULT_PEN_COLOR
```

Stored colour of the default pen, displayed in the theme's text colour.

<a id="interface-inkOutlinePath"></a>

**`inkOutlinePath`** · `src/frontend/lib/drawing.ts:80-82` · function · ×2 files · ×2 uses

```ts
export function inkOutlinePath(points: number[][], size: number, highlight: boolean): string
```

SVG outline of a pen or highlighter stroke.

<a id="interface-penPressure"></a>

**`penPressure`** · `src/frontend/lib/drawing.ts:99-101` · function · ×2 files · ×2 uses

```ts
export function penPressure(e: { pressure: number }): number
```

Pen pressure of a pointer event, with a mid value for mice and pens that report none.

<a id="interface-pointInPolygon"></a>

**`pointInPolygon`** · `src/frontend/lib/drawing.ts:19-27` · function · ×2 files · ×2 uses

```ts
export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean
```

Ray-casting point-in-polygon test, used by the lasso selection tools.

<a id="interface-STROKE_OPTIONS"></a>

**`STROKE_OPTIONS`** · `src/frontend/lib/drawing.ts:42-47` · constant · ×1 files · ×1 uses

```ts
export const STROKE_OPTIONS
```

<a id="interface-strokeOutlinePath"></a>

**`strokeOutlinePath`** · `src/frontend/lib/drawing.ts:75-77` · function · ×1 files · ×2 uses

```ts
export function strokeOutlinePath(points: number[][], size: number, options: Parameters<typeof getStroke>[1] = STROKE_OPTIONS): string
```

SVG path of a freehand stroke's outline. Returns "" when the stroke is too short to outline.
