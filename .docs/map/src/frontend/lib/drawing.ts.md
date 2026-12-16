# `src/frontend/lib/drawing.ts`

?

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/chat/composer/DrawingCanvas.tsx`](../features/chat/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../features/editor/canvas/attachments/canvasTransfer.ts.md)
- [`src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`](../features/editor/canvas/ink/CanvasStrokeLayer.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../features/editor/canvas/ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](../features/editor/canvas/ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](../features/editor/canvas/selection/CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/canvasSelection.ts`](../features/editor/canvas/selection/canvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../features/editor/canvas/selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/annotatedPdfExport.ts`](../features/editor/pdf/annotatedPdfExport.ts.md)
- [`src/frontend/features/editor/pdf/pdfInk.ts`](../features/editor/pdf/pdfInk.ts.md)
- [`src/frontend/lib/canvasExport.ts`](canvasExport.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](domain/canvasDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StrokeData`](#interface-StrokeData) | interface | ×12 | ×39 |  | `src/frontend/lib/drawing.ts:3-13` |
| [`strokePath`](#interface-strokePath) | function | ×5 | ×6 | Outline path of a committed stroke, cached per stroke object. | `src/frontend/lib/drawing.ts:73-80` |
| [`inkPoint`](#interface-inkPoint) | function | ×4 | ×4 | Stored stroke point: x/y to 0.01 units, pressure to 0.001. | `src/frontend/lib/drawing.ts:95-97` |
| [`pointsBounds`](#interface-pointsBounds) | function | ×4 | ×4 | Bounding box of `[x, y, ...]` points, or null when there are none. | `src/frontend/lib/drawing.ts:102-111` |
| [`inkOutlinePath`](#interface-inkOutlinePath) | function | ×2 | ×2 | SVG outline of a pen or highlighter stroke. | `src/frontend/lib/drawing.ts:64-66` |
| [`penPressure`](#interface-penPressure) | function | ×2 | ×2 | Pen pressure of a pointer event, with a mid value for mice and pens that report none. | `src/frontend/lib/drawing.ts:83-85` |
| [`pointInPolygon`](#interface-pointInPolygon) | function | ×2 | ×2 | Ray-casting point-in-polygon test, used by the lasso selection tools. | `src/frontend/lib/drawing.ts:16-24` |
| [`Bounds`](#interface-Bounds) | interface | ×1 | ×2 |  | `src/frontend/lib/drawing.ts:99` |
| [`STROKE_OPTIONS`](#interface-STROKE_OPTIONS) | constant | ×1 | ×1 |  | `src/frontend/lib/drawing.ts:26-31` |
| [`strokeOutlinePath`](#interface-strokeOutlinePath) | function | ×1 | ×2 | SVG path of a freehand stroke's outline. Returns "" when the stroke is too short to outline. | `src/frontend/lib/drawing.ts:59-61` |

<a id="interface-StrokeData"></a>

**`StrokeData`** · `src/frontend/lib/drawing.ts:3-13` · interface · ×12 files · ×39 uses

```ts
export interface StrokeData
```

<a id="interface-strokePath"></a>

**`strokePath`** · `src/frontend/lib/drawing.ts:73-80` · function · ×5 files · ×6 uses

```ts
export function strokePath(stroke: StrokeData): string
```

Outline path of a committed stroke, cached per stroke object.

<a id="interface-inkPoint"></a>

**`inkPoint`** · `src/frontend/lib/drawing.ts:95-97` · function · ×4 files · ×4 uses

```ts
export function inkPoint(x: number, y: number, pressure: number): number[]
```

Stored stroke point: x/y to 0.01 units, pressure to 0.001.

- Below 0.03 screen px at max zoom, the outline path is drawn at 0.01 anyway
- Full float64 digits made ink about 3× larger to store, send and parse

<a id="interface-pointsBounds"></a>

**`pointsBounds`** · `src/frontend/lib/drawing.ts:102-111` · function · ×4 files · ×4 uses

```ts
export function pointsBounds(points: Iterable<readonly number[]>): Bounds | null
```

Bounding box of `[x, y, ...]` points, or null when there are none.

<a id="interface-inkOutlinePath"></a>

**`inkOutlinePath`** · `src/frontend/lib/drawing.ts:64-66` · function · ×2 files · ×2 uses

```ts
export function inkOutlinePath(points: number[][], size: number, highlight: boolean): string
```

SVG outline of a pen or highlighter stroke.

<a id="interface-penPressure"></a>

**`penPressure`** · `src/frontend/lib/drawing.ts:83-85` · function · ×2 files · ×2 uses

```ts
export function penPressure(e: { pressure: number }): number
```

Pen pressure of a pointer event, with a mid value for mice and pens that report none.

<a id="interface-pointInPolygon"></a>

**`pointInPolygon`** · `src/frontend/lib/drawing.ts:16-24` · function · ×2 files · ×2 uses

```ts
export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean
```

Ray-casting point-in-polygon test, used by the lasso selection tools.

<a id="interface-Bounds"></a>

**`Bounds`** · `src/frontend/lib/drawing.ts:99` · interface · ×1 files · ×2 uses

```ts
export interface Bounds
```

<a id="interface-STROKE_OPTIONS"></a>

**`STROKE_OPTIONS`** · `src/frontend/lib/drawing.ts:26-31` · constant · ×1 files · ×1 uses

```ts
export const STROKE_OPTIONS
```

<a id="interface-strokeOutlinePath"></a>

**`strokeOutlinePath`** · `src/frontend/lib/drawing.ts:59-61` · function · ×1 files · ×2 uses

```ts
export function strokeOutlinePath(points: number[][], size: number, options: Parameters<typeof getStroke>[1] = STROKE_OPTIONS): string
```

SVG path of a freehand stroke's outline. Returns "" when the stroke is too short to outline.
