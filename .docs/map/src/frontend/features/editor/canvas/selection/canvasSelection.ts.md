# `src/frontend/features/editor/canvas/selection/canvasSelection.ts`

Geometry of the lasso selection: which strokes and diagram shapes a lasso catches and how they move and scale.

Consumes:
- Point, bounds and polygon helpers of the drawing code
- The outline points and minimum size of diagram shapes

Provides:
- Picks strokes, and shapes by their outline, with more than 60 percent of the drawn length inside the lasso, so one slightly poking out is not missed
- Maps strokes, shapes and the lasso outline from one box into another, used for moving as well as resizing

Invariants:
- Scaling never changes a stroke's width: squeezing a drawing must not thin the pen
- A resized box stays at least 24 canvas units per side, so it can neither collapse nor flip
- Scaling does not shrink a shape below its minimum size; one already below it keeps its size when only moved

Facts:
- Coverage is measured along the line's length by sampling, not by counting recorded points; a line without length counts by its first point
- A line whose bounds miss the lasso's bounds is rejected without the costly measuring
- Selected strokes and shapes are placed from their originals at the start of the drag, not from the previous step

## Directory

- [`src/frontend/features/editor/canvas/selection/`](../selection.md)

## Imports

- [`src/frontend/lib/diagramDrawing.ts`](../../../../lib/diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](useCanvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](useRubberBand.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Poly`](#interface-Poly) | type | ×3 | ×5 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:7` |
| [`SelBox`](#interface-SelBox) | interface | ×2 | ×3 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:6` |
| [`polyBounds`](#interface-polyBounds) | function | ×1 | ×2 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:13-16` |
| [`resizeBox`](#interface-resizeBox) | function | ×1 | ×1 | The minimum keeps the box from collapsing, which would scale by infinity, or flipping | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:19-21` |
| [`scaleDrawn`](#interface-scaleDrawn) | function | ×1 | ×2 | The strokes and shapes with those that `originals` holds placed as their original, scaled from one box to the other. | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:109-118` |
| [`scalePoly`](#interface-scalePoly) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:31-33` |
| [`scaleShapes`](#interface-scaleShapes) | function | ×1 | ×1 | The shapes with those among `originals` placed as their original, scaled from one box to the other. | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:100-106` |
| [`shapesInLasso`](#interface-shapesInLasso) | function | ×1 | ×1 | Ids of the shapes whose outline lies mostly inside `lasso`. | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:90-97` |
| [`strokesInLasso`](#interface-strokesInLasso) | function | ×1 | ×1 | Ids of the strokes that lie mostly inside `lasso`. | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:84-87` |

<a id="interface-Poly"></a>

**`Poly`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:7` · type · ×3 files · ×5 uses

```ts
export type Poly
```

<a id="interface-SelBox"></a>

**`SelBox`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:6` · interface · ×2 files · ×3 uses

```ts
export interface SelBox
```

<a id="interface-polyBounds"></a>

**`polyBounds`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:13-16` · function · ×1 files · ×2 uses

```ts
export function polyBounds(poly: Poly): SelBox | null
```

<a id="interface-resizeBox"></a>

**`resizeBox`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function resizeBox(b: SelBox, dx: number, dy: number): SelBox
```

The minimum keeps the box from collapsing, which would scale by infinity, or flipping

<a id="interface-scaleDrawn"></a>

**`scaleDrawn`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:109-118` · function · ×1 files · ×2 uses

```ts
export function scaleDrawn({ strokes, shapes }: Pick<CanvasDrawing, "strokes" | "shapes">, originals: CanvasDrawing, from: SelBox, to: SelBox): Pick<CanvasDrawing, "strokes" | "shapes">
```

The strokes and shapes with those that `originals` holds placed as their original, scaled from one box to the other.

<a id="interface-scalePoly"></a>

**`scalePoly`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function scalePoly(poly: Poly, from: SelBox, to: SelBox): Poly
```

<a id="interface-scaleShapes"></a>

**`scaleShapes`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:100-106` · function · ×1 files · ×1 uses

```ts
export function scaleShapes(shapes: CanvasShape[], originals: CanvasShape[], from: SelBox, to: SelBox): CanvasShape[]
```

The shapes with those among `originals` placed as their original, scaled from one box to the other.

<a id="interface-shapesInLasso"></a>

**`shapesInLasso`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:90-97` · function · ×1 files · ×1 uses

```ts
export function shapesInLasso(shapes: CanvasShape[], lasso: Poly): Set<string>
```

Ids of the shapes whose outline lies mostly inside `lasso`.

<a id="interface-strokesInLasso"></a>

**`strokesInLasso`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:84-87` · function · ×1 files · ×1 uses

```ts
export function strokesInLasso(strokes: StrokeData[], lasso: Poly): Set<string>
```

Ids of the strokes that lie mostly inside `lasso`.
