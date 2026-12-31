# `src/frontend/features/editor/canvas/selection/canvasSelection.ts`

Geometry of the ink selection: which strokes a lasso catches and how they move and scale.

Provides:
- Picks strokes with more than 60 percent of their points inside the lasso, so one slightly poking out is not missed
- Maps strokes and the lasso outline from one box into another, used for moving as well as resizing

Invariants:
- Scaling never changes a stroke's width: squeezing a drawing must not thin the pen
- A resized box stays at least 24 canvas units per side, so it can neither collapse nor flip

Facts:
- Coverage counts recorded points, so a straightened line with two points needs both ends inside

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
| [`scaleDrawn`](#interface-scaleDrawn) | function | ×1 | ×2 | The strokes and shapes with those that `originals` holds placed as their original, scaled from one box to the other. | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:86-99` |
| [`scalePoly`](#interface-scalePoly) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:31-33` |
| [`shapesInLasso`](#interface-shapesInLasso) | function | ×1 | ×1 | Ids of the shapes whose outline lies mostly inside `lasso`. | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:81-83` |
| [`strokesInLasso`](#interface-strokesInLasso) | function | ×1 | ×1 | Ids of the strokes that lie mostly inside `lasso`. | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:76-78` |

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

**`scaleDrawn`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:86-99` · function · ×1 files · ×2 uses

```ts
export function scaleDrawn({ strokes, shapes }: Pick<CanvasDrawing, "strokes" | "shapes">, originals: CanvasDrawing, from: SelBox, to: SelBox): Pick<CanvasDrawing, "strokes" | "shapes">
```

The strokes and shapes with those that `originals` holds placed as their original, scaled from one box to the other.

<a id="interface-scalePoly"></a>

**`scalePoly`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function scalePoly(poly: Poly, from: SelBox, to: SelBox): Poly
```

<a id="interface-shapesInLasso"></a>

**`shapesInLasso`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function shapesInLasso(shapes: CanvasShape[], lasso: Poly): Set<string>
```

Ids of the shapes whose outline lies mostly inside `lasso`.

<a id="interface-strokesInLasso"></a>

**`strokesInLasso`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function strokesInLasso(strokes: StrokeData[], lasso: Poly): Set<string>
```

Ids of the strokes that lie mostly inside `lasso`.
