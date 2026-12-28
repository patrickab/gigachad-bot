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

- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](useCanvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](useRubberBand.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Poly`](#interface-Poly) | type | ×3 | ×5 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:5` |
| [`SelBox`](#interface-SelBox) | interface | ×2 | ×3 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:4` |
| [`polyBounds`](#interface-polyBounds) | function | ×1 | ×2 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:11-14` |
| [`resizeBox`](#interface-resizeBox) | function | ×1 | ×1 | The minimum keeps the box from collapsing, which would scale by infinity, or flipping | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:17-19` |
| [`scalePoly`](#interface-scalePoly) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:29-31` |
| [`scaleStroke`](#interface-scaleStroke) | function | ×1 | ×2 | The stroke's width stays: squeezing a drawing must not thin the pen that drew it | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:34-36` |
| [`strokesInLasso`](#interface-strokesInLasso) | function | ×1 | ×1 | Ids of the strokes that lie mostly inside `lasso`. | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:61-63` |

<a id="interface-Poly"></a>

**`Poly`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:5` · type · ×3 files · ×5 uses

```ts
export type Poly
```

<a id="interface-SelBox"></a>

**`SelBox`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:4` · interface · ×2 files · ×3 uses

```ts
export interface SelBox
```

<a id="interface-polyBounds"></a>

**`polyBounds`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:11-14` · function · ×1 files · ×2 uses

```ts
export function polyBounds(poly: Poly): SelBox | null
```

<a id="interface-resizeBox"></a>

**`resizeBox`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function resizeBox(b: SelBox, dx: number, dy: number): SelBox
```

The minimum keeps the box from collapsing, which would scale by infinity, or flipping

<a id="interface-scalePoly"></a>

**`scalePoly`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function scalePoly(poly: Poly, from: SelBox, to: SelBox): Poly
```

<a id="interface-scaleStroke"></a>

**`scaleStroke`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:34-36` · function · ×1 files · ×2 uses

```ts
export function scaleStroke(stroke: StrokeData, points: number[][], from: SelBox, to: SelBox): StrokeData
```

The stroke's width stays: squeezing a drawing must not thin the pen that drew it

<a id="interface-strokesInLasso"></a>

**`strokesInLasso`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:61-63` · function · ×1 files · ×1 uses

```ts
export function strokesInLasso(strokes: StrokeData[], lasso: Poly): Set<string>
```

Ids of the strokes that lie mostly inside `lasso`.
