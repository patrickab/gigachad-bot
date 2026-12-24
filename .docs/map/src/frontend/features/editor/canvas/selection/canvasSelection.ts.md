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
| [`Poly`](#interface-Poly) | type | ×3 | ×5 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:8` |
| [`SelBox`](#interface-SelBox) | interface | ×2 | ×3 | The lasso keeps its freehand shape — that outline is what you drag to move, and it deforms along with the ink when… | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:7` |
| [`polyBounds`](#interface-polyBounds) | function | ×1 | ×2 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:13-16` |
| [`resizeBox`](#interface-resizeBox) | function | ×1 | ×1 | The bottom-right handle: top-left stays put, both axes scale independently. Clamped to SELECTION_MIN so the shape can't… | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:20-22` |
| [`scalePoly`](#interface-scalePoly) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:33-35` |
| [`scaleStroke`](#interface-scaleStroke) | function | ×1 | ×2 | Rewrite a stroke's geometry from one selection box into another. `width` is carried over deliberately untouched:… | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:39-41` |
| [`strokesInLasso`](#interface-strokesInLasso) | function | ×1 | ×1 | Ids of the strokes a finished lasso loop mostly covers — full enclosure meant a stroke poking one pixel out was… | `src/frontend/features/editor/canvas/selection/canvasSelection.ts:47-55` |

<a id="interface-Poly"></a>

**`Poly`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:8` · type · ×3 files · ×5 uses

```ts
export type Poly
```

<a id="interface-SelBox"></a>

**`SelBox`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:7` · interface · ×2 files · ×3 uses

```ts
export interface SelBox
```

The lasso keeps its freehand shape — that outline is what you drag to move, and it
deforms along with the ink when scaled. A single handle at the shape's bottom-right
resizes diagonally, anchored at the top-left. Stroke `width` is never touched by a
scale — squeezing a drawing must not thin the pen that drew it.

<a id="interface-polyBounds"></a>

**`polyBounds`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:13-16` · function · ×1 files · ×2 uses

```ts
export function polyBounds(poly: Poly): SelBox | null
```

<a id="interface-resizeBox"></a>

**`resizeBox`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function resizeBox(b: SelBox, dx: number, dy: number): SelBox
```

The bottom-right handle: top-left stays put, both axes scale independently. Clamped to
SELECTION_MIN so the shape can't collapse (zero width ⇒ infinite scale factor) or flip.

<a id="interface-scalePoly"></a>

**`scalePoly`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function scalePoly(poly: Poly, from: SelBox, to: SelBox): Poly
```

<a id="interface-scaleStroke"></a>

**`scaleStroke`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:39-41` · function · ×1 files · ×2 uses

```ts
export function scaleStroke(stroke: StrokeData, points: number[][], from: SelBox, to: SelBox): StrokeData
```

Rewrite a stroke's geometry from one selection box into another. `width` is carried
over deliberately untouched: squeezing a drawing must not thin the pen that drew it.

<a id="interface-strokesInLasso"></a>

**`strokesInLasso`** · `src/frontend/features/editor/canvas/selection/canvasSelection.ts:47-55` · function · ×1 files · ×1 uses

```ts
export function strokesInLasso(strokes: StrokeData[], lasso: Poly): Set<string>
```

Ids of the strokes a finished lasso loop mostly covers — full enclosure meant a stroke
poking one pixel out was silently missed.
ponytail: coverage is measured on the raw sample points, so a 2-point straightened
line still effectively needs both ends inside; resample if that ever bites.
