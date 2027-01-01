# `src/frontend/features/editor/canvas/selection/useRubberBand.ts`

Switches the canvas between drawing, lasso selection and screenshot, and tracks the shape being dragged.

The tool can be chosen in the toolbar or with the pen's side button: holding it starts a lasso on the same press, a double-click arms the screenshot.

Consumes:
- The camera's conversion from screen to canvas points

Provides:
- The pointer tool type and the active tool and band, for the editor, the toolbar and the ink layer
- The rule that the middle mouse button acts like the pen's side button

Invariants:
- Pointer handlers must ask the ref-backed check whether a band is running; the state lags behind by a render
- Finishing or cancelling a band always returns to drawing, so select and screenshot last for one drag

State:
- Tool and band per editor; the band is mirrored in a ref

Facts:
- A lasso keeps every point, a screenshot band only its first and last

## Directory

- [`src/frontend/features/editor/canvas/selection/`](../selection.md)

## Imports

- [`src/frontend/features/editor/canvas/selection/canvasSelection.ts`](canvasSelection.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolMenu.tsx`](../CanvasToolMenu.tsx.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](../ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasPointer.ts`](../useCanvasPointer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Band`](#interface-Band) | type | ×3 | ×3 | A rubber-band drag in canvas units: the lasso traces every point, the screenshot rectangle uses its first and last. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:13` |
| [`RubberBand`](#interface-RubberBand) | interface | ×2 | ×2 |  | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:20-35` |
| [`isToolButton`](#interface-isToolButton) | function | ×2 | ×3 | The middle mouse button or a pen's side button. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:16-18` |
| [`useRubberBand`](#interface-useRubberBand) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:37-99` |
| [`CanvasTool`](#interface-CanvasTool) | type | ×0 | ×0 |  | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:10` |

<a id="interface-Band"></a>

**`Band`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:13` · type · ×3 files · ×3 uses

```ts
export type Band
```

A rubber-band drag in canvas units: the lasso traces every point, the screenshot rectangle uses its first and last.

<a id="interface-RubberBand"></a>

**`RubberBand`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:20-35` · interface · ×2 files · ×2 uses

```ts
export interface RubberBand
```

<a id="interface-isToolButton"></a>

**`isToolButton`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:16-18` · function · ×2 files · ×3 uses

```ts
export function isToolButton(e: { button: number; pointerType: string }): boolean
```

The middle mouse button or a pen's side button.

<a id="interface-useRubberBand"></a>

**`useRubberBand`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:37-99` · function · ×1 files · ×1 uses

```ts
export function useRubberBand(screenToCanvas: (clientX: number, clientY: number) => [number, number]): RubberBand
```

<a id="interface-CanvasTool"></a>

**`CanvasTool`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:10` · type · ×0 files · ×0 uses

```ts
export type CanvasTool
```
