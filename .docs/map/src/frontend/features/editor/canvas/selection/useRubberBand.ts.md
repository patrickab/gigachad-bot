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
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](../ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasPointer.ts`](../useCanvasPointer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Band`](#interface-Band) | type | ×2 | ×2 | A rubber-band drag in canvas units: the lasso traces every point, the screenshot rectangle uses its first and last. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:16` |
| [`RubberBand`](#interface-RubberBand) | interface | ×2 | ×2 | The pointer tool and its band, as the editor and the ink surface use it. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:24-39` |
| [`CanvasTool`](#interface-CanvasTool) | type | ×1 | ×2 | The pointer tool: `draw` is the default; select (lasso) and screenshot are modal and exclusive. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:13` |
| [`isToolButton`](#interface-isToolButton) | function | ×1 | ×2 | The middle mouse button or a pen's side button: both drive the hold and double-click tool gestures. | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:19-21` |
| [`useRubberBand`](#interface-useRubberBand) | function | ×1 | ×1 | The pointer tool and its rubber band: a lasso (select) or a rectangle (screenshot) dragged on the canvas. The pen side… | `src/frontend/features/editor/canvas/selection/useRubberBand.ts:46-109` |

<a id="interface-Band"></a>

**`Band`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:16` · type · ×2 files · ×2 uses

```ts
export type Band
```

A rubber-band drag in canvas units: the lasso traces every point, the screenshot rectangle uses its first and last.

<a id="interface-RubberBand"></a>

**`RubberBand`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:24-39` · interface · ×2 files · ×2 uses

```ts
export interface RubberBand
```

The pointer tool and its band, as the editor and the ink surface use it.

<a id="interface-CanvasTool"></a>

**`CanvasTool`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:13` · type · ×1 files · ×2 uses

```ts
export type CanvasTool
```

The pointer tool: `draw` is the default; select (lasso) and screenshot are modal and exclusive.

<a id="interface-isToolButton"></a>

**`isToolButton`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function isToolButton(e: { button: number; pointerType: string }): boolean
```

The middle mouse button or a pen's side button: both drive the hold and double-click tool gestures.

<a id="interface-useRubberBand"></a>

**`useRubberBand`** · `src/frontend/features/editor/canvas/selection/useRubberBand.ts:46-109` · function · ×1 files · ×1 uses

```ts
export function useRubberBand(screenToCanvas: (clientX: number, clientY: number) => [number, number]): RubberBand
```

The pointer tool and its rubber band: a lasso (select) or a rectangle (screenshot) dragged on the canvas.
The pen side button picks the tool: hold activates selection and starts the lasso on the same press, a double-click activates screenshot.
Its timers are cleared on unmount.
