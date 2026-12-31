# `src/frontend/features/editor/canvas/camera`

Pan and zoom of the drawing canvas, with the dotted background grid that moves along.

Everything on a canvas, except a window shown fullscreen, is placed through the zoom and offset kept here, and pointer positions are converted to canvas points here. The view belongs to the open canvas on this device: it is lost when the canvas closes and is never written to the document; a view saved in an older document only serves as the starting point. While the view moves, `useCanvasCamera.ts` moves and stretches the drawn ink and windows as finished pictures, and lays them out anew once it has settled, or sooner when they were stretched too far or the drawn ink no longer covers the view; `liveCamera.ts` tells the few parts that follow every frame, such as the grid, where the view is. A canvas nested in another one multiplies its own zoom with its host's. Wheel and pinch over the content of one of the canvas's own attachment windows are left to that window; over its title bar they zoom the canvas.

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`CanvasDotGrid.tsx`](camera/CanvasDotGrid.tsx.md)   | The dotted background grid that moves and scales with the canvas. |
| [`CanvasMinimap.tsx`](camera/CanvasMinimap.tsx.md)   | The overview in the canvas's corner: all content, with the visible part framed. A press or drag on it moves there. |
| [`liveCamera.ts`](camera/liveCamera.ts.md)           | Types the drawing canvas's camera as shown in the current frame, held outside React state. |
| [`useCanvasCamera.ts`](camera/useCanvasCamera.ts.md) | Pan and zoom of one desktop canvas by wheel, pointer drag and touch, and conversion from screen to canvas points. |

## Imports from

- [`src/frontend/components/diagram/`](../../../components/diagram.md)
- [`src/frontend/features/editor/canvas/attachments/`](attachments.md)
- [`src/frontend/features/editor/canvas/ink/`](ink.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDotGrid`](camera/CanvasDotGrid.tsx.md#interface-CanvasDotGrid) | function | ×1 | ×1 | Faint at rest, stronger while the canvas moves or is `active`, i.e. drawn on. | `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx:13-39` |
| [`CanvasMinimap`](camera/CanvasMinimap.tsx.md#interface-CanvasMinimap) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx:26-28` |
| [`INK_MARGIN`](camera/useCanvasCamera.ts.md#interface-INK_MARGIN) | constant | ×1 | ×8 | How far the ink is drawn beyond each edge of the view, in screen px at the last layout. | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:23` |
| [`LiveCamera`](camera/liveCamera.ts.md#interface-LiveCamera) | type | ×1 | ×2 |  | `src/frontend/features/editor/canvas/camera/liveCamera.ts:7` |
| [`useCanvasCamera`](camera/useCanvasCamera.ts.md#interface-useCanvasCamera) | function | ×1 | ×1 | Pan/zoom state of one canvas. `scale` is the on-screen scale, the host's zoom included. | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:40-201` |

**`CanvasDotGrid`** · `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx:13-39` · function · ×1 files · ×1 uses

```tsx
export function CanvasDotGrid({ camera, active }: { camera: LiveCamera; active: boolean })
```

Faint at rest, stronger while the canvas moves or is `active`, i.e. drawn on.

**`CanvasMinimap`** · `src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx:26-28` · function · ×1 files · ×1 uses

```tsx
export function CanvasMinimap(props: CanvasMinimapProps)
```

**`INK_MARGIN`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:23` · constant · ×1 files · ×8 uses

```ts
export const INK_MARGIN
```

How far the ink is drawn beyond each edge of the view, in screen px at the last layout.

**`LiveCamera`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:7` · type · ×1 files · ×2 uses

```ts
export type LiveCamera
```

**`useCanvasCamera`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:40-201` · function · ×1 files · ×1 uses

```ts
export function useCanvasCamera(containerRef: RefObject<HTMLDivElement | null>, { viewport, hostScale, depth }: CanvasCameraOptions)
```

Pan/zoom state of one canvas. `scale` is the on-screen scale, the host's zoom included.

- While the camera moves nothing renders: `scale` and `offset` follow once it has settled
- In a gesture read `scaleRef`, `offsetRef` or `liveCamera`, which hold the camera as shown
