# `src/frontend/features/editor/canvas/camera/liveCamera.ts`

Types the drawing canvas's camera as shown in the current frame, held outside React state.

The camera is offset, zoom and whether it is moving. It lives in a store so that only its subscribers render while it moves.

Consumes:
- The shared store type

Provides:
- The type of the live camera store and of one frame

## Directory

- [`src/frontend/features/editor/canvas/camera/`](../camera.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/store.ts`](../../../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx`](CanvasDotGrid.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](CanvasMinimap.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](useCanvasCamera.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveCamera`](#interface-LiveCamera) | type | ×3 | ×4 |  | `src/frontend/features/editor/canvas/camera/liveCamera.ts:7` |
| [`CameraFrame`](#interface-CameraFrame) | interface | ×1 | ×1 |  | `src/frontend/features/editor/canvas/camera/liveCamera.ts:5` |

<a id="interface-LiveCamera"></a>

**`LiveCamera`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:7` · type · ×3 files · ×4 uses

```ts
export type LiveCamera
```

<a id="interface-CameraFrame"></a>

**`CameraFrame`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:5` · interface · ×1 files · ×1 uses

```ts
export interface CameraFrame
```
