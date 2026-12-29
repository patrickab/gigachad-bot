# `src/frontend/features/editor/canvas/camera/liveCamera.ts`

The camera as shown in this frame, outside React state, so that only its subscribers render while it moves.

## Directory

- [`src/frontend/features/editor/canvas/camera/`](../camera.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/store.ts`](../../../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx`](CanvasDotGrid.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](useCanvasCamera.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveCamera`](#interface-LiveCamera) | type | ×2 | ×3 |  | `src/frontend/features/editor/canvas/camera/liveCamera.ts:7` |
| [`CameraFrame`](#interface-CameraFrame) | interface | ×1 | ×1 |  | `src/frontend/features/editor/canvas/camera/liveCamera.ts:5` |

<a id="interface-LiveCamera"></a>

**`LiveCamera`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:7` · type · ×2 files · ×3 uses

```ts
export type LiveCamera
```

<a id="interface-CameraFrame"></a>

**`CameraFrame`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:5` · interface · ×1 files · ×1 uses

```ts
export interface CameraFrame
```
