# `src/frontend/features/editor/canvas/camera/liveCamera.ts`

The camera as shown in this frame, outside React state: only the few parts that follow every frame subscribe to it.

## Directory

- [`src/frontend/features/editor/canvas/camera/`](../camera.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx`](CanvasDotGrid.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](useCanvasCamera.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveCamera`](#interface-LiveCamera) | interface | ×2 | ×3 |  | `src/frontend/features/editor/canvas/camera/liveCamera.ts:7-11` |
| [`useLiveCamera`](#interface-useLiveCamera) | function | ×2 | ×2 | What `select` picks from the live camera; renders again only when that changes. | `src/frontend/features/editor/canvas/camera/liveCamera.ts:30-33` |
| [`createLiveCamera`](#interface-createLiveCamera) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/camera/liveCamera.ts:13-27` |

<a id="interface-LiveCamera"></a>

**`LiveCamera`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:7-11` · interface · ×2 files · ×3 uses

```ts
export interface LiveCamera
```

<a id="interface-useLiveCamera"></a>

**`useLiveCamera`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:30-33` · function · ×2 files · ×2 uses

```ts
export function useLiveCamera<T>(camera: LiveCamera, select: (frame: CameraFrame) => T): T
```

What `select` picks from the live camera; renders again only when that changes.

<a id="interface-createLiveCamera"></a>

**`createLiveCamera`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:13-27` · function · ×1 files · ×1 uses

```ts
export function createLiveCamera(initial: CameraFrame): LiveCamera
```
