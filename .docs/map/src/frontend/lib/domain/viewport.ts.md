# `src/frontend/lib/domain/viewport.ts`

Camera maths for zoomable, pannable surfaces: converting between screen and world points, zooming and resizing

A view can be described by the world point at its centre (camera) or by the screen position of the world's origin (offset). This file converts between the two and keeps the right point in place while zooming or resizing.

Consumes:
- Screen points relative to the viewport's top-left corner, and the viewport's size

Provides:
- Zooming that keeps the point under the cursor, or the viewport's centre, fixed
- A resize that keeps the same world point centred, so an embedded canvas magnifies with its host

Invariants:
- Scale must not be 0: the conversions divide by it

Facts:
- Zooming at the cursor without a cursor position zooms at the centre instead
- The scale is not limited here: callers set their own bounds

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ViewportSize`](#interface-ViewportSize) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/viewport.ts:3-6` |
| [`offsetToCamera`](#interface-offsetToCamera) | function | ×2 | ×4 | Inverse of `cameraToOffset` at a given scale. | `src/frontend/lib/domain/viewport.ts:25-31` |
| [`ZoomAnchor`](#interface-ZoomAnchor) | type | ×1 | ×1 |  | `src/frontend/lib/domain/viewport.ts:14` |
| [`cameraToOffset`](#interface-cameraToOffset) | function | ×1 | ×3 | Screen offset of the world origin for a camera centered on `centerX/centerY`. | `src/frontend/lib/domain/viewport.ts:17-22` |
| [`reframeCamera`](#interface-reframeCamera) | function | ×1 | ×1 | Carry a view across a frame resize and an optional host zoom `factor`. The world point at the frame center stays… | `src/frontend/lib/domain/viewport.ts:63-67` |
| [`zoomCamera`](#interface-zoomCamera) | function | ×1 | ×2 | Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. | `src/frontend/lib/domain/viewport.ts:42-58` |
| [`InfiniteViewportCamera`](#interface-InfiniteViewportCamera) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/viewport.ts:8-12` |
| [`screenToWorld`](#interface-screenToWorld) | function | ×0 | ×0 |  | `src/frontend/lib/domain/viewport.ts:33-39` |

<a id="interface-ViewportSize"></a>

**`ViewportSize`** · `src/frontend/lib/domain/viewport.ts:3-6` · interface · ×3 files · ×5 uses

```ts
export interface ViewportSize
```

<a id="interface-offsetToCamera"></a>

**`offsetToCamera`** · `src/frontend/lib/domain/viewport.ts:25-31` · function · ×2 files · ×4 uses

```ts
export function offsetToCamera(offset: Point, scale: number, viewport: ViewportSize): InfiniteViewportCamera
```

Inverse of `cameraToOffset` at a given scale.

<a id="interface-ZoomAnchor"></a>

**`ZoomAnchor`** · `src/frontend/lib/domain/viewport.ts:14` · type · ×1 files · ×1 uses

```ts
export type ZoomAnchor
```

<a id="interface-cameraToOffset"></a>

**`cameraToOffset`** · `src/frontend/lib/domain/viewport.ts:17-22` · function · ×1 files · ×3 uses

```ts
export function cameraToOffset(camera: InfiniteViewportCamera, viewport: ViewportSize): Point
```

Screen offset of the world origin for a camera centered on `centerX/centerY`.

<a id="interface-reframeCamera"></a>

**`reframeCamera`** · `src/frontend/lib/domain/viewport.ts:63-67` · function · ×1 files · ×1 uses

```ts
export function reframeCamera(offset: Point, scale: number, previous: ViewportSize, next: ViewportSize, factor = 1): { offset: Point, scale: number }
```

Carry a view across a frame resize and an optional host zoom `factor`. The world
point at the frame center stays centered, so an embedded canvas magnifies with its
host while still showing the same view.

<a id="interface-zoomCamera"></a>

**`zoomCamera`** · `src/frontend/lib/domain/viewport.ts:42-58` · function · ×1 files · ×2 uses

```ts
export function zoomCamera(
  camera: InfiniteViewportCamera,
  factor: number,
  viewport: ViewportSize,
  anchor: ZoomAnchor,
  cursor?: Point,
): InfiniteViewportCamera
```

Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen.

<a id="interface-InfiniteViewportCamera"></a>

**`InfiniteViewportCamera`** · `src/frontend/lib/domain/viewport.ts:8-12` · interface · ×0 files · ×0 uses

```ts
export interface InfiniteViewportCamera
```

<a id="interface-screenToWorld"></a>

**`screenToWorld`** · `src/frontend/lib/domain/viewport.ts:33-39` · function · ×0 files · ×0 uses

```ts
export function screenToWorld(point: Point, camera: InfiniteViewportCamera, viewport: ViewportSize): Point
```
