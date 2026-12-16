# `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/camera/`](../camera.md)

## Imports

- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../attachments/canvasTransfer.ts.md)
- [`src/frontend/hooks/useDebouncedValue.ts`](../../../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../../../hooks/useViewportReframe.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../../../lib/domain/viewport.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasCamera`](#interface-useCanvasCamera) | function | ×1 | ×1 | Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom times its host's. Every… | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:39-225` |

<a id="interface-useCanvasCamera"></a>

**`useCanvasCamera`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:39-225` · function · ×1 files · ×1 uses

```ts
export function useCanvasCamera(containerRef: RefObject<HTMLDivElement | null>, { viewport, hostScale, depth }: CanvasCameraOptions)
```

Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom
times its host's. Every camera write goes through one setter that keeps refs and state in step.

- A wheel zoom glides to its target and a flicked pan coasts to a stop, both instant with reduced motion
- Any new gesture takes over from a glide or coast still running
