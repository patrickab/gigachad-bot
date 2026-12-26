# `src/frontend/hooks/useViewportReframe.ts`

React hook that keeps a canvas view centred on the same point when its frame resizes or its host zooms

A canvas can be embedded in another zoomable canvas. When its frame changes size, or the host's zoom changes, this hook recomputes the camera so the content at the centre stays there.

Consumes:
- The shared camera maths for reprojecting a viewport from one size to another

Provides:
- The caller gets the new offset and scale together with the frame size they were computed for

Invariants:
- Host zoom is applied in a layout effect, before the resize observer sees the frame the host resized, so the resize is not applied twice

State:
- The frame size the current camera was set for and the last host zoom, both in refs

Facts:
- While not ready a host zoom change is recorded but not applied to the camera
- A frame coming from zero size moves the camera unless the caller asks to skip that case

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../lib/domain/viewport.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useViewportReframe`](#interface-useViewportReframe) | function | ×3 | ×3 | Keep the world point at the center of a top-left pinned viewport centered while its frame resizes, and magnify it with… | `src/frontend/hooks/useViewportReframe.ts:28-61` |

<a id="interface-useViewportReframe"></a>

**`useViewportReframe`** · `src/frontend/hooks/useViewportReframe.ts:28-61` · function · ×3 files · ×3 uses

```ts
export function useViewportReframe(ref: RefObject<HTMLElement | null>, { hostScale, ready, read, write, skipFromEmpty = false }: ReframeOptions): void
```

Keep the world point at the center of a top-left pinned viewport centered while its frame resizes, and magnify it with the host's zoom.

- Both re-project from the frame size the current camera was set for, which this hook records
- Host zoom runs in a layout effect, before the `ResizeObserver` sees the frame its host already resized, so the resize is not applied twice
