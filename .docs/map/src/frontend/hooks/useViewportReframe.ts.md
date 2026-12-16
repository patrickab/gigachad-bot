# `src/frontend/hooks/useViewportReframe.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../lib/domain/viewport.ts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceCamera.ts`](../features/editor/architecture/useSurfaceCamera.ts.md)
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
