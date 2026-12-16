# `src/frontend/features/editor/architecture/useSurfaceCamera.ts`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../../hooks/useViewportReframe.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSurfaceCamera`](#interface-useSurfaceCamera) | function | ×1 | ×1 | The surface's camera: fitting, wheel and pinch zoom, and keeping the view steady while the frame resizes or the host… | `src/frontend/features/editor/architecture/useSurfaceCamera.ts:11-72` |

<a id="interface-useSurfaceCamera"></a>

**`useSurfaceCamera`** · `src/frontend/features/editor/architecture/useSurfaceCamera.ts:11-72` · function · ×1 files · ×1 uses

```ts
export function useSurfaceCamera({ flow, viewportRef, onNodesChange, autoFit, hostScale, readOnly }: {
  flow: GraphFlowInstance | null
  viewportRef: RefObject<HTMLDivElement | null>
  onNodesChange: (changes: NodeChange<GraphFlowNode>[]) => void
  autoFit: boolean
  hostScale: number
  readOnly: boolean
})
```

The surface's camera: fitting, wheel and pinch zoom, and keeping the view
steady while the frame resizes or the host canvas zooms.
