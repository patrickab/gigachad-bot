# `src/frontend/features/editor/architecture/useSurfaceCamera.ts`

Controls the architecture diagram's zoom, pan and fit, and keeps the view steady when its frame changes.

Consumes:
- The React Flow instance, and the zoom of the canvas that embeds the diagram

Provides:
- Fit to view, wheel zoom and two-finger pinch and pan
- A view that keeps its centre when the frame resizes or the host canvas zooms

Invariants:
- The pinch zoom range must match the surface's React Flow limits: 0.2 to 2 times the host scale
- Any user action on the camera must report itself, otherwise automatic refitting moves the view under the user

State:
- Whether the camera still follows the fit; turned off by the user, on again when the host maximizes the window

Facts:
- Until the user takes the camera it refits as cards settle, since they measure and grow after the first fit
- The refit on maximizing waits two frames, for the host's layout and then React Flow's own size observer
- Wheel zoom applies to read-only diagrams too; only the pinch falls back to React Flow there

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
