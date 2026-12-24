# `src/frontend/components/diagram/useSurfaceCamera.ts`

The camera of a diagram drawn with React Flow. React Flow keeps the viewport; this decides when to refit, zoom and…

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](../../features/pi/planGraph/PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_ZOOM`](#interface-MAX_ZOOM) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:11` |
| [`MIN_ZOOM`](#interface-MIN_ZOOM) | constant | ×2 | ×2 | The zoom range at a host scale of 1; ReactFlow's minZoom and maxZoom are these times `hostScale`. | `src/frontend/components/diagram/useSurfaceCamera.ts:10` |
| [`useSurfaceCamera`](#interface-useSurfaceCamera) | function | ×1 | ×1 | The surface's camera: fitting, wheel and pinch zoom, and keeping the view steady while the frame resizes or the host… | `src/frontend/components/diagram/useSurfaceCamera.ts:18-78` |

<a id="interface-MAX_ZOOM"></a>

**`MAX_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:11` · constant · ×2 files · ×2 uses

```ts
export const MAX_ZOOM
```

<a id="interface-MIN_ZOOM"></a>

**`MIN_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:10` · constant · ×2 files · ×2 uses

```ts
export const MIN_ZOOM
```

The zoom range at a host scale of 1; ReactFlow's minZoom and maxZoom are these times `hostScale`.

<a id="interface-useSurfaceCamera"></a>

**`useSurfaceCamera`** · `src/frontend/components/diagram/useSurfaceCamera.ts:18-78` · function · ×1 files · ×1 uses

```ts
export function useSurfaceCamera<FlowNode extends Node, FlowEdge extends Edge>({ flow, viewportRef, onNodesChange, autoFit, hostScale, readOnly }: {
  flow: ReactFlowInstance<FlowNode, FlowEdge> | null
  viewportRef: RefObject<HTMLDivElement | null>
  onNodesChange: (changes: NodeChange<FlowNode>[]) => void
  autoFit: boolean
  hostScale: number
  readOnly: boolean
})
```

The surface's camera: fitting, wheel and pinch zoom, and keeping the view
steady while the frame resizes or the host canvas zooms. Read-only leaves the
pinch to React Flow (`zoomOnPinch`).
