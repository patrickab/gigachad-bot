# `src/frontend/components/diagram/useSurfaceCamera.ts`

Controls the view of a React Flow diagram: when it refits, how it zooms, and what stays centred on resize.

React Flow, the library that draws the diagrams, keeps the current view itself but fits it before cards have their final size and pins it to the top-left corner. This hook corrects both and adds the pinch gesture the app's canvases share.

Consumes:
- The React Flow instance, null until the diagram is ready
- The host's scale, when the diagram sits inside a canvas that zooms

Provides:
- An animated fit, wheel zoom around the centre and two-finger pinch and pan
- A view that keeps its centre when the frame resizes or the host canvas zooms
- The diagrams' zoom range at a host scale of 1

Invariants:
- The host must give React Flow these zoom limits times the host scale: the wheel zoom relies on React Flow's limits, only the pinch clamps here
- The host must report each camera move of the user through `takeCamera`, else the next size change refits over it

State:
- Whether the view still follows the fit, in a ref: true until the user moves the camera, true again when `autoFit` turns on

Facts:
- While the view follows the fit, a change of card sizes refits it 120 ms after the last one, since cards measure and grow after the first fit
- Turning `autoFit` on waits two animation frames, so that React Flow has picked up the host's new size
- The refit effect leaves out its other dependencies on purpose: it runs when `autoFit` changes, not when the instance does
- A read-only diagram leaves the pinch to React Flow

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
