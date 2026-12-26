# `src/frontend/components/diagram/DiagramSurface.tsx`

The canvas every diagram is drawn on: the app's one mount of React Flow, with its look, gestures and view controls.

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/DiagramSurface.css`](DiagramSurface.css.md)
- [`src/frontend/components/diagram/useDiagramDetail.ts`](useDiagramDetail.ts.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/IconButton.tsx`](../ui/IconButton.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramSurface`](#interface-DiagramSurface) | function | ×2 | ×3 | A diagram on a canvas to pan and zoom; fills its parent's box. | `src/frontend/components/diagram/DiagramSurface.tsx:69-131` |
| [`DiagramSurfaceHandle`](#interface-DiagramSurfaceHandle) | interface | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramSurface.tsx:25-37` |
| [`DiagramSurfaceProps`](#interface-DiagramSurfaceProps) | interface | ×0 | ×0 | React Flow's own props, such as its editing handlers, pass through unchanged. | `src/frontend/components/diagram/DiagramSurface.tsx:47-66` |

<a id="interface-DiagramSurface"></a>

**`DiagramSurface`** · `src/frontend/components/diagram/DiagramSurface.tsx:69-131` · function · ×2 files · ×3 uses

```tsx
export function DiagramSurface<FlowNode extends Node, FlowEdge extends Edge>({
  nodes, edges, mode, framing, autoFit = false, hostScale, label, toolbar, children, ref, onNodesChange, ...flowProps
}: DiagramSurfaceProps<FlowNode, FlowEdge>)
```

A diagram on a canvas to pan and zoom; fills its parent's box.

<a id="interface-DiagramSurfaceHandle"></a>

**`DiagramSurfaceHandle`** · `src/frontend/components/diagram/DiagramSurface.tsx:25-37` · interface · ×2 files · ×2 uses

```tsx
export interface DiagramSurfaceHandle<FlowNode extends Node = Node, FlowEdge extends Edge = Edge>
```

<a id="interface-DiagramSurfaceProps"></a>

**`DiagramSurfaceProps`** · `src/frontend/components/diagram/DiagramSurface.tsx:47-66` · interface · ×0 files · ×0 uses

```tsx
export interface DiagramSurfaceProps<FlowNode extends Node, FlowEdge extends Edge> extends Omit<ReactFlowProps<FlowNode, FlowEdge>, SurfaceOwnedProps>
```

React Flow's own props, such as its editing handlers, pass through unchanged.
