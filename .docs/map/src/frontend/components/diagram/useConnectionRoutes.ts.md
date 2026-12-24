# `src/frontend/components/diagram/useConnectionRoutes.ts`

Routes a diagram's connections around its cards, skipping the work while nothing moved, as it can take seconds.

It decides when the routing library (libavoid) runs and on which cards. One way in serves editable diagrams with live, draggable cards; the other serves read-only diagrams whose connections stay within one frame, and routes each frame by itself.

Consumes:
- The router of `lib/domain/edgeRouting`, which loads asynchronously and can fail to load
- Nodes in the order parents before children, as `nestedNodes` gives them

Provides:
- For editable diagrams: routes, the points where connections meet their cards, and the cards in absolute coordinates
- For read-only diagrams: left-to-right routes per connection in absolute coordinates

Invariants:
- Children must come after their parents in the node list, else a dragged frame's contents are not recognised as moving
- In the frame variant a connection joins two cards of the same frame; it is filed under its target's frame

State:
- The cards as they were before a drag, and in the frame variant the last result per frame, both in component state

Facts:
- During a drag only connections of the dragged cards are routed; the full routing runs once when the drag ends
- Inputs are compared by their JSON content, because React Flow hands over new node objects even for a selection click
- Until the router has loaded, editable diagrams get no routes but the meeting points, and frame routes fall back to unrouted connections
- Frame routes are kept relative to their frame, so a frame that moves as a whole is not routed again
- Invisible walls behind the last target and above and below a frame's cards keep routes inside the frame and off its header; the outermost cards get only the wall behind the targets

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](nestedNodes.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](../../features/editor/architecture/useEdgeGeometry.ts.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](../../features/pi/planGraph/PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useConnectionRoutes`](#interface-useConnectionRoutes) | function | ×1 | ×1 | Where the connections between the live flow nodes run. The arguments may be new objects on every render. | `src/frontend/components/diagram/useConnectionRoutes.ts:67-92` |
| [`useFrameRoutes`](#interface-useFrameRoutes) | function | ×1 | ×1 | Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates. | `src/frontend/components/diagram/useConnectionRoutes.ts:149-171` |
| [`ConnectionRoutes`](#interface-ConnectionRoutes) | interface | ×0 | ×0 |  | `src/frontend/components/diagram/useConnectionRoutes.ts:25-32` |
| [`DiagramConnection`](#interface-DiagramConnection) | interface | ×0 | ×0 |  | `src/frontend/components/diagram/useConnectionRoutes.ts:15-21` |

<a id="interface-useConnectionRoutes"></a>

**`useConnectionRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:67-92` · function · ×1 files · ×1 uses

```ts
export function useConnectionRoutes(nodes: readonly RoutableNode[], connections: readonly DiagramConnection[]): ConnectionRoutes
```

Where the connections between the live flow nodes run. The arguments may be new objects on every render.

<a id="interface-useFrameRoutes"></a>

**`useFrameRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:149-171` · function · ×1 files · ×1 uses

```ts
export function useFrameRoutes(cards: readonly NestableCard[], connections: readonly DiagramConnection[], framePadding: number): Routes
```

Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates.

- An open frame is an obstacle like any card for its siblings; its contents are routed apart
- Routes are kept relative to their frame, so a frame that moves as a whole is not routed again
- `framePadding`: the free space above and below a frame's contents, which its routes may use but not leave
- Until the router has loaded, connections run straight to their cards

<a id="interface-ConnectionRoutes"></a>

**`ConnectionRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:25-32` · interface · ×0 files · ×0 uses

```ts
export interface ConnectionRoutes
```

<a id="interface-DiagramConnection"></a>

**`DiagramConnection`** · `src/frontend/components/diagram/useConnectionRoutes.ts:15-21` · interface · ×0 files · ×0 uses

```ts
export interface DiagramConnection
```
