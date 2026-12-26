# `src/frontend/components/diagram/useConnectionRoutes.ts`

Decides when a diagram's connections are routed around its cards, and what is drawn until the routes arrive

Routing happens in the background and can take seconds. One way in serves editable diagrams with live, draggable cards; the other serves read-only diagrams whose connections stay within one frame, and routes each frame by itself.

Consumes:
- The routers of `lib/domain/edgeRouting`, which answer late and can be unavailable
- Nodes in the order parents before children, as `nestedNodes` gives them

Provides:
- For editable diagrams: routes, the points where connections meet their cards, and the cards in absolute coordinates
- For read-only diagrams: left-to-right routes per connection in absolute coordinates, connections to one card ending in a shared trunk
- For editable diagrams, a connection whose cards or bend changed keeps its last route, stretched so its ends stay on its cards, until the next arrives
- For read-only diagrams, the last route is kept that way only while it passes all cards of the frame; else, and before the first, the connection steps around the cards

Invariants:
- Children must come after their parents in the node list, else a dragged frame's contents are not recognised as moving
- In the frame variant a connection joins two cards of the same frame; it is filed under its target's frame
- A routing of the whole diagram or of a frame is shown only while the cards and connections it was made for are still the current ones

State:
- The last routes with the cards they were made for, the cards before a drag, and a queue per router, all in component state

Facts:
- A late route of a running drag is shown although the card moved on, else the line would never update while the pointer moves; it is dropped once the drag has ended
- A drag routes only the connections it moves, in the second router; the full routing runs once when a card drag ends, and in the background for each step of a bend drag
- A connection the quick routing finds no way for loses its last route, and the editor draws an elbow
- Each queue runs one job at a time and newer jobs replace those still waiting, so a slow frame delays the frames queued after it
- A bend change of several connections at once is taken for a change of the connection style and gets no quick routing
- Inputs are compared by their JSON content, because React Flow hands over new node objects even for a selection click
- Invisible walls behind the last target and above and below a frame's cards keep routes inside the frame and off its header; the outermost cards get only the wall behind the targets

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](nestedNodes.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](../../features/editor/architecture/useEdgeGeometry.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`](../../features/factory/panel/planGraph/planGraphCrossings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramConnection`](#interface-DiagramConnection) | interface | ×1 | ×3 |  | `src/frontend/components/diagram/useConnectionRoutes.ts:24-30` |
| [`useConnectionRoutes`](#interface-useConnectionRoutes) | function | ×1 | ×1 | Where the connections between the live flow nodes run. The arguments may be new objects on every render. | `src/frontend/components/diagram/useConnectionRoutes.ts:226-250` |
| [`useFrameRoutes`](#interface-useFrameRoutes) | function | ×1 | ×1 | Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates. | `src/frontend/components/diagram/useConnectionRoutes.ts:326-359` |
| [`ConnectionRoutes`](#interface-ConnectionRoutes) | interface | ×0 | ×0 |  | `src/frontend/components/diagram/useConnectionRoutes.ts:36-43` |

<a id="interface-DiagramConnection"></a>

**`DiagramConnection`** · `src/frontend/components/diagram/useConnectionRoutes.ts:24-30` · interface · ×1 files · ×3 uses

```ts
export interface DiagramConnection
```

<a id="interface-useConnectionRoutes"></a>

**`useConnectionRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:226-250` · function · ×1 files · ×1 uses

```ts
export function useConnectionRoutes(nodes: readonly RoutableNode[], connections: readonly DiagramConnection[]): ConnectionRoutes
```

Where the connections between the live flow nodes run. The arguments may be new objects on every render.

A connection whose bend just changed keeps its last route until one through the new bend arrives.

<a id="interface-useFrameRoutes"></a>

**`useFrameRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:326-359` · function · ×1 files · ×1 uses

```ts
export function useFrameRoutes(cards: readonly NestableCard[], connections: readonly DiagramConnection[], framePadding: number): Routes
```

Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates.

- An open frame is an obstacle like any card for its siblings; its contents are routed apart
- Routes are kept relative to their frame, so a frame that moves as a whole is not routed again
- `framePadding`: the free space above and below a frame's contents, which its routes may use but not leave
- Connections to one card end in a shared trunk that branches to their sources
- Until a route past the cards arrives, a connection steps around them

<a id="interface-ConnectionRoutes"></a>

**`ConnectionRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:36-43` · interface · ×0 files · ×0 uses

```ts
export interface ConnectionRoutes
```
