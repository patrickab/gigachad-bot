# `src/frontend/components/diagram/useConnectionRoutes.ts`

Routes a diagram's connections around its cards. Routing everything can take seconds on a dense diagram, so it only…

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
