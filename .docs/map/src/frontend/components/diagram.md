# `src/frontend/components/diagram`

Shared parts of diagrams drawn with React Flow: canvas with camera, cards, details panel, routed connections.

A diagram feature brings its own content; what every such diagram needs beneath that lives here. The feature turns its cards into React Flow nodes with `nestedNodes.ts` and draws each in the frame of `DiagramCard.tsx`, which holds the border, fill, selection and focus look. An editable diagram merges each rebuilt list into the live one, so selection and measurements survive; a read-only one passes it through `useUnchangedItems.ts`, so only cards and connections with new content render again.

`DiagramSurface.tsx` shows the nodes on a canvas to pan and zoom, for viewing or for editing; an editable one is usable without any card. `useSurfaceCamera.ts` frames the first view and moves it afterwards, in an editable diagram also to a card that gets the keyboard focus out of sight, and `useDiagramDetail.ts` tells a card how much is readable at the zoom on the screen. `useConnectionRoutes.ts` answers where each connection runs: an editable diagram hands over its live nodes, a read-only one with known card sizes hands over its cards and has them routed frame by frame. `DiagramLine.tsx` draws a connection along the answered points inside the feature's own edge type. `DiagramDetails.tsx` lays a diagram out with the details of the selected item, beside it or in a sheet below it by the room there is, and closes them on Escape before anything around the diagram sees the key.

## Boundaries

- Knows nothing of a diagram's content, such as architecture kinds or factory plans: it depends on shared hooks, `src/frontend/components/ui` and `src/frontend/lib`, not on features
- Nodes must be listed with parents before their children, as `nestedNodes.ts` returns them; the routing of dragged frames relies on that order
- A feature loads its diagram through a lazy module: a static import of the canvas pulls React Flow into the importer's bundle

## Where to change

- Change when connections are rerouted, or how they stay inside a frame: `src/frontend/components/diagram/useConnectionRoutes.ts`
- Fix selection or a drag being lost when a diagram is rebuilt: `src/frontend/components/diagram/nestedNodes.ts`
- Fix cards of a read-only diagram rendering again although nothing in them changed: `src/frontend/components/diagram/useUnchangedItems.ts`
- Change the zoom range, the first view, or what wheel, pinch, keys and focus do to the view: `src/frontend/components/diagram/useSurfaceCamera.ts`
- Change from which zoom on cards show less, or how much thicker lines and borders get then: `src/frontend/components/diagram/DiagramSurface.css`, `src/frontend/components/diagram/useDiagramDetail.ts`
- Change from which width on the details sit beside the diagram, or how they close: `src/frontend/components/diagram/DiagramDetails.tsx`

## Parent

- [`src/frontend/components/`](../components.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`nestedNodes.ts`](diagram/nestedNodes.ts.md)                 | Converts a diagram's nested cards between absolute positions and the parent-relative ones React Flow needs. |
| [`useConnectionRoutes.ts`](diagram/useConnectionRoutes.ts.md) | Routes a diagram's connections around its cards, skipping the work while nothing moved, as it can take seconds. |
| [`useSurfaceCamera.ts`](diagram/useSurfaceCamera.ts.md)       | Controls the view of a React Flow diagram: when it refits, how it zooms, and what stays centred on resize. |

## Imports from

- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/pi/planGraph/`](../features/pi/planGraph.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_ZOOM`](diagram/useSurfaceCamera.ts.md#interface-MAX_ZOOM) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:11` |
| [`MIN_ZOOM`](diagram/useSurfaceCamera.ts.md#interface-MIN_ZOOM) | constant | ×2 | ×2 | The zoom range at a host scale of 1; ReactFlow's minZoom and maxZoom are these times `hostScale`. | `src/frontend/components/diagram/useSurfaceCamera.ts:10` |
| [`nestCards`](diagram/nestedNodes.ts.md#interface-nestCards) | function | ×2 | ×2 | React Flow nodes for the cards, parents before their children; `contentOf` gives what placement does not decide, such… | `src/frontend/components/diagram/nestedNodes.ts:33-50` |
| [`FALLBACK_SIZE`](diagram/nestedNodes.ts.md#interface-FALLBACK_SIZE) | constant | ×1 | ×1 | The size of a card React Flow has not measured yet, and of a card's first render. | `src/frontend/components/diagram/nestedNodes.ts:9` |
| [`reconcile`](diagram/nestedNodes.ts.md#interface-reconcile) | function | ×1 | ×2 | Rebuild flow items from the graph, carrying over only what React Flow owns. A blind replace clears selection and drops… | `src/frontend/components/diagram/nestedNodes.ts:77-88` |
| [`useConnectionRoutes`](diagram/useConnectionRoutes.ts.md#interface-useConnectionRoutes) | function | ×1 | ×1 | Where the connections between the live flow nodes run. The arguments may be new objects on every render. | `src/frontend/components/diagram/useConnectionRoutes.ts:67-92` |
| [`useFrameRoutes`](diagram/useConnectionRoutes.ts.md#interface-useFrameRoutes) | function | ×1 | ×1 | Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates. | `src/frontend/components/diagram/useConnectionRoutes.ts:149-171` |
| [`useSurfaceCamera`](diagram/useSurfaceCamera.ts.md#interface-useSurfaceCamera) | function | ×1 | ×1 | The surface's camera: fitting, wheel and pinch zoom, and keeping the view steady while the frame resizes or the host… | `src/frontend/components/diagram/useSurfaceCamera.ts:18-78` |

**`MAX_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:11` · constant · ×2 files · ×2 uses

```ts
export const MAX_ZOOM
```

**`MIN_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:10` · constant · ×2 files · ×2 uses

```ts
export const MIN_ZOOM
```

The zoom range at a host scale of 1; ReactFlow's minZoom and maxZoom are these times `hostScale`.

**`nestCards`** · `src/frontend/components/diagram/nestedNodes.ts:33-50` · function · ×2 files · ×2 uses

```ts
export function nestCards<Card extends NestableCard, Content extends object>(cards: readonly Card[], contentOf: (card: Card) => Content): Array<Content & NodePlacement>
```

React Flow nodes for the cards, parents before their children; `contentOf` gives what placement does not decide, such as `type` and `data`.

**`FALLBACK_SIZE`** · `src/frontend/components/diagram/nestedNodes.ts:9` · constant · ×1 files · ×1 uses

```ts
export const FALLBACK_SIZE
```

The size of a card React Flow has not measured yet, and of a card's first render.

**`reconcile`** · `src/frontend/components/diagram/nestedNodes.ts:77-88` · function · ×1 files · ×2 uses

```ts
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[]
```

Rebuild flow items from the graph, carrying over only what React Flow owns. A
blind replace clears selection and drops measurements on every edit, making
edges jump and handles fade mid-interaction. Merging the other way round is
just as wrong: it would keep keys the rebuilt item deliberately omits, e.g. a
stale `parentId` after a node is dropped out of its frame.

**`useConnectionRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:67-92` · function · ×1 files · ×1 uses

```ts
export function useConnectionRoutes(nodes: readonly RoutableNode[], connections: readonly DiagramConnection[]): ConnectionRoutes
```

Where the connections between the live flow nodes run. The arguments may be new objects on every render.

**`useFrameRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:149-171` · function · ×1 files · ×1 uses

```ts
export function useFrameRoutes(cards: readonly NestableCard[], connections: readonly DiagramConnection[], framePadding: number): Routes
```

Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates.

- An open frame is an obstacle like any card for its siblings; its contents are routed apart
- Routes are kept relative to their frame, so a frame that moves as a whole is not routed again
- `framePadding`: the free space above and below a frame's contents, which its routes may use but not leave
- Until the router has loaded, connections run straight to their cards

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
