# `src/frontend/features/editor/architecture/useEdgeGeometry.ts`

Computes where the architecture diagram's connections run, live while cards or bends are dragged.

Consumes:
- Live card positions from React Flow, not the saved graph, so connections follow a drag
- The libavoid router, loaded on demand

Provides:
- Card rectangles, attachment points and routes for every connection
- The edits a connection may make; absent when read-only

State:
- The bend being dragged, used for routing before it is saved

Facts:
- Every change of React Flow's node list reroutes all connections, a mere selection included, because the card list is rebuilt from it
- Routing runs synchronously during render and its cost depends on how the connections cross: about 15 ms for some 15 cards, over 100 ms for 30 cards with long crossing connections
- Routes are null until the router has loaded, or when it cannot load; connections then take simple unrouted shapes

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useEdgeGeometry`](#interface-useEdgeGeometry) | function | ×1 | ×1 | Where the surface's connections run: card rectangles from the live flow nodes, edge attachments and libavoid routes,… | `src/frontend/features/editor/architecture/useEdgeGeometry.ts:12-52` |

<a id="interface-useEdgeGeometry"></a>

**`useEdgeGeometry`** · `src/frontend/features/editor/architecture/useEdgeGeometry.ts:12-52` · function · ×1 files · ×1 uses

```ts
export function useEdgeGeometry({ nodes, edges, edgeStyle, flow, readOnly, onPathChange, onLabelChange }: {
  nodes: readonly GraphFlowNode[]
  edges: readonly DiagramEdge[]
  edgeStyle: EdgeStyle
  flow: GraphFlowInstance | null
  readOnly: boolean
  onPathChange: EdgeEdits["onPathChange"]
  onLabelChange: EdgeEdits["onLabelChange"]
})
```

Where the surface's connections run: card rectangles from the live flow
nodes, edge attachments and libavoid routes, and the edits an edge may make
(absent when read-only), including the bend preview of a drag in progress.
