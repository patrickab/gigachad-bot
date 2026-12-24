# `src/frontend/features/editor/architecture/useEdgeGeometry.ts`

Computes where the architecture diagram's connections run, live while cards or bends are dragged.

Consumes:
- Live card positions from React Flow, not the saved graph, so connections follow a drag
- The libavoid router, loaded on demand
- A node list with parents before their children, from which it finds the cards a dragged container moves along

Provides:
- Card rectangles, attachment points and routes for every connection
- No routing for a node list or edge list whose rectangles and connections are unchanged, e.g. a selection click
- The edits a connection may make; absent when read-only

Invariants:
- Outside a card drag, the routes come from one routing of all connections together, because libavoid only nudges apart lines that share a router

State:
- The bend being dragged, used for routing before it is saved
- The card rectangles as they were before a running card drag

Facts:
- During a card drag only connections of the dragged cards, and of cards inside a dragged container, are rerouted; the others keep their last route and can run through the dragged card until the release
- A card another edit adds or resizes during a drag is part of the full routing only after the release
- Routing runs synchronously during render and routing everything takes seconds with 60 cards and long crossing connections; one card's connections take a few milliseconds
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
| [`useEdgeGeometry`](#interface-useEdgeGeometry) | function | ×1 | ×1 | Where the surface's connections run: card rectangles from the live flow nodes, edge attachments and libavoid routes,… | `src/frontend/features/editor/architecture/useEdgeGeometry.ts:40-93` |

<a id="interface-useEdgeGeometry"></a>

**`useEdgeGeometry`** · `src/frontend/features/editor/architecture/useEdgeGeometry.ts:40-93` · function · ×1 files · ×1 uses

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
