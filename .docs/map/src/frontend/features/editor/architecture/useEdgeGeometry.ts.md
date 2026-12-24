# `src/frontend/features/editor/architecture/useEdgeGeometry.ts`

Gives the architecture diagram's connections their routes and edits, including a bend while it is dragged.

Consumes:
- Live card positions from React Flow, not the saved graph, so connections follow a drag
- The shared routing of components/diagram

Provides:
- Card rectangles and the attachment points of the connections between them; routes once libavoid has loaded, for the connections it can route
- The edits a connection may make; absent when read-only

State:
- The bend being dragged, used for routing before it is saved

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/diagram/useConnectionRoutes.ts`](../../../components/diagram/useConnectionRoutes.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useEdgeGeometry`](#interface-useEdgeGeometry) | function | ×1 | ×1 | Where the surface's connections run, and the edits an edge may make (absent when read-only), including the bend preview… | `src/frontend/features/editor/architecture/useEdgeGeometry.ts:15-41` |

<a id="interface-useEdgeGeometry"></a>

**`useEdgeGeometry`** · `src/frontend/features/editor/architecture/useEdgeGeometry.ts:15-41` · function · ×1 files · ×1 uses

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

Where the surface's connections run, and the edits an edge may make (absent
when read-only), including the bend preview of a drag in progress.
