# `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`

The interactive architecture diagram canvas: draw, move, connect, label and delete boxes and connections.

The architecture window mounts it for the view a LikeC4 file (`.c4`, architecture written as text) opens in. It draws on the shared diagram surface, which owns the camera. It knows nothing about LikeC4 or the server: it takes a graph, and hands an edit back as a whole new graph for its host to save, except the removal of elements from a saved view, which it hands over as their ids.

Consumes:
- A graph with absolute node positions; the host must feed the edited graph back, since the surface keeps no saved copy of its own
- The top bar's `drawing` and `view` slots when both exist; without them the toolbar is drawn above the diagram

Provides:
- Every edit of the graph as one complete graph through `onChange`; with `onRemoveFromView`, removed elements are not such an edit
- Removal from the current view instead of from the model when the host passes `onRemoveFromView`
- Selection of the node named by `select` whenever that value changes

Invariants:
- Callbacks read the graph through a ref, so they edit the latest graph and do not change with it; they do change whenever the host passes a new `onChange`
- Node and edge type tables stay at module level, otherwise React Flow remounts every card on each render
- The delete handler always answers false to React Flow: the surface removes things itself, through the emitted graph or `onRemoveFromView`, and the handler takes only what the user selected
- A new connection gets a draft id, so it never matches a `source->target` id the view already shows
- The end of a card drag puts the grid positions into the flow nodes in the same render, otherwise all connections are routed twice

State:
- React Flow's nodes and edges are a local copy re-synced from the graph; selection lives only there
- The id of the node just created, claimed once by its card, which opens title editing and brings the card into view

Facts:
- Only a selected card is draggable; a mouse or touch drag on any other card pans the canvas, a pen draws on it unless the surface is read-only
- Switching the connection style clears every saved bend, because the bend of an unrouted connection means a different offset in each style; once libavoid has routed it, it means the same in both
- Where top-level drawing is off (a saved view), a node drawn outside every element is silently dropped
- Deleting a connection is a model edit even in a saved view, where deleting a node only removes it from the view
- Nodes are filled in a layout effect because their callbacks read refs, which render must not touch
- The shared surface shows no canvas while the graph has no node, so a pen cannot draw the first one

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../../../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](graphEdits.ts.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](useEdgeGeometry.ts.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](useNodeClipboard.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](useSurfaceDrawing.ts.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../navigation/TopBarSlots.tsx.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureDiagramSurface`](#interface-ArchitectureDiagramSurface) | function | ×1 | ×1 | Sketch-style editor for a `DiagramGraph`: every edit is emitted through `onChange` as a whole new graph. | `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:66-244` |
| [`ArchitectureDiagramSurfaceProps`](#interface-ArchitectureDiagramSurfaceProps) | interface | ×0 | ×0 |  | `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:29-52` |

<a id="interface-ArchitectureDiagramSurface"></a>

**`ArchitectureDiagramSurface`** · `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:66-244` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureDiagramSurface({ graph, onChange, className, readOnly = false, edgeStyle, onEdgeStyleChange, autoFit = false, hostScale = 1, toolbar, onRemoveFromView, select = null, kinds = NO_KINDS, topLevelDrawing = true }: ArchitectureDiagramSurfaceProps)
```

Sketch-style editor for a `DiagramGraph`: every edit is emitted through `onChange` as a whole new graph.

<a id="interface-ArchitectureDiagramSurfaceProps"></a>

**`ArchitectureDiagramSurfaceProps`** · `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:29-52` · interface · ×0 files · ×0 uses

```tsx
export interface ArchitectureDiagramSurfaceProps
```
