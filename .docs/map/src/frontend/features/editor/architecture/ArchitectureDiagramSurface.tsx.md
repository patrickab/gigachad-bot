# `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`

The interactive architecture diagram canvas: draw, move, connect, label and delete boxes and connections.

The architecture window mounts it for the view a LikeC4 file (`.c4`, architecture written as text) opens in. It draws on the shared diagram surface, which owns the camera, and shows the one selected element or connection in the shared details panel. It knows nothing about LikeC4 or the server: it takes a graph, and hands an edit back as a whole new graph for its host to save, except the removal of elements from a saved view, which it hands over as their ids.

Consumes:
- A graph with absolute node positions; the host must feed the edited graph back, since the surface keeps no saved copy of its own
- The `drawing` and `view` slots of the surrounding slot provider; without them its controls are not shown
- A `hostScale` only while the diagram is embedded in a drawing canvas: with one, the camera follows every resize of its box, also the one of the details panel
- React Flow's pane element, whose box on the screen tells which part of the diagram is visible
- The diagram surface's signal that its box has been resized, after which the camera is moved

Provides:
- Every edit of the graph as one complete graph through `onChange`; with `onRemoveFromView`, removed elements are not such an edit
- Removal from the current view instead of from the model when the host passes `onRemoveFromView`
- Selection of the node named by `select` whenever that value changes
- Pasted or duplicated cards become the only selection, and a selected draft stays selected when it comes back under its element id
- Details of a lone selected element or connection while the host keeps `detailsShown` true; none for a draft or several selected items
- A `readOnly` surface that hands its cards no change, removal or title-edit callback and moves no card, also not one selected through `select`

Invariants:
- Callbacks read the graph through a ref, so they edit the latest graph and do not change with it; they do change whenever the host passes a new `onChange`
- Node and edge type tables stay at module level, otherwise React Flow remounts every card on each render
- The delete handler always answers false to React Flow: the surface removes things itself, through the emitted graph or `onRemoveFromView`, and the handler takes only what the user selected
- A new connection gets a draft id, so it never matches a `source->target` id the view already shows
- The end of a card drag puts the grid positions into the flow nodes in the same render, otherwise all connections are routed twice
- The host must show an emitted graph with copies in the same render batch as `onChange`, otherwise the copies are not selected
- The effect that selects copies stays declared after the node sync effect, which adds their flow nodes

State:
- React Flow's nodes and edges are a local copy re-synced from the graph; selection lives only there
- The id of the node just created, claimed once by its card, which opens title editing and brings the card into view
- The last synced graph nodes, compared with the next ones to find which element replaced a draft
- The ids of the latest copies, selected in the render that draws them

Facts:
- A saved draft is recognised by the same position and size, not by an id from the server
- A titled draft is not draggable until it is saved: its move would not be written, and the saved element would not be matched to it
- A saved draft's flow node is renamed with `dragging` cleared: React Flow ends the drag for the draft id, and `reconcile` keeps a dragging node unchanged, stale card data included
- A node's own `draggable` overrides the surface's view mode in React Flow, so it must stay false when read-only
- The toolbar adds a node without a parent in a free place of the visible part; a drawn node instead lands in the element under its centre
- Only a selected card of an editable surface that is not being created is draggable; a mouse or touch drag on any other card pans the canvas, a pen draws on it unless the surface is read-only
- Revealing the selected card and refitting after a return into the drawing canvas wait for the box's resize: the camera's own move for the resized box comes first and would cut them short
- A selection made before React Flow is ready reveals nothing, so the first view of the whole graph stays
- Switching the connection style keeps the saved bends, which mean the same in both styles
- Where top-level drawing is off (a saved view), a node drawn outside every element is silently dropped
- Deleting a connection is a model edit even in a saved view, where deleting a node only removes it from the view
- Nodes are filled in a layout effect because their callbacks read refs, which render must not touch

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/diagram/DiagramDetails.tsx`](../../../components/diagram/DiagramDetails.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../../../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/diagram/nestedNodes.ts`](../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/ui/ActionMenu.tsx`](../../../components/ui/ActionMenu.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureDetails.tsx`](ArchitectureDetails.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](graphEdits.ts.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](useEdgeGeometry.ts.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](useNodeClipboard.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](useSurfaceDrawing.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureDiagramSurface`](#interface-ArchitectureDiagramSurface) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:73-285` |
| [`ArchitectureDiagramSurfaceProps`](#interface-ArchitectureDiagramSurfaceProps) | interface | ×0 | ×0 |  | `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:30-51` |

<a id="interface-ArchitectureDiagramSurface"></a>

**`ArchitectureDiagramSurface`** · `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:73-285` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureDiagramSurface({ graph, onChange, className, readOnly = false, edgeStyle, onEdgeStyleChange, detailsShown, onDetailsShownChange, autoFit = false, hostScale, toolbar, onRemoveFromView, select = null, kinds = NO_KINDS, topLevelDrawing = true }: ArchitectureDiagramSurfaceProps)
```

<a id="interface-ArchitectureDiagramSurfaceProps"></a>

**`ArchitectureDiagramSurfaceProps`** · `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:30-51` · interface · ×0 files · ×0 uses

```tsx
export interface ArchitectureDiagramSurfaceProps
```
