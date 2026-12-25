# `src/frontend/features/editor/architecture`

The architecture editor: draw, connect and edit a project's software architecture as a diagram or as text.

A project's architecture is written in LikeC4, a text language kept in `.c4` files. This editor lets a person work on that model by drawing boxes and connections instead of writing the source; it opens in a tab or as a window on a drawing canvas.

`useArchitectureView.ts` loads the project's parsed model, which all its windows share, and `diagramGraph.ts` turns the view of the open file into a graph of boxes and connections, drawn at the positions and sizes the server answers, except that a frame grows around children lying outside it. `ArchitectureDiagramSurface.tsx` draws that graph with the shared diagram parts and hands an edit back as a whole new graph, except removals from a saved view, which it reports by element. The difference between the two graphs becomes a list of operations for the server; the edit shows at once and is replaced by the server's answer, and a refused edit appears as an error above the diagram. A newly drawn box stays a local draft until it has a title.

## Boundaries

- Code outside opens the editor through `LazyArchitectureWindow.ts`: a static import of the window pulls React Flow and libavoid into the importer's bundle
- The diagram surface does not talk to the server or read LikeC4 source; it takes a graph whose box ids are LikeC4's dotted element names and hands edits to its host
- Writes made in the editor, text edits included, must go through the project's write queue, which keeps them in order across all its windows; a source saved in the document editor bypasses it

## Where to change

- Allow a new kind of diagram edit to be saved to the model: `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`, `src/frontend/features/editor/architecture/diagramGraph.ts`, `src/frontend/features/editor/architecture/graphEdits.ts`
- Change how connections are bent, labelled or routed: `src/frontend/features/editor/architecture/ArchitectureEdge.tsx`, `src/frontend/features/editor/architecture/useEdgeGeometry.ts`
- Change how cards size themselves to their text: `src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`, `src/frontend/features/editor/architecture/useCardFit.ts`
- Change what adding to or removing from a saved view does: `src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`, `src/frontend/features/editor/architecture/ArchitectureWindow.tsx`, `src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`
- Change how edits are saved, queued or reconciled with other devices: `src/frontend/features/editor/architecture/useArchitectureView.ts`

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                                               | Description |
| ---------------------------------------------------------------------------------- | --- |
| [`ArchitectureDetails.tsx`](architecture/ArchitectureDetails.tsx.md)               | What the details panel of the architecture diagram says about the selected element or connection. |
| [`ArchitectureDiagramSurface.tsx`](architecture/ArchitectureDiagramSurface.tsx.md) | The interactive architecture diagram canvas: draw, move, connect, label and delete boxes and connections. |
| [`ArchitectureEdge.css`](architecture/ArchitectureEdge.css.md)                     | The bend handle of a selected connection (ArchitectureEdge.tsx). Its reach keeps its size on the screen at every zoom;… |
| [`ArchitectureEdge.tsx`](architecture/ArchitectureEdge.tsx.md)                     | Draws one connection of the architecture diagram and lets the user bend and label it. |
| [`ArchitectureMenu.tsx`](architecture/ArchitectureMenu.tsx.md)                     | The architecture editor's own controls: its popover menu, the row its menus are made of, and its text button. |
| [`ArchitectureNodeCard.css`](architecture/ArchitectureNodeCard.css.md)             | What a zoomed out card shows of its text, the title's line limit and the controls around an architecture card. The… |
| [`ArchitectureNodeCard.tsx`](architecture/ArchitectureNodeCard.tsx.md)             | One element card of the architecture diagram: title, kind and description, edited in place, resized and connected. |
| [`ArchitectureTree.tsx`](architecture/ArchitectureTree.tsx.md)                     | The architecture window's file tree: lists systems, modules and saved views, creates and deletes them. |
| [`ArchitectureViewPicker.tsx`](architecture/ArchitectureViewPicker.tsx.md)         | The "Add to view" menu: picks model elements to show in a saved architecture view. |
| [`ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md)                 | The architecture editor window: file tree beside the diagram or source text of one LikeC4 file. |
| [`LazyArchitectureWindow.ts`](architecture/LazyArchitectureWindow.ts.md)           | Loads the architecture window on demand, so its heavy diagram libraries stay out of other bundles. |
| [`RemoveReferenceDialog.tsx`](architecture/RemoveReferenceDialog.tsx.md)           | Dialog asking whether elements just removed from a saved view should be deleted from the model too. |
| [`architectureFlow.ts`](architecture/architectureFlow.ts.md)                       | Turns the architecture graph into the node and edge form the React Flow library draws, and holds the editor's grid. |
| [`diagramGraph.ts`](architecture/diagramGraph.ts.md)                               | Defines the graph the architecture editor edits and translates it to and from the LikeC4 model. |
| [`graphEdits.ts`](architecture/graphEdits.ts.md)                                   | Pure functions for the architecture diagram's edits: patch, duplicate, find a node's place or parent, end a drag. |
| [`useArchitectureView.ts`](architecture/useArchitectureView.ts.md)                 | Loads a project's architecture for one window and saves its edits to the server, one at a time in order. |
| [`useCardFit.ts`](architecture/useCardFit.ts.md)                                   | Grows an architecture card to the text its user types and sets how small it can be resized. |
| [`useCardText.ts`](architecture/useCardText.ts.md)                                 | Text editing inside an architecture card: title and bullet drafts, caret moves and the text to save on leaving. |
| [`useEdgeGeometry.ts`](architecture/useEdgeGeometry.ts.md)                         | Gives the architecture diagram's connections their routes and edits, including a bend while it is dragged. |
| [`useNodeClipboard.ts`](architecture/useNodeClipboard.ts.md)                       | Keyboard copy, paste and duplicate for the selected cards of the architecture diagram. |
| [`useRemoveFromViewOffer.ts`](architecture/useRemoveFromViewOffer.ts.md)           | Removes elements from a saved architecture view, then offers to delete them from the model as well. |
| [`useSurfaceDrawing.ts`](architecture/useSurfaceDrawing.ts.md)                     | Pen drawing and lasso selection on the architecture diagram: a closed loop becomes a box or a selection. |

## Entry points

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md) — Architecture editor window

## Imports from

- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../../components/ui/file-tree.md)
- [`src/frontend/components/ui/top-bar/`](../../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/canvas/attachments/`](canvas/attachments.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyArchitectureWindow`](architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×3 | ×3 | Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into… | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |

**`LazyArchitectureWindow`** · `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` · constant · ×3 files · ×3 uses

```ts
export const LazyArchitectureWindow
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into every importer's bundle.
