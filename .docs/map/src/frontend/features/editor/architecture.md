# `src/frontend/features/editor/architecture`

?

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                                               | Description |
| ---------------------------------------------------------------------------------- | --- |
| [`ArchitectureDiagramSurface.tsx`](architecture/ArchitectureDiagramSurface.tsx.md) | The interactive architecture diagram canvas: draw, move, connect, label and delete boxes and connections. |
| [`ArchitectureEdge.tsx`](architecture/ArchitectureEdge.tsx.md)                     | Draws one connection of the architecture diagram, with its arrow, label and draggable bend handle. |
| [`ArchitectureMenu.tsx`](architecture/ArchitectureMenu.tsx.md)                     | Popover menu shell of the architecture editor: a trigger button with a styled menu under it. |
| [`ArchitectureNodeCard.tsx`](architecture/ArchitectureNodeCard.tsx.md)             | One element card of the architecture diagram: hand-drawn box with editable title, kind and bullets. |
| [`ArchitectureTree.tsx`](architecture/ArchitectureTree.tsx.md)                     | The architecture window's file tree: lists systems, modules and saved views, creates and deletes them. |
| [`ArchitectureViewPicker.tsx`](architecture/ArchitectureViewPicker.tsx.md)         | The "Add to view" menu: picks model elements to show in a saved architecture view. |
| [`ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md)                 | The architecture editor window: file tree beside the diagram or source text of one LikeC4 file. |
| [`LazyArchitectureWindow.ts`](architecture/LazyArchitectureWindow.ts.md)           | Loads the architecture window on demand, so its heavy diagram libraries stay out of other bundles. |
| [`RemoveReferenceDialog.tsx`](architecture/RemoveReferenceDialog.tsx.md)           | Dialog asking whether elements just removed from a saved view should be deleted from the model too. |
| [`architectureFlow.ts`](architecture/architectureFlow.ts.md)                       | Converts between the architecture graph and the node and edge form the React Flow library draws. |
| [`architectureLabelWidth.ts`](architecture/architectureLabelWidth.ts.md)           | Measures how wide an architecture card must be to show its whole title and kind label. |
| [`architectureSketch.ts`](architecture/architectureSketch.ts.md)                   | Produces the hand-drawn outlines of the architecture diagram's cards and curved connections. |
| [`diagramGraph.ts`](architecture/diagramGraph.ts.md)                               | Defines the graph the architecture editor edits and translates it to and from the LikeC4 model. |
| [`graphEdits.ts`](architecture/graphEdits.ts.md)                                   | Pure functions for the architecture diagram's edits: patch, duplicate, find the enclosing box, end a drag. |
| [`useArchitectureView.ts`](architecture/useArchitectureView.ts.md)                 | Loads a project's architecture for one window and saves its edits to the server, one at a time in order. |
| [`useCardFit.ts`](architecture/useCardFit.ts.md)                                   | Keeps an architecture card large enough for its text and sets the smallest size it can be resized to. |
| [`useCardText.ts`](architecture/useCardText.ts.md)                                 | Text editing inside an architecture card: title and bullet drafts, caret moves and the save on leaving. |
| [`useEdgeGeometry.ts`](architecture/useEdgeGeometry.ts.md)                         | Computes where the architecture diagram's connections run, live while cards or bends are dragged. |
| [`useNodeClipboard.ts`](architecture/useNodeClipboard.ts.md)                       | Keyboard copy, paste and duplicate for the selected cards of the architecture diagram. |
| [`useRemoveFromViewOffer.ts`](architecture/useRemoveFromViewOffer.ts.md)           | Removes elements from a saved architecture view, then offers to delete them from the model as well. |
| [`useSurfaceCamera.ts`](architecture/useSurfaceCamera.ts.md)                       | Controls the architecture diagram's zoom, pan and fit, and keeps the view steady when its frame changes. |
| [`useSurfaceDrawing.ts`](architecture/useSurfaceDrawing.ts.md)                     | Pen drawing and lasso selection on the architecture diagram: a closed loop becomes a box or a selection. |

## Entry points

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md) — Architecture editor window

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/canvas/`](canvas.md)
- [`src/frontend/features/navigation/`](../navigation.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/editor/canvas/attachments/`](canvas/attachments.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyArchitectureWindow`](architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×2 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into… | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |

**`LazyArchitectureWindow`** · `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyArchitectureWindow
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into every importer's bundle.
