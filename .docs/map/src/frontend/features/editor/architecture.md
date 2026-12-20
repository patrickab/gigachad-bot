# `src/frontend/features/editor/architecture`

?

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                                               | Description |
| ---------------------------------------------------------------------------------- | --- |
| [`ArchitectureDiagramSurface.tsx`](architecture/ArchitectureDiagramSurface.tsx.md) | ? |
| [`ArchitectureEdge.tsx`](architecture/ArchitectureEdge.tsx.md)                     | ? |
| [`ArchitectureMenu.tsx`](architecture/ArchitectureMenu.tsx.md)                     | ? |
| [`ArchitectureNodeCard.tsx`](architecture/ArchitectureNodeCard.tsx.md)             | ? |
| [`ArchitectureTree.tsx`](architecture/ArchitectureTree.tsx.md)                     | The architecture window's tree of systems, modules and saved views, with create, rename and delete. |
| [`ArchitectureViewPicker.tsx`](architecture/ArchitectureViewPicker.tsx.md)         | ? |
| [`ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md)                 | An architecture window: the tree beside the LikeC4 diagram (or text) of the `.c4` file it is on. |
| [`LazyArchitectureWindow.ts`](architecture/LazyArchitectureWindow.ts.md)           | ? |
| [`RemoveReferenceDialog.tsx`](architecture/RemoveReferenceDialog.tsx.md)           | ? |
| [`architectureFlow.ts`](architecture/architectureFlow.ts.md)                       | The React Flow side of the architecture surface: node and edge shapes, and the conversion between the graph's absolute… |
| [`architectureLabelWidth.ts`](architecture/architectureLabelWidth.ts.md)           | The narrowest card: resize floor and minimum drawn size; a card's labels raise it (`nodeMinWidth`). |
| [`architectureSketch.ts`](architecture/architectureSketch.ts.md)                   | ? |
| [`diagramGraph.ts`](architecture/diagramGraph.ts.md)                               | The graph the architecture surface draws, and the adapter between it and LikeC4: a parsed view becomes a graph, and an… |
| [`graphEdits.ts`](architecture/graphEdits.ts.md)                                   | Pure edits the architecture surface applies to its graph: each takes the graph's nodes and returns the new list, with… |
| [`useArchitectureView.ts`](architecture/useArchitectureView.ts.md)                 | A `.c4` file's view of the project's shared architecture workspace, and the ordered, server-validated writes to it. |
| [`useCardFit.ts`](architecture/useCardFit.ts.md)                                   | ? |
| [`useCardText.ts`](architecture/useCardText.ts.md)                                 | ? |
| [`useEdgeGeometry.ts`](architecture/useEdgeGeometry.ts.md)                         | ? |
| [`useNodeClipboard.ts`](architecture/useNodeClipboard.ts.md)                       | ? |
| [`useRemoveFromViewOffer.ts`](architecture/useRemoveFromViewOffer.ts.md)           | ? |
| [`useSurfaceCamera.ts`](architecture/useSurfaceCamera.ts.md)                       | ? |
| [`useSurfaceDrawing.ts`](architecture/useSurfaceDrawing.ts.md)                     | ? |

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
