# `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](graphEdits.ts.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](useEdgeGeometry.ts.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](useNodeClipboard.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceCamera.ts`](useSurfaceCamera.ts.md)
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
| [`ArchitectureDiagramSurface`](#interface-ArchitectureDiagramSurface) | function | ×1 | ×1 | Sketch-style editor for a `DiagramGraph`: every edit is emitted through `onChange` as a whole new graph. | `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:62-234` |
| [`ArchitectureDiagramSurfaceProps`](#interface-ArchitectureDiagramSurfaceProps) | interface | ×0 | ×0 |  | `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:25-48` |

<a id="interface-ArchitectureDiagramSurface"></a>

**`ArchitectureDiagramSurface`** · `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:62-234` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureDiagramSurface({ graph, onChange, className, readOnly = false, edgeStyle, onEdgeStyleChange, autoFit = false, hostScale = 1, toolbar, onRemoveFromView, select = null, kinds = NO_KINDS, topLevelDrawing = true }: ArchitectureDiagramSurfaceProps)
```

Sketch-style editor for a `DiagramGraph`: every edit is emitted through `onChange` as a whole new graph.

<a id="interface-ArchitectureDiagramSurfaceProps"></a>

**`ArchitectureDiagramSurfaceProps`** · `src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx:25-48` · interface · ×0 files · ×0 uses

```tsx
export interface ArchitectureDiagramSurfaceProps
```
