# `src/frontend/features/editor/architecture/ArchitectureWindow.tsx`

An architecture window: the tree beside the LikeC4 diagram (or text) of the `.c4` file it is on.

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](ArchitectureViewPicker.tsx.md)
- [`src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`](RemoveReferenceDialog.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](useArchitectureView.ts.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](useRemoveFromViewOffer.ts.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../navigation/TopBarSlots.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`](LazyArchitectureWindow.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureWindow`](#interface-ArchitectureWindow) | function | ×0 | ×0 | An architecture window owns only its canvas-local frame, connection style, and the file it is on; the model lives in… | `src/frontend/features/editor/architecture/ArchitectureWindow.tsx:28-151` |

<a id="interface-ArchitectureWindow"></a>

**`ArchitectureWindow`** · `src/frontend/features/editor/architecture/ArchitectureWindow.tsx:28-151` · function · ×0 files · ×0 uses

```tsx
export function ArchitectureWindow({ path, maximized, hostScale, edgeStyle = "elbow", onEdgeStyleChange, onNavigate }: {
  path: string
  maximized: boolean
  hostScale: number
  /** How connections are drawn: a window preference, LikeC4 has no such setting. */
  edgeStyle?: EdgeStyle
  onEdgeStyleChange: (style: EdgeStyle) => void
  /** Points the window at another `graph/<slug>/<file>`; an empty file means "the first system". */
  onNavigate: (path: string) => void
})
```

An architecture window owns only its canvas-local frame, connection style, and
the file it is on; the model lives in the project's LikeC4 workspace (every
`.c4` file). The tree on its left moves between systems, modules, and saved
views; the diagram is the view the file opens in (a module opens its system's,
with the module selected), or the file itself as text. It is rendered at real
layout size: CSS scaling would desynchronise React Flow's handles from the pointer.
