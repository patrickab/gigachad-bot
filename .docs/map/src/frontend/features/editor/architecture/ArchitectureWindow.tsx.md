# `src/frontend/features/editor/architecture/ArchitectureWindow.tsx`

The architecture editor window: file tree beside the diagram or source text of one LikeC4 file.
Entry: Architecture editor window

It joins the tree, the diagram surface, the text editor and the project's shared architecture model. The host owns which file is open and how connections are drawn; the model itself is saved in the project's `.c4` files.

Consumes:
- A `graph/<slug>/<file>` path; an empty file means the first system, or without one the first file that has a view
- The top bar's `drawing` and `view` slots when both exist and the window is not narrow; otherwise the controls sit in a bar inside the window
- The save of open document editors, run before the window leaves the text editor

Provides:
- Navigation between files through `onNavigate`
- Picking another file in the tree or switching from Text to Diagram waits until the text is stored; a refused save keeps the text editor open
- `drawing` and `view` slots for the diagram surface's tools in either place; the surface has no other place for them
- The refused diagram and view edits, load failures, LikeC4's own complaints and unreadable saved layout files shown above the diagram; a refused text save, creation or deletion is shown where it was made

Invariants:
- It is rendered at real layout size: CSS scaling would desynchronise React Flow's handles from the pointer
- Text saves go through the same write queue as diagram edits
- The host's zoom reaches the diagram only while the window is not maximized, otherwise opening the details panel would move the camera

State:
- The user's choice to open or close the tree (null until made), diagram or text mode, and whether a selection shows its details; all are lost with the window

Facts:
- The tree's report of a deleted shown file (an empty path) navigates without saving, since a save would write the file again
- Narrow is decided by the window's own width, not the viewport's: the tree then lies over the diagram, starts closed unless there is nothing to draw yet, and closes when a file is picked
- A saved view without a scope is treated differently: its elements can be added and removed from the view, and nothing can be drawn outside an element
- A module opens its system's view with the module selected
- A view the editor cannot edit (it extends another view, or its rules are more than plain includes, excludes and auto-layout, such as filters or styles) is shown read-only, to be edited as text
- LikeC4 counts error lines from zero, so one is added for display
- The window opens its own slot scope inside the top bar so that its controls keep a fixed order

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/ToolbarButtons.tsx`](../../../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](ArchitectureViewPicker.tsx.md)
- [`src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`](RemoveReferenceDialog.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](useArchitectureView.ts.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](useRemoveFromViewOffer.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](../openDocuments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`](LazyArchitectureWindow.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureWindow`](#interface-ArchitectureWindow) | function | ×0 | ×0 | Shows the view the file opens in, for a module its system's with the module selected. Never scale it by CSS: React… | `src/frontend/features/editor/architecture/ArchitectureWindow.tsx:44-196` |

<a id="interface-ArchitectureWindow"></a>

**`ArchitectureWindow`** · `src/frontend/features/editor/architecture/ArchitectureWindow.tsx:44-196` · function · ×0 files · ×0 uses

```tsx
export function ArchitectureWindow({ path, maximized, hostScale, edgeStyle = "elbow", onEdgeStyleChange, onNavigate }: {
  path: string
  maximized: boolean
  /** Zoom of the drawing canvas around the window; without meaning while `maximized`. */
  hostScale: number
  edgeStyle?: EdgeStyle
  onEdgeStyleChange: (style: EdgeStyle) => void
  /** Gets another `graph/<slug>/<file>`; an empty file means the first system. */
  onNavigate: (path: string) => void
})
```

Shows the view the file opens in, for a module its system's with the module selected. Never scale it by CSS: React Flow's handles would miss the pointer.
