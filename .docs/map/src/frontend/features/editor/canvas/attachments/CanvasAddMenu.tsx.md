# `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`

The canvas's plus menu: places pages, project files, architecture diagrams and other canvases on it.

It lists the documents of the open project, or the loose notes without one, from the same shared list as the sidebar. Documents can also be renamed and deleted right in the menu.

Consumes:
- The shared document list, loaded while the menu is open
- The data layer's document delete, which announces the affected files
- The canvas's document rename, its open state for the menu, and the failure of a menu action
- The app-wide undo for deletions, which delays the real delete

Provides:
- Tells the canvas about a deleted file, so its windows disappear
- A failed menu action shown at the top of the open menu, dismissible

Invariants:
- The canvas being edited is left out of the list, so a canvas cannot embed itself
- Existing canvases are offered only on the outermost canvas, and none with an absolute path: the collaboration routes cannot load a canvas on disk

Facts:
- The delete callback is needed beside the removal announcement: a file a held canvas still shows is only unlinked, the backend reports nothing removed and nothing is announced
- Images, PDFs, existing canvases and architecture need a project; without one the menu explains how to get an architecture
- A deleted document's row hides at once, but file and windows go only when the undo window has passed
- Blur commits a rename, so Escape sets a cancel flag before it blurs the input
- The menu's popover is opened without its own Escape handling, so that Escape leaves a rename first
- Placing something closes the menu, renaming and deleting keep it open
- Its delete buttons carry the same `Delete <name>` label as the sidebar's

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/components/content/visualFiles.ts`](../../../../components/content/visualFiles.ts.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/editor/canvas/canvasFailures.tsx`](../canvasFailures.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../../../lib/domain/projects.ts.md)
- [`src/frontend/lib/paths.ts`](../../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasAddMenu`](#interface-CanvasAddMenu) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx:63-179` |

<a id="interface-CanvasAddMenu"></a>

**`CanvasAddMenu`** · `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx:63-179` · function · ×1 files · ×1 uses

```tsx
export function CanvasAddMenu({ popover, slug, depth, docPath, onAddPage, onAddImage, onAddPdf, onAddDocument, onAddArchitecture, onAddNewCanvas, onAddCanvasFile, onRenameDocument, failure, onDismissFailure, onDocumentDeleted }: CanvasAddMenuProps)
```
