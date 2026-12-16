# `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`

?

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/components/ui/MenuPopover.tsx`](../../../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../../hooks/useResource.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/fileEvents.ts`](../../../../lib/backend/fileEvents.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../../../lib/backend/resources.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../../../lib/domain/projects.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasAddMenu`](#interface-CanvasAddMenu) | function | ×1 | ×1 | The toolbar's "+" popover: pages, project images/PDFs/documents, an architecture window and canvases. It shows the… | `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx:63-186` |

<a id="interface-CanvasAddMenu"></a>

**`CanvasAddMenu`** · `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx:63-186` · function · ×1 files · ×1 uses

```tsx
export function CanvasAddMenu({ slug, depth, docPath, onAddPage, onAddImage, onAddPdf, onAddDocument, onAddArchitecture, onAddNewCanvas, onAddCanvasFile, onDocumentRenamed, onDocumentDeleted }: CanvasAddMenuProps)
```

The toolbar's "+" popover: pages, project images/PDFs/documents, an architecture window and canvases.
It shows the shared list of the project's documents, or of the loose notes, so the sidebar and every menu agree. Only the outermost
editor offers other canvases, so a canvas window can hold a file without handing out more.
Documents (generated tool artifacts included) are renamed and deleted in place: a rename moves the file, canvases and chats follow its new path.
