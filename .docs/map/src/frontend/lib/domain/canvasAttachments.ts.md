# `src/frontend/lib/domain/canvasAttachments.ts`

Defines how each kind of window on a canvas behaves: its title, default size, resizing, renaming and export

A canvas can hold live windows onto a PDF, another canvas, an architecture diagram or a document. One table here holds how these kinds differ in title, default size, resizing, renaming and export; what a window shows is chosen by kind where it is drawn.

Consumes:
- The attachment kinds and default aspects of the canvas document model

Provides:
- One row of behaviour per attachment kind; the type check demands a row for a new kind
- The title order: the window's own title, then the file's display or file name where the kind uses it, then the kind's name

Facts:
- Architecture sources have no rename: renaming such a window changes only its title, while the other kinds rename the backing file when the window has one
- An architecture window without a title shows the generic name, never its file name
- The image a chat gets of a canvas leaves out PDF windows; the files of other windows are tried as images, and one that does not decode is skipped

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](../../features/editor/canvas/attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](../../features/editor/canvas/attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](../../features/editor/canvas/selection/useCanvasDrag.ts.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/canvas/canvasGeometry.ts`](../../features/mobile/canvas/canvasGeometry.ts.md)
- [`src/frontend/lib/canvasRender.ts`](../canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachmentTraits`](#interface-attachmentTraits) | constant | ×7 | ×7 | Everything that differs between attachment kinds, in one place. | `src/frontend/lib/domain/canvasAttachments.ts:20-26` |
| [`attachmentName`](#interface-attachmentName) | function | ×2 | ×2 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:29-32` |

<a id="interface-attachmentTraits"></a>

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:20-26` · constant · ×7 files · ×7 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

Everything that differs between attachment kinds, in one place.

<a id="interface-attachmentName"></a>

**`attachmentName`** · `src/frontend/lib/domain/canvasAttachments.ts:29-32` · function · ×2 files · ×2 uses

```ts
export function attachmentName(attachment: CanvasAttachment, shownName?: string): string
```

Title shown on an attachment window; `shownName` is the display name its project gives the file, if any.
