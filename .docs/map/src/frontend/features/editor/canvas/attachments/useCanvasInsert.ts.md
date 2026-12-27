# `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`

Puts new content on a canvas: pages, images, attachment windows and images pasted from the clipboard.

Consumes:
- The camera's view center, where new content is placed
- Default sizes per attachment kind from the domain
- The binary document API, which stores pasted images in the project
- The canvas's failure reporting

Provides:
- Every insertion is one undo step
- Image paste by keyboard, placed at the view's center

Invariants:
- Only the outermost canvas of the frontmost tab may handle a paste, since every mounted canvas listens on the window
- A paste whose default is already prevented was taken by another field, such as the chat composer, and is ignored

Facts:
- An image pasted while a canvas text note is focused is still placed on the canvas
- A PDF, document or canvas file already on the canvas is not added again; architecture windows and images may repeat
- A new page goes to the right of the last page, not to the view's center
- A canvas file window stores only its placement and path, a new inline canvas stores its contents in the parent document
- Pasting without a project does nothing; a pasted image that cannot be stored is told on the canvas

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](../../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasInsert`](#interface-useCanvasInsert) | function | ×1 | ×1 | Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images. | `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts:30-101` |

<a id="interface-useCanvasInsert"></a>

**`useCanvasInsert`** · `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts:30-101` · function · ×1 files · ×1 uses

```ts
export function useCanvasInsert({ liveRef, commit, pointAtCenter, slug, depth, active, isPasteTarget }: CanvasInsertOptions)
```

Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images.
