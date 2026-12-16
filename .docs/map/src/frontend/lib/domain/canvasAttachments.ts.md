# `src/frontend/lib/domain/canvasAttachments.ts`

?

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](../../features/editor/canvas/attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](../../features/editor/canvas/attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](../../features/editor/canvas/selection/useCanvasDrag.ts.md)
- [`src/frontend/lib/domain/canvasRender.ts`](canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachmentTraits`](#interface-attachmentTraits) | constant | ×5 | ×5 | Everything that differs between attachment kinds, in one place. | `src/frontend/lib/domain/canvasAttachments.ts:20-26` |
| [`attachmentName`](#interface-attachmentName) | function | ×1 | ×1 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:29-32` |

<a id="interface-attachmentTraits"></a>

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:20-26` · constant · ×5 files · ×5 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

Everything that differs between attachment kinds, in one place.

<a id="interface-attachmentName"></a>

**`attachmentName`** · `src/frontend/lib/domain/canvasAttachments.ts:29-32` · function · ×1 files · ×1 uses

```ts
export function attachmentName(attachment: CanvasAttachment, shownName?: string): string
```

Title shown on an attachment window; `shownName` is the display name its project gives the file, if any.
