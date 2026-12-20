# `src/frontend/lib/domain/canvasAttachments.ts`

Per-kind traits of canvas attachment windows: default size, fixed height, rename behaviour, export exclusion, titles.

attachmentTraits is the one table of what differs between pdf, canvas, architecture-graph and document attachments.

Consumes:
- lib/domain/canvasDocument.ts

Provides:
- attachmentTraits
- attachmentName

Invariants:
- PDF attachments are excludedFromExport (not rasterized into canvas images)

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
