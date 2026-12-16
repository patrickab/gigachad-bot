# `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`

?

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`](../../architecture/LazyArchitectureWindow.ts.md)
- [`src/frontend/features/editor/canvas/CanvasResizeHandle.tsx`](../CanvasResizeHandle.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](../../pdf/LazyAnnotatedPdfViewer.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasAttachmentWindow`](#interface-CanvasAttachmentWindow) | function | ×1 | ×1 | A live, scrollable window over the canvas for a PDF, document, architecture diagram or nested canvas. Never baked into… | `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx:52-147` |

<a id="interface-CanvasAttachmentWindow"></a>

**`CanvasAttachmentWindow`** · `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx:52-147` · function · ×1 files · ×1 uses

```tsx
export function CanvasAttachmentWindow({
  attachment: att, shownName, scale, settledScale, offset, pdfAspect, full, inert,
  onDragStart, onToggleFullscreen, onRemove, onPatch, onRetitle, onPdfAspect, pdfPen, renderNestedCanvas,
}: CanvasAttachmentWindowProps)
```

A live, scrollable window over the canvas for a PDF, document, architecture diagram or nested canvas. Never baked into export.

- A borderless card lying on the canvas. Its title, buttons and resize grip show on hover or focus (always on touch screens)
- Picked up by its title bar or grip it lifts: a deeper shadow until the release
