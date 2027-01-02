# `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`

A live window on the canvas showing a PDF, document, architecture diagram or nested canvas.

It is the card around the content: title bar, rename, fullscreen, remove and resize, plus the choice of viewer per kind of attachment. The windows are interactive HTML lying over the canvas and are not part of exports, except that a canvas screenshot includes their rendered PDF pages.

Consumes:
- The canvas camera's settled zoom and pan, to position itself over the SVG
- The attachment kind's traits, which say whether its height is free or follows the content
- A function that renders a nested canvas, passed in to avoid an import cycle with the editor
- The failure of this window's own action, such as a refused rename
- Whether the user is a share link's guest
- The open editors' save-then-leave rule, for removal

Provides:
- A marker attribute on the window body that camera and screenshot code use to recognise attachment content
- The canvas's pen settings for writing on a PDF with a stylus
- The guest flag for the document and PDF bodies, which then do not follow their files
- The window's failed action shown under its title, dismissible
- The remove button removes the window only once the editors inside it have saved

Invariants:
- Fullscreen only restyles the wrapper: remounting the body would lose the state of the editor inside
- The window body is memoized without the pan offset, so panning must not add changing props to it
- The title bar height constant must match the rendered bar, because fixed-height bodies subtract it

State:
- Title editing, and the id of the pointer that lifted the window

Facts:
- The lifted look ends only on the release or cancel of the pointer that lifted it
- PDF layout width is capped because the viewer renders no wider than 900 px; a wider window is CSS-scaled up
- The other kinds use their real screen size without a transform, so pointer coordinates stay exact
- During screenshot mode the window ignores the pointer, so a capture can be dragged across it
- A fixed-height body shrinks to make room for the failure line

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`](../../architecture/LazyArchitectureWindow.ts.md)
- [`src/frontend/features/editor/canvas/CanvasResizeHandle.tsx`](../CanvasResizeHandle.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/canvas/canvasFailures.tsx`](../canvasFailures.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](../selection/useCanvasDrag.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](../../openDocuments.ts.md)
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
| [`CanvasAttachmentWindow`](#interface-CanvasAttachmentWindow) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx:55-158` |

<a id="interface-CanvasAttachmentWindow"></a>

**`CanvasAttachmentWindow`** · `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx:55-158` · function · ×1 files · ×1 uses

```tsx
export function CanvasAttachmentWindow({
  attachment: att, shownName, scale, offset, pdfAspect, full, inert,
  onDragStart, onToggleFullscreen, onRemove, onPatch, onRetitle, failure, onDismissFailure, onPdfAspect, pdfPen, isGuest, renderNestedCanvas,
}: CanvasAttachmentWindowProps)
```
