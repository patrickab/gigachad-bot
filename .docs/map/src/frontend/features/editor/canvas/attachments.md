# `src/frontend/features/editor/canvas/attachments`

Content placed on a drawing canvas besides ink: pages, images, and live windows with PDFs, documents or canvases.

Besides ink and text notes, a canvas holds two kinds of placed content. Frames are pages and images that lie below the ink and are drawn over; attachment windows are interactive HTML over the canvas, showing a PDF, document, architecture diagram or nested canvas. The plus menu or a paste starts an insertion, which `useCanvasInsert.ts` writes into the canvas document as one undo step; `useCanvasAttachments.ts` then handles renaming, fullscreen and removal, and has windows and image frames follow renames and removals of their files, except for a share link's guest. State a viewer reports back, such as the current PDF page, is saved without an undo step. Measured sizes and the fullscreen window are not saved. Canvases can lie inside each other, so `canvasTransfer.ts` keeps a registry of the mounted ones to find where dragged ink is dropped, and checks by containment in the page whether an event landed in one of a canvas's own windows. Screenshots redraw ink, frames and text notes from the document and copy the PDF pages rendered on screen; nothing else of the live windows appears in them. A failed rename, pasted image or screenshot is reported to the canvas's one failure line, shown at the add menu or window it belongs to when that is on screen.

## Boundaries

- Must not import the canvas editor to show a nested canvas: the editor passes in the render function, which avoids an import cycle

## Where to change

- Let a new kind of content be placed on the canvas: `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`, `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`, `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`
- Change how windows follow a renamed or deleted file: `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`, `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                                          | Description |
| ----------------------------------------------------------------------------- | --- |
| [`CanvasAddMenu.tsx`](attachments/CanvasAddMenu.tsx.md)                       | The canvas's plus menu: places pages, project files, architecture diagrams and other canvases on it. |
| [`CanvasAttachmentWindow.tsx`](attachments/CanvasAttachmentWindow.tsx.md)     | A live window on the canvas showing a PDF, document, architecture diagram or nested canvas. |
| [`CanvasDocumentAttachment.tsx`](attachments/CanvasDocumentAttachment.tsx.md) | Shows a Markdown note or a Plotly plot read-only inside a canvas window. |
| [`CanvasFrameView.tsx`](attachments/CanvasFrameView.tsx.md)                   | Draws a page or an image lying on the canvas, with its move, resize and delete controls. |
| [`canvasTransfer.ts`](attachments/canvasTransfer.ts.md)                       | Lets selected ink be dragged from one canvas into another, such as into or out of a nested canvas window. |
| [`useCanvasAttachments.ts`](attachments/useCanvasAttachments.ts.md)           | Manages frames and attachment windows once they are on the canvas: size ratio, title, fullscreen, removal, their files. |
| [`useCanvasInsert.ts`](attachments/useCanvasInsert.ts.md)                     | Puts new content on a canvas: pages, images, attachment windows and images pasted from the clipboard. |
| [`useCanvasScreenshot.ts`](attachments/useCanvasScreenshot.ts.md)             | Captures a dragged rectangle of the canvas as a PNG, for the clipboard and the canvas's chat. |

## Imports from

- [`src/frontend/components/content/`](../../../components/content.md)
- [`src/frontend/components/content/pdf/`](../../../components/content/pdf.md)
- [`src/frontend/components/diagram/`](../../../components/diagram.md)
- [`src/frontend/components/ui/`](../../../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../../../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../../../contexts.md)
- [`src/frontend/features/editor/`](../../editor.md)
- [`src/frontend/features/editor/architecture/`](../architecture.md)
- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/canvas/selection/`](selection.md)
- [`src/frontend/features/editor/pdf/`](../pdf.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/client/`](../../../lib/client.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/canvas/camera/`](camera.md)
- [`src/frontend/features/editor/canvas/selection/`](selection.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasAddMenu`](attachments/CanvasAddMenu.tsx.md#interface-CanvasAddMenu) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx:63-179` |
| [`CanvasAttachmentWindow`](attachments/CanvasAttachmentWindow.tsx.md#interface-CanvasAttachmentWindow) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx:52-153` |
| [`CanvasFrameView`](attachments/CanvasFrameView.tsx.md#interface-CanvasFrameView) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:23-101` |
| [`StrokeDrop`](attachments/canvasTransfer.ts.md#interface-StrokeDrop) | type | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:7` |
| [`dropTargetAt`](attachments/canvasTransfer.ts.md#interface-dropTargetAt) | function | ×1 | ×1 | Innermost registered surface under the point, null when that is `self`, the one dragged from. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:30-38` |
| [`isInOwnAttachment`](attachments/canvasTransfer.ts.md#interface-isInOwnAttachment) | function | ×1 | ×1 | Whether `target` lies in an attachment window on the canvas `el`, not in one that `el` itself lies in. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:41-44` |
| [`registerDropTarget`](attachments/canvasTransfer.ts.md#interface-registerDropTarget) | function | ×1 | ×1 | Returns the unregister function. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:11-14` |
| [`remapAcrossCanvases`](attachments/canvasTransfer.ts.md#interface-remapAcrossCanvases) | function | ×1 | ×1 | The stroke in the units of `to`, at the same place and thickness on screen. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:17-27` |
| [`useCanvasAttachments`](attachments/useCanvasAttachments.ts.md#interface-useCanvasAttachments) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts:33-123` |
| [`useCanvasInsert`](attachments/useCanvasInsert.ts.md#interface-useCanvasInsert) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts:27-104` |
| [`useCanvasScreenshot`](attachments/useCanvasScreenshot.ts.md#interface-useCanvasScreenshot) | function | ×1 | ×1 | Takes the rectangle between two canvas points; only the latest capture goes out or reports a failure. | `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts:27-69` |

**`CanvasAddMenu`** · `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx:63-179` · function · ×1 files · ×1 uses

```tsx
export function CanvasAddMenu({ popover, slug, depth, docPath, onAddPage, onAddImage, onAddPdf, onAddDocument, onAddArchitecture, onAddNewCanvas, onAddCanvasFile, onRenameDocument, failure, onDismissFailure, onDocumentDeleted }: CanvasAddMenuProps)
```

**`CanvasAttachmentWindow`** · `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx:52-153` · function · ×1 files · ×1 uses

```tsx
export function CanvasAttachmentWindow({
  attachment: att, shownName, scale, offset, pdfAspect, full, inert,
  onDragStart, onToggleFullscreen, onRemove, onPatch, onRetitle, failure, onDismissFailure, onPdfAspect, pdfPen, renderNestedCanvas,
}: CanvasAttachmentWindowProps)
```

**`CanvasFrameView`** · `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:23-101` · function · ×1 files · ×1 uses

```tsx
export function CanvasFrameView({ frame: f, aspect, scale, onDragStart, onRemove, onAspect }: CanvasFrameViewProps)
```

**`StrokeDrop`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:7` · type · ×1 files · ×1 uses

```ts
export type StrokeDrop
```

**`dropTargetAt`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:30-38` · function · ×1 files · ×1 uses

```ts
export function dropTargetAt(x: number, y: number, self: HTMLElement | null): StrokeDrop | null
```

Innermost registered surface under the point, null when that is `self`, the one dragged from.

**`isInOwnAttachment`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function isInOwnAttachment(target: EventTarget | null, el: HTMLElement): boolean
```

Whether `target` lies in an attachment window on the canvas `el`, not in one that `el` itself lies in.

**`registerDropTarget`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:11-14` · function · ×1 files · ×1 uses

```ts
export function registerDropTarget(el: HTMLElement, drop: StrokeDrop): () => void
```

Returns the unregister function.

**`remapAcrossCanvases`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:17-27` · function · ×1 files · ×1 uses

```ts
export function remapAcrossCanvases(stroke: StrokeData, from: CanvasSurface, to: CanvasSurface): StrokeData
```

The stroke in the units of `to`, at the same place and thickness on screen.

**`useCanvasAttachments`** · `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts:33-123` · function · ×1 files · ×1 uses

```ts
export function useCanvasAttachments({ liveRef, commit, applyChange, applyOutsideChange, slug, isGuest, beginAction }: CanvasAttachmentsOptions)
```

**`useCanvasInsert`** · `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts:27-104` · function · ×1 files · ×1 uses

```ts
export function useCanvasInsert({ liveRef, commit, pointAtCenter, slug, depth, isTabActive, isPasteTarget, beginAction }: CanvasInsertOptions)
```

**`useCanvasScreenshot`** · `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts:27-69` · function · ×1 files · ×1 uses

```ts
export function useCanvasScreenshot({ liveRef, containerRef, screenToCanvas, beginAction }: CanvasScreenshotOptions)
```

Takes the rectangle between two canvas points; only the latest capture goes out or reports a failure.
