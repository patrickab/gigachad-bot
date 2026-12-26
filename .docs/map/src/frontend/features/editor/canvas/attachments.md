# `src/frontend/features/editor/canvas/attachments`

Content placed on a drawing canvas besides ink: pages, images, and live windows with PDFs, documents or canvases.

Besides ink and text notes, a canvas holds two kinds of placed content. Frames are pages and images that lie below the ink and are drawn over; attachment windows are interactive HTML over the canvas, showing a PDF, document, architecture diagram or nested canvas. The plus menu or a paste starts an insertion, which `useCanvasInsert.ts` writes into the canvas document as one undo step; `useCanvasAttachments.ts` then handles renaming, fullscreen and removal, and has windows and image frames follow renames and removals of their files, except for a share link's guest. State a viewer reports back, such as the current PDF page, is saved without an undo step. Measured sizes and the fullscreen window are not saved. Canvases can lie inside each other, so `canvasTransfer.ts` keeps a registry of the mounted ones to find where dragged ink is dropped, and checks by containment in the page whether an event landed in one of a canvas's own windows. Screenshots redraw ink, frames and text notes from the document and copy the PDF pages rendered on screen; nothing else of the live windows appears in them.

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
| [`CanvasAddMenu`](attachments/CanvasAddMenu.tsx.md#interface-CanvasAddMenu) | function | ×1 | ×1 | The toolbar's "+" popover: pages, project images/PDFs/documents, an architecture window and canvases. It shows the… | `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx:60-182` |
| [`CanvasAttachmentWindow`](attachments/CanvasAttachmentWindow.tsx.md#interface-CanvasAttachmentWindow) | function | ×1 | ×1 | A live, scrollable window over the canvas for a PDF, document, architecture diagram or nested canvas. Never baked into… | `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx:54-156` |
| [`CanvasFrameView`](attachments/CanvasFrameView.tsx.md#interface-CanvasFrameView) | function | ×1 | ×1 | A page or image frame: pointer-transparent content with a top drag band, resize corner and delete button. | `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:25-112` |
| [`StrokeDrop`](attachments/canvasTransfer.ts.md#interface-StrokeDrop) | type | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:15` |
| [`dropTargetAt`](attachments/canvasTransfer.ts.md#interface-dropTargetAt) | function | ×1 | ×1 | Innermost registered surface under the point, null when that is the one being dragged from. Walking up from the topmost… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:45-53` |
| [`inOwnAttachment`](attachments/canvasTransfer.ts.md#interface-inOwnAttachment) | function | ×1 | ×1 | True when an event landed in an attachment window that *this* surface owns — those (PDFs, nested canvases) handle their… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:60-63` |
| [`registerDropTarget`](attachments/canvasTransfer.ts.md#interface-registerDropTarget) | function | ×1 | ×1 | Register `el` as a drop surface; returns the unregister function. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:19-22` |
| [`remapAcrossCanvases`](attachments/canvasTransfer.ts.md#interface-remapAcrossCanvases) | function | ×1 | ×1 | Rewrite a stroke from one canvas's units into another's, going through client px, so it keeps both its position and its… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:28-38` |
| [`useCanvasAttachments`](attachments/useCanvasAttachments.ts.md#interface-useCanvasAttachments) | function | ×1 | ×1 | Frames and attachment windows once placed: measured aspects, removal, fullscreen, patches, retitles and following their… | `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts:35-117` |
| [`useCanvasInsert`](attachments/useCanvasInsert.ts.md#interface-useCanvasInsert) | function | ×1 | ×1 | Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images. | `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts:30-101` |
| [`useCanvasScreenshot`](attachments/useCanvasScreenshot.ts.md#interface-useCanvasScreenshot) | function | ×1 | ×1 | Rasterizes a canvas-space rectangle, hands it to `CanvasCaptureContext` and copies it to the clipboard as PNG; only the… | `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts:20-54` |

**`CanvasAddMenu`** · `src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx:60-182` · function · ×1 files · ×1 uses

```tsx
export function CanvasAddMenu({ slug, depth, docPath, onAddPage, onAddImage, onAddPdf, onAddDocument, onAddArchitecture, onAddNewCanvas, onAddCanvasFile, onDocumentDeleted }: CanvasAddMenuProps)
```

The toolbar's "+" popover: pages, project images/PDFs/documents, an architecture window and canvases.
It shows the shared list of the project's documents, or of the loose notes, so the sidebar and every menu agree. Only the outermost
editor offers other canvases, so a canvas window can hold a file without handing out more.
Documents (generated tool artifacts included) are renamed and deleted in place: a rename moves the file, canvases and chats follow its new path.

**`CanvasAttachmentWindow`** · `src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx:54-156` · function · ×1 files · ×1 uses

```tsx
export function CanvasAttachmentWindow({
  attachment: att, shownName, scale, offset, pdfAspect, full, inert,
  onDragStart, onToggleFullscreen, onRemove, onPatch, onRetitle, onPdfAspect, pdfPen, renderNestedCanvas,
}: CanvasAttachmentWindowProps)
```

A live, scrollable window over the canvas for a PDF, document, architecture diagram or nested canvas. Never baked into export.

- A borderless card lying on the canvas. Its title, buttons and resize grip show on hover or focus (always on touch screens)
- Picked up by its title bar or grip it lifts: a deeper shadow until the release

**`CanvasFrameView`** · `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:25-112` · function · ×1 files · ×1 uses

```tsx
export function CanvasFrameView({ frame: f, aspect, scale, onDragStart, onRemove, onAspect }: CanvasFrameViewProps)
```

A page or image frame: pointer-transparent content with a top drag band, resize corner and delete button.

**`StrokeDrop`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:15` · type · ×1 files · ×1 uses

```ts
export type StrokeDrop
```

**`dropTargetAt`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:45-53` · function · ×1 files · ×1 uses

```ts
export function dropTargetAt(x: number, y: number, self: HTMLElement | null): StrokeDrop | null
```

Innermost registered surface under the point, null when that is the one being dragged from.
Walking up from the topmost element picks a nested window over its host. The walk ends at `self`:
going on would hand a move inside a nested canvas to its host.

**`inOwnAttachment`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:60-63` · function · ×1 files · ×1 uses

```ts
export function inOwnAttachment(target: EventTarget | null, el: HTMLElement): boolean
```

True when an event landed in an attachment window that *this* surface owns — those
(PDFs, nested canvases) handle their own scroll and zoom, so the host must keep its
hands off. Containment is the whole point: a nested canvas's own container also sits
inside an attachment element, its own, and that one must still zoom itself. Native
listeners run before React's synthetic dispatch, so a JSX stopPropagation can't do it.

**`registerDropTarget`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:19-22` · function · ×1 files · ×1 uses

```ts
export function registerDropTarget(el: HTMLElement, drop: StrokeDrop): () => void
```

Register `el` as a drop surface; returns the unregister function.

**`remapAcrossCanvases`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:28-38` · function · ×1 files · ×1 uses

```ts
export function remapAcrossCanvases(stroke: StrokeData, from: CanvasSurface, to: CanvasSurface): StrokeData
```

Rewrite a stroke from one canvas's units into another's, going through client px, so
it keeps both its position and its size on screen. `width` is in canvas units, so it
takes the zoom ratio too — dropping into a canvas zoomed out 2× would otherwise double
the apparent pen thickness.

**`useCanvasAttachments`** · `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts:35-117` · function · ×1 files · ×1 uses

```ts
export function useCanvasAttachments({ liveRef, commit, applyChange, applyOutsideChange, slug, isGuest }: CanvasAttachmentsOptions)
```

Frames and attachment windows once placed: measured aspects, removal, fullscreen, patches, retitles and following their files and the add menu's deletes.

**`useCanvasInsert`** · `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts:30-101` · function · ×1 files · ×1 uses

```ts
export function useCanvasInsert({ liveRef, commit, pointAtCenter, slug, depth, active, isPasteTarget }: CanvasInsertOptions)
```

Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images.

**`useCanvasScreenshot`** · `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts:20-54` · function · ×1 files · ×1 uses

```ts
export function useCanvasScreenshot({ liveRef, containerRef, screenToCanvas }: CanvasScreenshotOptions)
```

Rasterizes a canvas-space rectangle, hands it to `CanvasCaptureContext` and copies it to the clipboard as PNG; only the latest capture goes out.
