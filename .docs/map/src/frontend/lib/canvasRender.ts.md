# `src/frontend/lib/canvasRender.ts`

Turns a saved canvas document into a JPEG, for screenshots, PDF export and attaching it to a chat

It reads the stored canvas text, collects the images placed on it and hands everything to the canvas image exporter.

Consumes:
- The stored canvas document format and each attachment kind's rule on whether it belongs in exports
- Raw file URLs of the backend for the images

Provides:
- A JPEG of the canvas, or null when it holds no ink, text or images

Facts:
- Only image frames and exportable attachments with a path are drawn; other frames are left out

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/canvasExport.ts`](canvasExport.ts.md)
- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/chat/useProjectDocuments.ts`](../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](../features/editor/canvas/attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../features/editor/canvas/exportCanvasPdf.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`imageFrameEmbeds`](#interface-imageFrameEmbeds) | function | ×3 | ×3 | Embed rects of a canvas's image frames. | `src/frontend/lib/canvasRender.ts:8-12` |
| [`renderCanvasTextToJpeg`](#interface-renderCanvasTextToJpeg) | function | ×1 | ×1 | Rasterize saved canvas text into a JPEG, or null when it holds no ink, text or images. | `src/frontend/lib/canvasRender.ts:24-30` |

<a id="interface-imageFrameEmbeds"></a>

**`imageFrameEmbeds`** · `src/frontend/lib/canvasRender.ts:8-12` · function · ×3 files · ×3 uses

```ts
export function imageFrameEmbeds(frames: readonly CanvasFrame[]): EmbedRect[]
```

Embed rects of a canvas's image frames.

<a id="interface-renderCanvasTextToJpeg"></a>

**`renderCanvasTextToJpeg`** · `src/frontend/lib/canvasRender.ts:24-30` · function · ×1 files · ×1 uses

```ts
export async function renderCanvasTextToJpeg(text: string): Promise<Blob | null>
```

Rasterize saved canvas text into a JPEG, or null when it holds no ink, text or images.
