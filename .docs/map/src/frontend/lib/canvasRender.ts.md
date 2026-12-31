# `src/frontend/lib/canvasRender.ts`

Turns a saved canvas document into a JPEG to attach to a chat, and places its images for PDF export and screenshots

It reads the stored canvas text, collects the image frames placed on it and hands them with ink and texts to the canvas image exporter.

Consumes:
- The stored canvas document format
- Raw file URLs of the backend for the images

Provides:
- A JPEG of the canvas with a flag saying whether windows are missing from it, or null when it holds no ink, text or image frame with a path

Facts:
- Windows on the canvas (documents, canvases, architecture, PDFs) and page frames are neither fetched nor drawn
- The missing-windows flag counts the canvas's attachments, not page frames
- An image that cannot be loaded is skipped; the render rejects when nothing else is left to draw

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/canvasExport.ts`](canvasExport.ts.md)
- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](domain/canvasDocument.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/chat/useProjectDocuments.ts`](../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](../features/editor/canvas/attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../features/editor/canvas/exportCanvasPdf.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`imageFrameEmbeds`](#interface-imageFrameEmbeds) | function | ×2 | ×2 |  | `src/frontend/lib/canvasRender.ts:7-11` |
| [`renderCanvasTextToJpeg`](#interface-renderCanvasTextToJpeg) | function | ×1 | ×1 | Null when the canvas holds no ink, text, shapes or images. | `src/frontend/lib/canvasRender.ts:19-26` |
| [`CanvasPicture`](#interface-CanvasPicture) | interface | ×0 | ×0 |  | `src/frontend/lib/canvasRender.ts:13-16` |

<a id="interface-imageFrameEmbeds"></a>

**`imageFrameEmbeds`** · `src/frontend/lib/canvasRender.ts:7-11` · function · ×2 files · ×2 uses

```ts
export function imageFrameEmbeds(frames: readonly CanvasFrame[]): EmbedRect[]
```

<a id="interface-renderCanvasTextToJpeg"></a>

**`renderCanvasTextToJpeg`** · `src/frontend/lib/canvasRender.ts:19-26` · function · ×1 files · ×1 uses

```ts
export async function renderCanvasTextToJpeg(text: string): Promise<CanvasPicture | null>
```

Null when the canvas holds no ink, text, shapes or images.

<a id="interface-CanvasPicture"></a>

**`CanvasPicture`** · `src/frontend/lib/canvasRender.ts:13-16` · interface · ×0 files · ×0 uses

```ts
export interface CanvasPicture
```
