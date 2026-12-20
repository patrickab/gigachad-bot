# `src/frontend/lib/canvasExport.ts`

Renders a canvas (strokes, highlights and embedded images) to a PNG for export.

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/drawing.ts`](drawing.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/DrawingCanvas.tsx`](../features/chat/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](../features/editor/canvas/attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../features/editor/canvas/exportCanvasPdf.ts.md)
- [`src/frontend/lib/canvasRender.ts`](canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderCanvasToJpeg`](#interface-renderCanvasToJpeg) | function | ×2 | ×2 | Crops to the bounding box of all content plus `padding`. Rejects when there is nothing to render. | `src/frontend/lib/canvasExport.ts:209-217` |
| [`renderPageToPng`](#interface-renderPageToPng) | function | ×2 | ×2 | Page region as PNG bytes on white. Embeds are fetched images plus already-decoded canvas images. | `src/frontend/lib/canvasExport.ts:179-193` |
| [`CanvasEmbedRect`](#interface-CanvasEmbedRect) | interface | ×1 | ×1 | A rendered PDF page already lives in a same-origin canvas. Reuse that decoded bitmap for whiteboard screenshots instead… | `src/frontend/lib/canvasExport.ts:88-94` |
| [`EmbedRect`](#interface-EmbedRect) | interface | ×1 | ×2 | An image to fetch and draw at canvas position (x, y), `width` wide; its height follows the source image. | `src/frontend/lib/canvasExport.ts:8-13` |
| [`renderStrokesToJpeg`](#interface-renderStrokesToJpeg) | function | ×1 | ×1 |  | `src/frontend/lib/canvasExport.ts:219-226` |

<a id="interface-renderCanvasToJpeg"></a>

**`renderCanvasToJpeg`** · `src/frontend/lib/canvasExport.ts:209-217` · function · ×2 files · ×2 uses

```ts
export async function renderCanvasToJpeg(strokes: StrokeData[], padding = 20, images: EmbedRect[] = [], texts: TextData[] = []): Promise<Blob>
```

Crops to the bounding box of all content plus `padding`. Rejects when there is nothing to render.

<a id="interface-renderPageToPng"></a>

**`renderPageToPng`** · `src/frontend/lib/canvasExport.ts:179-193` · function · ×2 files · ×2 uses

```ts
export async function renderPageToPng(
  strokes: StrokeData[],
  pageX: number,
  pageY: number,
  pageW: number,
  pageH: number,
  images: EmbedRect[] = [],
  texts: TextData[] = [],
  canvasImages: CanvasEmbedRect[] = [],
): Promise<Uint8Array>
```

Page region as PNG bytes on white. Embeds are fetched images plus already-decoded canvas images.

<a id="interface-CanvasEmbedRect"></a>

**`CanvasEmbedRect`** · `src/frontend/lib/canvasExport.ts:88-94` · interface · ×1 files · ×1 uses

```ts
export interface CanvasEmbedRect
```

A rendered PDF page already lives in a same-origin canvas. Reuse that decoded
bitmap for whiteboard screenshots instead of fetching and rendering its source again.

<a id="interface-EmbedRect"></a>

**`EmbedRect`** · `src/frontend/lib/canvasExport.ts:8-13` · interface · ×1 files · ×2 uses

```ts
export interface EmbedRect
```

An image to fetch and draw at canvas position (x, y), `width` wide; its height follows the source image.

<a id="interface-renderStrokesToJpeg"></a>

**`renderStrokesToJpeg`** · `src/frontend/lib/canvasExport.ts:219-226` · function · ×1 files · ×1 uses

```ts
export async function renderStrokesToJpeg(
  strokes: StrokeData[],
  width: number,
  height: number,
  bgColor: string,
): Promise<Blob>
```
