# `src/frontend/lib/canvasExport.ts`

Draws a canvas's ink, text and images into a PNG or JPEG image for export and screenshots

The live canvas is made of page elements, so an image of it has to be drawn anew. This file paints strokes, highlights, text boxes and pictures onto an offscreen canvas and encodes the result.

Consumes:
- Image bytes fetched through the data layer
- The page's handwriting font variable, for text boxes

Provides:
- A fixed page region as PNG bytes, a crop around all content as JPEG, and plain strokes at a given size as JPEG
- Already decoded images, such as a rendered PDF page, can be drawn without fetching them again

Invariants:
- Drawing order is images, then highlights, then pen ink, then text
- All highlights share one translucent layer, so overlapping ones do not get darker

Facts:
- Images are fetched as bytes instead of through a cross-origin image element: the browser's cached copy, loaded without CORS, would make that request fail and drop the image
- An image that fails to load is skipped with a console warning, not reported to the caller
- Output is drawn at twice the size
- Cropping to content rejects when there is nothing to draw
- Ink keeps its stored colour here, not the theme's display colour

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/diagramDrawing.ts`](diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](domain/diagramGeometry.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](drawing.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](../features/editor/canvas/attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../features/editor/canvas/exportCanvasPdf.ts.md)
- [`src/frontend/lib/canvasRender.ts`](canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderPageToPng`](#interface-renderPageToPng) | function | ×2 | ×2 | A page region as PNG on white; an image that cannot be fetched is left out. | `src/frontend/lib/canvasExport.ts:246-261` |
| [`CanvasEmbedRect`](#interface-CanvasEmbedRect) | interface | ×1 | ×1 | An already decoded image, such as a rendered PDF page, drawn `width` wide and `width * aspect` high. | `src/frontend/lib/canvasExport.ts:156-162` |
| [`EmbedRect`](#interface-EmbedRect) | interface | ×1 | ×1 | An image to fetch and draw at canvas position (x, y), `width` wide; its height follows the source image. | `src/frontend/lib/canvasExport.ts:10-15` |
| [`renderCanvasToJpeg`](#interface-renderCanvasToJpeg) | function | ×1 | ×1 | JPEG on white, cropped to the content plus `padding`; rejects when there is nothing to render. | `src/frontend/lib/canvasExport.ts:276-286` |
| [`renderStrokesToJpeg`](#interface-renderStrokesToJpeg) | function | ×1 | ×1 |  | `src/frontend/lib/canvasExport.ts:288-295` |
| [`DiagramData`](#interface-DiagramData) | interface | ×0 | ×0 | The shapes and connections to draw, and how. | `src/frontend/lib/canvasExport.ts:28-32` |

<a id="interface-renderPageToPng"></a>

**`renderPageToPng`** · `src/frontend/lib/canvasExport.ts:246-261` · function · ×2 files · ×2 uses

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
  diagram?: DiagramData,
): Promise<Uint8Array>
```

A page region as PNG on white; an image that cannot be fetched is left out.

<a id="interface-CanvasEmbedRect"></a>

**`CanvasEmbedRect`** · `src/frontend/lib/canvasExport.ts:156-162` · interface · ×1 files · ×1 uses

```ts
export interface CanvasEmbedRect
```

An already decoded image, such as a rendered PDF page, drawn `width` wide and `width * aspect` high.

<a id="interface-EmbedRect"></a>

**`EmbedRect`** · `src/frontend/lib/canvasExport.ts:10-15` · interface · ×1 files · ×1 uses

```ts
export interface EmbedRect
```

An image to fetch and draw at canvas position (x, y), `width` wide; its height follows the source image.

<a id="interface-renderCanvasToJpeg"></a>

**`renderCanvasToJpeg`** · `src/frontend/lib/canvasExport.ts:276-286` · function · ×1 files · ×1 uses

```ts
export async function renderCanvasToJpeg(strokes: StrokeData[], padding = 20, images: EmbedRect[] = [], texts: TextData[] = [], diagram?: DiagramData): Promise<Blob>
```

JPEG on white, cropped to the content plus `padding`; rejects when there is nothing to render.

<a id="interface-renderStrokesToJpeg"></a>

**`renderStrokesToJpeg`** · `src/frontend/lib/canvasExport.ts:288-295` · function · ×1 files · ×1 uses

```ts
export async function renderStrokesToJpeg(
  strokes: StrokeData[],
  width: number,
  height: number,
  bgColor: string,
): Promise<Blob>
```

<a id="interface-DiagramData"></a>

**`DiagramData`** · `src/frontend/lib/canvasExport.ts:28-32` · interface · ×0 files · ×0 uses

```ts
export interface DiagramData
```

The shapes and connections to draw, and how.
