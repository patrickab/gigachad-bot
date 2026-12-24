# `src/frontend/components/content/pdf/pdfCanvas.ts`

Canvas helpers of the PDF viewer: sharp pages at any screen scaling, and small stand-in pictures of pages.

Consumes:
- The browser's device pixel ratio, which changes with browser zoom and between monitors

Provides:
- A live device pixel ratio for components
- Canvas sizes that put each bitmap pixel on exactly one device pixel
- Low-resolution page pictures, copied from a drawn page or rendered off screen with a cancellable task
- Freeing of a canvas's memory

Invariants:
- The media query for the pixel ratio must be renewed on each change, since a query only matches the ratio it was built for

Facts:
- react-pdf rounds the CSS size and the bitmap size separately; at fractional ratios such as 1.25 that mismatch makes the browser resample, which blurs the page

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](pdfLayout.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPageSlot.tsx`](PdfPageSlot.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RenderTask`](#interface-RenderTask) | type | ×1 | ×1 |  | `src/frontend/components/content/pdf/pdfCanvas.ts:8` |
| [`mapCanvasToDevicePixels`](#interface-mapCanvasToDevicePixels) | function | ×1 | ×1 | Size the canvas to exactly bitmap / DPR so every bitmap pixel lands on one device pixel. | `src/frontend/components/content/pdf/pdfCanvas.ts:35-39` |
| [`releaseCanvas`](#interface-releaseCanvas) | function | ×1 | ×2 | Free a canvas' bitmap and hide it. | `src/frontend/components/content/pdf/pdfCanvas.ts:42-47` |
| [`renderPlaceholder`](#interface-renderPlaceholder) | function | ×1 | ×1 | Rasterize a page at PLACEHOLDER_WIDTH into a scratch canvas, `onRenderTask` hands out the task for cancelling. | `src/frontend/components/content/pdf/pdfCanvas.ts:62-73` |
| [`showPlaceholder`](#interface-showPlaceholder) | function | ×1 | ×2 | Draw `source` into `target` scaled down to at most PLACEHOLDER_WIDTH px wide, and show it. | `src/frontend/components/content/pdf/pdfCanvas.ts:50-59` |
| [`useDevicePixelRatio`](#interface-useDevicePixelRatio) | function | ×1 | ×1 | Live `window.devicePixelRatio`, it changes with browser zoom and when moving between monitors. | `src/frontend/components/content/pdf/pdfCanvas.ts:26-28` |

<a id="interface-RenderTask"></a>

**`RenderTask`** · `src/frontend/components/content/pdf/pdfCanvas.ts:8` · type · ×1 files · ×1 uses

```ts
export type RenderTask
```

<a id="interface-mapCanvasToDevicePixels"></a>

**`mapCanvasToDevicePixels`** · `src/frontend/components/content/pdf/pdfCanvas.ts:35-39` · function · ×1 files · ×1 uses

```ts
export function mapCanvasToDevicePixels(canvas: HTMLCanvasElement | null | undefined, devicePixelRatio: number)
```

Size the canvas to exactly bitmap / DPR so every bitmap pixel lands on one device pixel.

- react-pdf floors the CSS size independently of the truncated bitmap size
- At fractional DPRs (1.25, 1.5) that mismatch makes the browser resample, i.e. blur

<a id="interface-releaseCanvas"></a>

**`releaseCanvas`** · `src/frontend/components/content/pdf/pdfCanvas.ts:42-47` · function · ×1 files · ×2 uses

```ts
export function releaseCanvas(canvas: HTMLCanvasElement | null)
```

Free a canvas' bitmap and hide it.

<a id="interface-renderPlaceholder"></a>

**`renderPlaceholder`** · `src/frontend/components/content/pdf/pdfCanvas.ts:62-73` · function · ×1 files · ×1 uses

```ts
export async function renderPlaceholder(pdf: PdfDocument, pageNumber: number, onRenderTask: (task: RenderTask | null) => void): Promise<HTMLCanvasElement>
```

Rasterize a page at PLACEHOLDER_WIDTH into a scratch canvas, `onRenderTask` hands out the task for cancelling.

<a id="interface-showPlaceholder"></a>

**`showPlaceholder`** · `src/frontend/components/content/pdf/pdfCanvas.ts:50-59` · function · ×1 files · ×2 uses

```ts
export function showPlaceholder(target: HTMLCanvasElement, source: HTMLCanvasElement)
```

Draw `source` into `target` scaled down to at most PLACEHOLDER_WIDTH px wide, and show it.

<a id="interface-useDevicePixelRatio"></a>

**`useDevicePixelRatio`** · `src/frontend/components/content/pdf/pdfCanvas.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function useDevicePixelRatio(): number
```

Live `window.devicePixelRatio`, it changes with browser zoom and when moving between monitors.
