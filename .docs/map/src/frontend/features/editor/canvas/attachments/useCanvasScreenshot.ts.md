# `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`

Captures a dragged rectangle of the canvas as a PNG, for the clipboard and the canvas's chat.

Consumes:
- The canvas rasterizer shared with exports
- PDF pages already rendered on screen, found through the attachment marker and the PDF library's page class
- The canvas's failure reporting

Provides:
- Hands the PNG to the capture context, whose provider can attach it to a chat, and copies it to the clipboard
- A failed capture or copy told on the canvas

Invariants:
- Only the latest capture is delivered or reports its outcome; an earlier one that finishes late is dropped

Facts:
- The image is drawn from the document, not from the screen: text notes appear as source text, but of the attachment windows only PDF pages do, not nested canvases, plots, Markdown documents or architecture
- Drags smaller than 4 canvas units count as accidents and capture nothing
- On pages without TLS the browser gives no clipboard, so the copy fails there; the chat still gets the image and the message says it was not copied

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](../LazyCanvas.ts.md)
- [`src/frontend/features/editor/canvas/canvasFailures.tsx`](../canvasFailures.tsx.md)
- [`src/frontend/lib/canvasExport.ts`](../../../../lib/canvasExport.ts.md)
- [`src/frontend/lib/canvasRender.ts`](../../../../lib/canvasRender.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasScreenshot`](#interface-useCanvasScreenshot) | function | ×1 | ×1 | Takes the rectangle between two canvas points; only the latest capture goes out or reports a failure. | `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts:28-70` |

<a id="interface-useCanvasScreenshot"></a>

**`useCanvasScreenshot`** · `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts:28-70` · function · ×1 files · ×1 uses

```ts
export function useCanvasScreenshot({ liveRef, containerRef, screenToCanvas, beginAction }: CanvasScreenshotOptions)
```

Takes the rectangle between two canvas points; only the latest capture goes out or reports a failure.
