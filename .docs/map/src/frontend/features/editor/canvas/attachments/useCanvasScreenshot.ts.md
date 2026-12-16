# `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](../LazyCanvas.ts.md)
- [`src/frontend/lib/canvasExport.ts`](../../../../lib/canvasExport.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/canvasRender.ts`](../../../../lib/domain/canvasRender.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasScreenshot`](#interface-useCanvasScreenshot) | function | ×1 | ×1 | Rasterizes a canvas-space rectangle, hands it to `CanvasCaptureContext` and copies it to the clipboard as PNG; only the… | `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts:18-52` |

<a id="interface-useCanvasScreenshot"></a>

**`useCanvasScreenshot`** · `src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts:18-52` · function · ×1 files · ×1 uses

```ts
export function useCanvasScreenshot({ liveRef, containerRef, screenToCanvas }: CanvasScreenshotOptions)
```

Rasterizes a canvas-space rectangle, hands it to `CanvasCaptureContext` and copies it to the clipboard as PNG; only the latest capture goes out.
