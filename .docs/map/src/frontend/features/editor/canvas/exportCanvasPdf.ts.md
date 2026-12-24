# `src/frontend/features/editor/canvas/exportCanvasPdf.ts`

Exports a canvas's pages as a PDF file into its project; currently not reachable from the UI.

No UI calls it: it is kept on purpose until the export gets a new place in the app.

Consumes:
- The page rasterizer shared with canvas screenshots
- The binary document API, which stores the PDF in the project

Provides:
- One A4 PDF page per page frame, named after the canvas file

Facts:
- Unused code here is intended, do not remove it as dead code
- A canvas without page frames exports nothing and reports no error
- Pages are embedded as images, so text in the PDF is not selectable
- Attachment windows are not part of the export, only ink, image frames and text notes
- The PDF library is imported lazily because it is heavy

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/canvasExport.ts`](../../../lib/canvasExport.ts.md)
- [`src/frontend/lib/canvasRender.ts`](../../../lib/canvasRender.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exportCanvasPdf`](#interface-exportCanvasPdf) | function | ×0 | ×0 | Store a canvas's pages as `&lt;name>.pdf` in its project. No UI calls it at present: the user wants it kept for re-homing. | `src/frontend/features/editor/canvas/exportCanvasPdf.ts:8-24` |

<a id="interface-exportCanvasPdf"></a>

**`exportCanvasPdf`** · `src/frontend/features/editor/canvas/exportCanvasPdf.ts:8-24` · function · ×0 files · ×0 uses

```ts
export async function exportCanvasPdf(canvasDocument: CanvasDocument, slug: string, filename: string): Promise<void>
```

Store a canvas's pages as `<name>.pdf` in its project. No UI calls it at present: the user wants it kept for re-homing.
