# `src/frontend/features/editor/canvas/exportCanvasPdf.ts`

Stores a canvas's pages as a PDF in its project; deliberately kept with no caller.

Header and doc comment say the user wants it kept for re-homing; nothing imports it.

Consumes:
- pdf-lib (lazy import)
- renderPageToPng, imageFrameEmbeds
- writeBinaryDocument from @/lib/client

Provides:
- exportCanvasPdf

Facts:
- No importer anywhere, by explicit user decision recorded in the file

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
