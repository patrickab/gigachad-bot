# `src/frontend/features/editor/canvas/exportCanvasPdf.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](../../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/canvasExport.ts`](../../../lib/canvasExport.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/canvasRender.ts`](../../../lib/domain/canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exportCanvasPdf`](#interface-exportCanvasPdf) | function | ×0 | ×0 | Store a canvas's pages as `&lt;name>.pdf` in its project. No UI calls it at present: the user wants it kept for re-homing. | `src/frontend/features/editor/canvas/exportCanvasPdf.ts:7-23` |

<a id="interface-exportCanvasPdf"></a>

**`exportCanvasPdf`** · `src/frontend/features/editor/canvas/exportCanvasPdf.ts:7-23` · function · ×0 files · ×0 uses

```ts
export async function exportCanvasPdf(canvasDocument: CanvasDocument, slug: string, filename: string): Promise<void>
```

Store a canvas's pages as `<name>.pdf` in its project. No UI calls it at present: the user wants it kept for re-homing.
