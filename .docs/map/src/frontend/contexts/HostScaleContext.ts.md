# `src/frontend/contexts/HostScaleContext.ts`

Tells embedded content the zoom of the canvas it sits in, so it can magnify along with it.

A viewport embedded in a canvas is scaled by that canvas's zoom. Renderers deep inside an attachment, such as a mind map in a markdown document, read this value to scale the way nested canvases and graphs do.

Provides:
- The effective host zoom, 1 outside any canvas

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HostScaleContext`](#interface-HostScaleContext) | constant | ×2 | ×3 | Effective zoom of the canvas an embedded viewport sits in (1 outside a canvas). Renderers deep inside an attachment… | `src/frontend/contexts/HostScaleContext.ts:6` |

<a id="interface-HostScaleContext"></a>

**`HostScaleContext`** · `src/frontend/contexts/HostScaleContext.ts:6` · constant · ×2 files · ×3 uses

```ts
export const HostScaleContext
```

Effective zoom of the canvas an embedded viewport sits in (1 outside a canvas).
Renderers deep inside an attachment (e.g. a markmap inside a markdown document)
read it to magnify with their host the way nested canvases and graphs do.
