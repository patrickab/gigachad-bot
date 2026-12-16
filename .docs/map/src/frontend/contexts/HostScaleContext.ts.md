# `src/frontend/contexts/HostScaleContext.ts`

?

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../components/content/LaTeXMarkdown.tsx.md)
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
