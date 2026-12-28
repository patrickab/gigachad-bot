# `src/frontend/contexts/HostScaleContext.ts`

Tells embedded content the zoom of the canvas it sits in, so it can magnify along with it.

A viewport embedded in a canvas is scaled by that canvas's zoom. Renderers deep inside an attachment, such as a mind map in a markdown document, read this value to scale the way nested canvases and graphs do.

Provides:
- The effective host zoom, 1 outside any canvas

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imported by

- [`src/frontend/components/diagram/PictureFrame.tsx`](../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HostScaleContext`](#interface-HostScaleContext) | constant | ×2 | ×3 |  | `src/frontend/contexts/HostScaleContext.ts:4` |

<a id="interface-HostScaleContext"></a>

**`HostScaleContext`** · `src/frontend/contexts/HostScaleContext.ts:4` · constant · ×2 files · ×3 uses

```ts
export const HostScaleContext
```
