# `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`

Read-only canvas view of a generated chat artifact: a Mermaid or markmap note, or a Plotly figure.

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/HostScaleContext.ts`](../../../../contexts/HostScaleContext.ts.md)
- [`src/frontend/features/editor/useEditorView.ts`](../../useEditorView.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](CanvasAttachmentWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDocumentAttachment`](#interface-CanvasDocumentAttachment) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx:36-69` |

<a id="interface-CanvasDocumentAttachment"></a>

**`CanvasDocumentAttachment`** · `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx:36-69` · function · ×1 files · ×1 uses

```tsx
export function CanvasDocumentAttachment({ path, hostScale, plotFrame, collapsed }: {
  path: string
  hostScale: number
  /** Layout width (px) and CSS scale for a plot; null renders it at its window size (fullscreen). */
  plotFrame: { width: number; scale: number } | null
  collapsed: boolean
})
```
