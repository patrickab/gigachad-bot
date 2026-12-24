# `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`

Shows a Markdown note or a Plotly plot read-only inside a canvas window.

These documents are any Markdown note or plot the canvas's add menu lists, among them artifacts generated in a chat, such as Mermaid diagrams, mind maps and plots, rendered by the same components as elsewhere in the app.

Consumes:
- The file's text through the file viewer
- The shared Markdown and plot renderers

Provides:
- Hands the canvas zoom to the Markdown content, so a mind map with its own viewport magnifies with the canvas

Invariants:
- A plot must be laid out at a width that does not change during a zoom gesture, otherwise Plotly redraws on every frame

Facts:
- The file name decides the view: .plot.json is a plot, everything else is treated as Markdown
- While a zoom runs the plot is hidden behind a placeholder and redraws once the zoom has settled
- Load failures and malformed plots show a message in the window

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/HostScaleContext.ts`](../../../../contexts/HostScaleContext.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](CanvasAttachmentWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDocumentAttachment`](#interface-CanvasDocumentAttachment) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx:35-68` |

<a id="interface-CanvasDocumentAttachment"></a>

**`CanvasDocumentAttachment`** · `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx:35-68` · function · ×1 files · ×1 uses

```tsx
export function CanvasDocumentAttachment({ path, hostScale, plotFrame, collapsed }: {
  path: string
  hostScale: number
  /** Layout width (px) and CSS scale for a plot; null renders it at its window size (fullscreen). */
  plotFrame: { width: number; scale: number } | null
  collapsed: boolean
})
```
