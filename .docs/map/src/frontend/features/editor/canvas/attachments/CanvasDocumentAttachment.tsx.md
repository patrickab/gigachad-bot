# `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`

Shows a Markdown note or a Plotly plot read-only inside a canvas window, following its file.

These documents are any Markdown note or plot the canvas's add menu lists, among them artifacts generated in a chat, such as Mermaid diagrams, mind maps and plots, rendered by the same components as elsewhere in the app.

Consumes:
- The file's text through the file viewer
- File change notices for the path
- The shared decision of what a text file's content is
- The shared Markdown and plot renderers

Provides:
- Shows the file's new content after a change, keeping the last content until the new one is read
- A failed read or malformed plot after a change leaves the content shown
- A share link's guest does not follow the file
- Hands the canvas zoom to a generated diagram or mind map, so it magnifies with the canvas

State:
- The last successfully shown content, per path, in component state

Facts:
- A plot (`fileContentOf`: a .plot.json file or a Plotly figure in a .json file) is drawn, everything else is treated as Markdown
- A plot is laid out at the window's frame width and CSS-scaled; in fullscreen it uses the window's size
- Load failures and a .plot.json without a figure show a message only while no content is shown

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/diagram/PictureHost.tsx`](../../../../components/diagram/PictureHost.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/HostScaleContext.ts`](../../../../contexts/HostScaleContext.ts.md)
- [`src/frontend/features/editor/useEditorView.ts`](../../useEditorView.ts.md)
- [`src/frontend/hooks/useFollowedFile.ts`](../../../../hooks/useFollowedFile.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../../../../lib/domain/fileContent.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](CanvasAttachmentWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDocumentAttachment`](#interface-CanvasDocumentAttachment) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx:15-50` |

<a id="interface-CanvasDocumentAttachment"></a>

**`CanvasDocumentAttachment`** · `src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx:15-50` · function · ×1 files · ×1 uses

```tsx
export function CanvasDocumentAttachment({ path, isGuest, hostScale, plotFrame }: {
  path: string
  /** A share link's visitor may not follow the file. */
  isGuest: boolean
  hostScale: number
  /** Layout width (px) and CSS scale for a plot; null renders it at its window size (fullscreen). */
  plotFrame: { width: number; scale: number } | null
})
```
