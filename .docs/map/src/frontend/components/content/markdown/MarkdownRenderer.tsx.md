# `src/frontend/components/content/markdown/MarkdownRenderer.tsx`

Draws the app's markdown with math, code, diagrams and copy as markdown, and makes it editable on request.

It is what `LaTeXMarkdown` loads on first use. It wires Streamdown to the app's theme, images and file links and to the editing layers beside it.

Consumes:
- Streamdown and the sibling modules for formulas, links, tables, blocks and copying
- The diagram frame and the theme
- The app's clipboard helper

Provides:
- One renderer registered with the loader as the module runs
- Task checkboxes, table cells and blocks that edit the source when `onContentChange` is set
- A click on a display equation copies its LaTeX; a failed copy says so under the equation for a moment
- Base64 raster `data:` images load only with `showsDataImages`, used for notebook outputs
- A `data-markdown-padded` mark on a root with the `padding` prop, which the stylesheet selects on

Invariants:
- Streamdown's `components` and `remarkPlugins` must stay referentially stable, or every block is parsed again
- The source read by edit handlers comes from a ref, so handlers do not change with streamed text

Facts:
- `showsDataImages` replaces the whole rehype chain, so it is not meant to be combined with `imageDirectory` or `fileLinks`
- A text that has streamed stays in Streamdown's streaming mode, so its end keeps the mounted nodes
- While a block is open the rendered text is held as it was
- The copy failure notice is an element with role alert added to the equation, because screen readers do not announce a mere mark

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../MissingFile.tsx.md)
- [`src/frontend/components/content/markdown/BlockLayer.tsx`](BlockLayer.tsx.md)
- [`src/frontend/components/content/markdown/Outline.tsx`](Outline.tsx.md)
- [`src/frontend/components/content/markdown/TableCellEditor.tsx`](TableCellEditor.tsx.md)
- [`src/frontend/components/content/markdown/addresses.ts`](addresses.ts.md)
- [`src/frontend/components/content/markdown/anchors.ts`](anchors.ts.md)
- [`src/frontend/components/content/markdown/boxGlyphs.ts`](boxGlyphs.ts.md)
- [`src/frontend/components/content/markdown/components.tsx`](components.tsx.md)
- [`src/frontend/components/content/markdown/formulas.tsx`](formulas.tsx.md)
- [`src/frontend/components/content/markdown/literalTags.ts`](literalTags.ts.md)
- [`src/frontend/components/content/markdown/loadRenderer.ts`](loadRenderer.ts.md)
- [`src/frontend/components/content/markdown/markdown.css`](markdown.css.md)
- [`src/frontend/components/content/markdown/markdownTables.ts`](markdownTables.ts.md)
- [`src/frontend/components/content/markdown/math.ts`](math.ts.md)
- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](selectionToMarkdown.ts.md)
- [`src/frontend/components/content/markdown/sourceBlocks.ts`](sourceBlocks.ts.md)
- [`src/frontend/components/diagram/PictureFrame.tsx`](../../diagram/PictureFrame.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/usePaletteKey.ts`](../../../hooks/usePaletteKey.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/copyText.ts`](../../../lib/copyText.ts.md)
- [`src/frontend/lib/fileLinks.ts`](../../../lib/fileLinks.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/packages/chat-ui/src/code.css`](../../../packages/chat-ui/src/code.css.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/loadRenderer.ts`](loadRenderer.ts.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../../features/mobile/thread/transcriptParts.tsx.md)
