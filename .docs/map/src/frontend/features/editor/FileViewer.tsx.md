# `src/frontend/features/editor/FileViewer.tsx`

File finder window: fuzzy search, folder browsing and a preview of the highlighted file.

The generic picker over a list of paths, which the caller supplies. Without a search the arrows walk the folder tree; a search ignores the folders and ranks all files.

Consumes:
- The file list from the caller
- File texts from the backend's file viewer route, image and PDF from their raw URL
- The shared decision of what a text file's content is (plot, notebook, diagram, Markdown, other)
- The file panel's messages for files that cannot be loaded

Provides:
- Hands the picked path to the caller; picking a folder opens it instead
- A preview that draws plots, renders Markdown and shows a notebook's cells and outputs, and shows any other text, HTML included, as source
- Room for a status line, a control per row, own row names and an action for the left arrow at the top folder
- Recorded as a `files` or `documents` picker; its preview counts once the text is read or its read failed, or the image or a page is drawn

Invariants:
- A changed file list goes back to its top folder, so callers must keep the list's identity stable between renders
- The naming function's identity must be stable too: a new one or a new file list sorts all files again at the next search

State:
- Query, folder stack and a cache of fetched preview texts, all for the life of the window
- The sorted list of all files, made at the first search and kept until the file list or naming function changes

Facts:
- Sorting all files dominates the cost of a search on large mounts, so it runs once and never when the picker opens without a search
- The sorted order decides between files with equal scores
- The preview waits before following the highlight: swapping the PDF viewer's URL quickly tears down its pdf.js transport mid-render
- A preview text that fails to load shows why in the preview and is not cached
- A plot file that holds no figure previews as its source
- The plot figure is memoised because Plotly redraws when its identity changes
- Search results are capped; folder listings are not

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](RawFileView.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../../lib/domain/fileContent.ts.md)
- [`src/frontend/lib/fuzzy.ts`](../../lib/fuzzy.ts.md)
- [`src/frontend/lib/pathTree.ts`](../../lib/pathTree.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/editor/DocumentPicker.tsx`](DocumentPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileViewer`](#interface-FileViewer) | function | ×2 | ×2 | ArrowRight opens the highlighted folder, ArrowLeft goes up. | `src/frontend/features/editor/FileViewer.tsx:105-193` |

<a id="interface-FileViewer"></a>

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:105-193` · function · ×2 files · ×2 uses

```tsx
export function FileViewer({
  files,
  onSelect,
  onClose,
  placeholder = "Search files…",
  emptyLabel = "No files",
  statusLabel,
  renderRowSuffix,
  onArrowLeft,
  nameOf = baseName,
  kind = "files",
  rowState,
}: FileViewerProps)
```

ArrowRight opens the highlighted folder, ArrowLeft goes up.
