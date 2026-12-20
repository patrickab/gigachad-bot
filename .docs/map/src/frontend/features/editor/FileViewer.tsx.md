# `src/frontend/features/editor/FileViewer.tsx`

File finder with fuzzy search, folder drill-down and a preview of the highlighted file (image, PDF, Markdown, text).

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](RawFileView.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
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
| [`FileViewer`](#interface-FileViewer) | function | ×2 | ×2 | File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in… | `src/frontend/features/editor/FileViewer.tsx:87-173` |

<a id="interface-FileViewer"></a>

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:87-173` · function · ×2 files · ×2 uses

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
}: FileViewerProps)
```

File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in the picker's window.
