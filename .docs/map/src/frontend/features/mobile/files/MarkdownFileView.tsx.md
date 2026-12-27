# `src/frontend/features/mobile/files/MarkdownFileView.tsx`

Shows a document file read-only on the phone: formatted Markdown, or a chart for a saved plot.

Consumes:
- The file's text through the backend's file viewer
- The shared decision of what a text file's content is
- Change notices for the shown file

Provides:
- Relative image links resolve against the document's own folder
- A changed file is read again and replaces the shown content in place, so the reader's scroll position stays

Invariants:
- The shown content stays mounted while a change is read: the page scrolls outside this view, and a shorter placeholder would send it to the top

Facts:
- A plot (a .plot.json file or a Plotly figure in a .json file) renders as its figure, a .plot.json without one as an error, every other text as Markdown
- A failed read shows its error above the last content read of the same path, if there is any
- Another path shows the loading placeholder until its own content is read
- It ends `open_file` and `app_load` once its content is read, and cancels `open_file` when nothing could be read

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../../hooks/useFollowFiles.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../../../lib/domain/fileContent.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownFileView`](#interface-MarkdownFileView) | function | ×3 | ×2 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-60` |

<a id="interface-MarkdownFileView"></a>

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-60` · function · ×3 files · ×2 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

A document at full width: rendered markdown, or the figure of a plot document.
