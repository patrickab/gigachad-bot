# `src/frontend/features/mobile/files/MarkdownFileView.tsx`

Shows a document file read-only on the phone: formatted Markdown, or a chart for a saved plot.

Consumes:
- The file's text through the backend's file viewer

Provides:
- Relative image links resolve against the document's own folder

Facts:
- A `.plot.json` file renders as its Plotly figure, a malformed one as an error
- The file is read once per path; a caller that follows changes has to remount it

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownFileView`](#interface-MarkdownFileView) | function | ×3 | ×2 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:31-41` |

<a id="interface-MarkdownFileView"></a>

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:31-41` · function · ×3 files · ×2 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

A document at full width: rendered markdown, or the figure of a plot document.
