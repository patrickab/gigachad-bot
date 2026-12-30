# `src/frontend/features/editor/MarkdownEditor.tsx`

The editor of a Markdown file in the file panel: its rendered page, edited block by block, or its source text.

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/insertBlock.ts`](../../components/content/markdown/insertBlock.ts.md)
- [`src/frontend/components/content/markdown/sourceBlocks.ts`](../../components/content/markdown/sourceBlocks.ts.md)
- [`src/frontend/components/diagram/PictureHost.tsx`](../../components/diagram/PictureHost.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/editor/ConsoleEditor.tsx`](ConsoleEditor.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](InsertVisual.tsx.md)
- [`src/frontend/features/editor/clipboardPaste.ts`](clipboardPaste.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](openDocuments.ts.md)
- [`src/frontend/features/editor/useEditorView.ts`](useEditorView.ts.md)
- [`src/frontend/features/editor/useMarkdownDocument.ts`](useMarkdownDocument.ts.md)
- [`src/frontend/hooks/useFileOpening.ts`](../../hooks/useFileOpening.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownEditor`](#interface-MarkdownEditor) | function | ×2 | ×2 |  | `src/frontend/features/editor/MarkdownEditor.tsx:53-149` |
| [`MarkdownPageView`](#interface-MarkdownPageView) | interface | ×1 | ×1 | What an owner lays over the rendered page, e.g. comments. | `src/frontend/features/editor/MarkdownEditor.tsx:24-29` |

<a id="interface-MarkdownEditor"></a>

**`MarkdownEditor`** · `src/frontend/features/editor/MarkdownEditor.tsx:53-149` · function · ×2 files · ×2 uses

```tsx
export function MarkdownEditor({ path, projectSlug, onNavigate, at = null, bottomPadding = 0, renderOver }: MarkdownEditorProps)
```

<a id="interface-MarkdownPageView"></a>

**`MarkdownPageView`** · `src/frontend/features/editor/MarkdownEditor.tsx:24-29` · interface · ×1 files · ×1 uses

```tsx
export interface MarkdownPageView
```

What an owner lays over the rendered page, e.g. comments.
