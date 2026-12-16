# `src/frontend/features/notebook/markdownRenderer.tsx`

?

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`appMarkdownFactory`](#interface-appMarkdownFactory) | function | ×1 | ×1 | Markdown of a notebook in `notebookDirectory`, whose relative image paths (`images/a.png`) resolve against that folder.… | `src/frontend/features/notebook/markdownRenderer.tsx:36-43` |

<a id="interface-appMarkdownFactory"></a>

**`appMarkdownFactory`** · `src/frontend/features/notebook/markdownRenderer.tsx:36-43` · function · ×1 files · ×1 uses

```tsx
export function appMarkdownFactory(notebookDirectory: string): IRenderMime.IRendererFactory
```

Markdown of a notebook in `notebookDirectory`, whose relative image paths (`images/a.png`) resolve against that folder.
Ranks below the library's own markdown renderer (60), so it takes every `text/markdown` cell and output.
