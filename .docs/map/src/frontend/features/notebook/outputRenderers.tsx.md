# `src/frontend/features/notebook/outputRenderers.tsx`

?

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`appMarkdownFactory`](#interface-appMarkdownFactory) | function | ×1 | ×1 | Markdown of a notebook in `notebookDirectory`, whose relative image paths (`images/a.png`) resolve against that folder.… | `src/frontend/features/notebook/outputRenderers.tsx:41-50` |
| [`appPlotFactory`](#interface-appPlotFactory) | constant | ×1 | ×1 | Plotly figures. The library's own renderer stays unused: it stores a PNG in the output, which changes the notebook… | `src/frontend/features/notebook/outputRenderers.tsx:56-63` |

<a id="interface-appMarkdownFactory"></a>

**`appMarkdownFactory`** · `src/frontend/features/notebook/outputRenderers.tsx:41-50` · function · ×1 files · ×1 uses

```tsx
export function appMarkdownFactory(notebookDirectory: string): IRenderMime.IRendererFactory
```

Markdown of a notebook in `notebookDirectory`, whose relative image paths (`images/a.png`) resolve against that folder.
Ranks below the library's own markdown renderer (60), so it takes every `text/markdown` cell and output.

<a id="interface-appPlotFactory"></a>

**`appPlotFactory`** · `src/frontend/features/notebook/outputRenderers.tsx:56-63` · constant · ×1 files · ×1 uses

```tsx
export const appPlotFactory: IRenderMime.IRendererFactory
```

Plotly figures. The library's own renderer stays unused: it stores a PNG in the output, which changes the notebook file.
Each figure is a copy, since Plotly writes into the one it shows (a trace hidden by its legend).
