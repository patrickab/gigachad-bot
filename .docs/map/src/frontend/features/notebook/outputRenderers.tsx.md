# `src/frontend/features/notebook/outputRenderers.tsx`

Shows Markdown and Plotly output in notebooks with the app's own components instead of JupyterLab's renderers.

JupyterLab picks a renderer per output type and expects a widget of its own kind. This file wraps the app's Markdown and plot components in such widgets, so notebook text and figures look like every other document in the app.

Consumes:
- JupyterLab's renderer contract: a widget per output whose model may be rendered again
- The app's shared Markdown and plot components

Provides:
- Renderers for `text/markdown` cells and outputs and for Plotly figures
- Relative image paths in notebook Markdown resolve against the notebook's folder

Invariants:
- The default rank stays below the library's own Markdown renderer (60), else the library takes the cells back
- A widget's React root is unmounted in a microtask after disposal, because React forbids unmounting a root while it renders

State:
- One React root per rendered output, created on its first render

Facts:
- The library's Plotly renderer stays unused because it stores a PNG in the output, which would change the notebook file
- Each figure is a structured clone of the output data, since Plotly writes into the figure it shows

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
| [`appMarkdownFactory`](#interface-appMarkdownFactory) | function | ×1 | ×1 | Markdown whose relative image paths resolve against `notebookDirectory`. | `src/frontend/features/notebook/outputRenderers.tsx:42-51` |
| [`appPlotFactory`](#interface-appPlotFactory) | constant | ×1 | ×1 | The library's own renderer would store a PNG in the output, which changes the notebook file | `src/frontend/features/notebook/outputRenderers.tsx:54-62` |

<a id="interface-appMarkdownFactory"></a>

**`appMarkdownFactory`** · `src/frontend/features/notebook/outputRenderers.tsx:42-51` · function · ×1 files · ×1 uses

```tsx
export function appMarkdownFactory(notebookDirectory: string): IRenderMime.IRendererFactory
```

Markdown whose relative image paths resolve against `notebookDirectory`.

<a id="interface-appPlotFactory"></a>

**`appPlotFactory`** · `src/frontend/features/notebook/outputRenderers.tsx:54-62` · constant · ×1 files · ×1 uses

```tsx
export const appPlotFactory: IRenderMime.IRendererFactory
```

The library's own renderer would store a PNG in the output, which changes the notebook file
