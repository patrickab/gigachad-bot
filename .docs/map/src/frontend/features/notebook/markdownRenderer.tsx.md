# `src/frontend/features/notebook/markdownRenderer.tsx`

Renders markdown cells and outputs of a notebook with the app's own markdown pipeline instead of JupyterLab's.

Notebook text thereby gets the same formulas, code blocks and diagrams as every other document in the app. It is a renderer plugin handed to the notebook component by the editor.

Consumes:
- JupyterLab's renderer contract: a Lumino widget (JupyterLab's UI base class) that is given a MIME model
- The app's shared LaTeX markdown component, which resolves relative images against a directory

Provides:
- A renderer factory per notebook folder, so image paths relative to the notebook resolve

Invariants:
- Its rank (10) stays below the library's markdown renderer (60), else the library's takes over

State:
- One React root per rendered cell or output, created on first render and dropped on dispose

Facts:
- Unmounting is deferred to a microtask because React forbids unmounting a root while it renders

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
