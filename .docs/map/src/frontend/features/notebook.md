# `src/frontend/features/notebook`

The Jupyter notebook editor: edits and runs `.ipynb` files in the app and keeps them in step with disk and Neovim.

It wraps JupyterLab's notebook component so that notebooks use the app's look, Markdown and plot display and file saving, with their controls in the tab's top bar or, for a notebook opened in the file panel, in the panel's header. An agent, Neovim or git can change a notebook while it is open, so outside changes are merged into the open notebook instead of replacing it.

`NotebookDocument.tsx` loads the heavy editor on demand and keeps it through a rename. One tab can show two notebooks, so each mounted editor registers with the library under an id of its own, by which its controls find it. The editor gets the content from `useNotebookFile.ts`, which saves edits after a short pause and merges disk changes, and a kernel (the process that runs the cells) from `useNotebookKernel.ts`, reached through the backend's Jupyter proxy. The live notebook model is the single source of truth: Neovim edits a plain text version of it through `notebookTextStore.ts`, and a save from there is refused if the notebook's text changed since it was handed out. A kernel outlives its editor: the backend stops it when `useKernelShutdown.ts` reports that no tab of this app window has the notebook as its own content any more, or after two hours without activity while nothing is connected to it.

## Boundaries

- The notebook libraries load only in the browser and behind `NotebookDocument.tsx`: a static import of the editor breaks server rendering
- The merge logic in `notebookSync.ts` never imports the Jupyter packages
- The browser reaches Jupyter through the backend's proxy and never sees the server's real token

## Where to change

- Change who wins when the file and the open notebook were both edited: `src/frontend/features/notebook/notebookSync.ts`
- Change when a notebook is saved automatically: `src/frontend/features/notebook/useNotebookFile.ts`
- Change how a notebook appears as text in Neovim, or how edited text maps back to cells: `src/frontend/features/notebook/notebookText.ts`, `src/frontend/features/notebook/notebookTextStore.ts`
- Change how a kind of cell output is displayed: `src/frontend/features/notebook/notebook-theme.css`, `src/frontend/features/notebook/outputRenderers.tsx`
- Fix a notebook library that fails to load or bundle: `src/frontend/features/notebook/turbopack`, `src/frontend/features/notebook/webpackGlobals.ts`
- Change when kernels start, restart or stop: `src/frontend/features/notebook/NotebookEditor.tsx`, `src/frontend/features/notebook/useKernelShutdown.ts`, `src/frontend/features/notebook/useNotebookKernel.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`turbopack/`](notebook/turbopack.md)                      | Build-time loaders that let Turbopack bundle the Jupyter packages' stylesheets and icons for the notebook editor. |
| [`NotebookDocument.tsx`](notebook/NotebookDocument.tsx.md) | Mount point of the notebook editor in a tab: loads it on demand and keeps it alive when the file is renamed. |
| [`NotebookEditor.tsx`](notebook/NotebookEditor.tsx.md)     | The notebook editor: JupyterLab's notebook panel wired to the app's files, kernels, theme and toolbar. |
| [`NotebookToolbar.tsx`](notebook/NotebookToolbar.tsx.md)   | The notebook's controls, in the top bar or file panel header: run, interrupt, restart, add cell, kernel picker. |
| [`notebook-theme.css`](notebook/notebook-theme.css.md)     | Gives the notebook editor the app's look: maps app colors and fonts onto JupyterLab's and hides unused chrome. |
| [`notebookSync.ts`](notebook/notebookSync.ts.md)           | Reads and writes notebook file text, and merges a change made on disk into the notebook open in the editor. |
| [`notebookText.ts`](notebook/notebookText.ts.md)           | Converts a notebook to one plain text with `# %%` cell markers for Neovim, and applies edited text back. |
| [`notebookTextStore.ts`](notebook/notebookTextStore.ts.md) | Links an open notebook to its Neovim session: pushes the notebook's text out and takes saved text back in. |
| [`outputRenderers.tsx`](notebook/outputRenderers.tsx.md)   | Shows Markdown and Plotly output in notebooks with the app's own components instead of JupyterLab's renderers. |
| [`serviceManager.ts`](notebook/serviceManager.ts.md)       | Connects the Jupyter client library to the backend's Jupyter proxy, for kernels and their sockets. |
| [`syntaxHighlight.ts`](notebook/syntaxHighlight.ts.md)     | Colors code in notebook cells after the user's Neovim scheme, beyond what JupyterLab's highlighter can tell apart. |
| [`useKernelShutdown.ts`](notebook/useKernelShutdown.ts.md) | Has the backend stop a notebook's kernel once its last tab in the app window closes. |
| [`useNotebookFile.ts`](notebook/useNotebookFile.ts.md)     | Loads a notebook file, saves the editor's changes to it and merges in changes others write to disk. |
| [`useNotebookKernel.ts`](notebook/useNotebookKernel.ts.md) | Has the backend start or reuse the kernel of an open notebook and lets the user switch to another environment. |
| [`webpackGlobals.ts`](notebook/webpackGlobals.ts.md)       | Declares a webpack global that the notebook library assigns, so it also loads under Turbopack. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookDocument`](notebook/NotebookDocument.tsx.md#interface-NotebookDocument) | function | ×2 | ×2 | A notebook (`.ipynb`) of the file `editor` (`useEditorPath`), shown by the tab `tabId`. Keyed by the tab and the… | `src/frontend/features/notebook/NotebookDocument.tsx:37-40` |
| [`createNotebookTextStore`](notebook/notebookTextStore.ts.md#interface-createNotebookTextStore) | function | ×2 | ×3 |  | `src/frontend/features/notebook/notebookTextStore.ts:51-145` |
| [`useEditorPath`](notebook/NotebookDocument.tsx.md#interface-useEditorPath) | function | ×2 | ×2 | The path the open editor follows. A rename (a file move whose source is the shown path) moves it along and keeps the… | `src/frontend/features/notebook/NotebookDocument.tsx:22-31` |
| [`useKernelShutdown`](notebook/useKernelShutdown.ts.md#interface-useKernelShutdown) | function | ×1 | ×1 | Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab… | `src/frontend/features/notebook/useKernelShutdown.ts:14-18` |

**`NotebookDocument`** · `src/frontend/features/notebook/NotebookDocument.tsx:37-40` · function · ×2 files · ×2 uses

```tsx
export function NotebookDocument({ editor, tabId, textStore }: { editor: EditorPath; tabId: string; textStore: NotebookTextStore })
```

A notebook (`.ipynb`) of the file `editor` (`useEditorPath`), shown by the tab `tabId`. Keyed by the tab and the generation, so a rename never remounts the editor and
another file gets a fresh one. Its model is bound into `textStore` while it is loaded.

**`createNotebookTextStore`** · `src/frontend/features/notebook/notebookTextStore.ts:51-145` · function · ×2 files · ×3 uses

```ts
export function createNotebookTextStore(): NotebookTextStore
```

**`useEditorPath`** · `src/frontend/features/notebook/NotebookDocument.tsx:22-31` · function · ×2 files · ×2 uses

```tsx
export function useEditorPath(path: string): EditorPath
```

The path the open editor follows. A rename (a file move whose source is the shown path) moves it along and keeps the editor, any other path (another file opened in the tab) starts a fresh editor.

**`useKernelShutdown`** · `src/frontend/features/notebook/useKernelShutdown.ts:14-18` · function · ×1 files · ×1 uses

```ts
export function useKernelShutdown(): void
```

Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab opened another file.

- Mounted once for the app, so it also hears the closing of a notebook whose editor was already unmounted (its tab stayed, showing the chat)
- A rename moves the kernel on the backend first, so the old path then has none to shut down
- An editor that goes away with its tab still open (switching tabs, reloading the page) leaves the kernel to the backend's idle cull
