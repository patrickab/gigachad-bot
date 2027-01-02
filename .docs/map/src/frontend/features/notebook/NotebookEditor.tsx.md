# `src/frontend/features/notebook/NotebookEditor.tsx`

The notebook editor: JupyterLab's notebook panel wired to the app's files, kernels, theme and toolbar.

It joins the parts a notebook needs: the file hook loads and saves the content, the kernel hook has the backend start or reuse the Python (or other) process that runs cells, and the third-party notebook component renders and edits. It also hands the live notebook model to the text store, through which Neovim edits the same notebook in the workbench.

Consumes:
- The notebook component and page-wide store of `@datalayer/jupyter-react`, where this notebook is registered under a random id made per mounted editor
- The backend's Jupyter proxy, through one service manager per editor

Provides:
- The live notebook model bound into the given text store, with callbacks to save, to run a cell by index and to tell whether the last failed save was refused because the file is gone
- Ctrl/Cmd+S inside the editor saves through the app's file API

Invariants:
- The notebook id is unique per mounted editor: two editors sharing one would overwrite each other's store entry, and closing one would remove the other's
- `webpackGlobals` is imported before `@datalayer/jupyter-react`, else loading the library throws under Turbopack
- The content passed to the library must not change after the first load: it reads it once per model, later disk changes arrive through the bound model
- The open session is shut down before another kernel is started, because the backend replaces the kernel under it and the server then drops the session

State:
- The current model, session and file hook result live in refs, so library callbacks keep a stable identity
- The notebook id lives in React state for the life of the mounted editor

Facts:
- The library derives the path of its Jupyter Server session from the notebook id, and the server keeps one session per path: an id that repeats across windows or reloads, such as React's `useId`, would adopt a foreign session
- The service manager is disposed in a zero-delay timeout, so React's development remount does not kill a manager still in use
- The library's own save command needs a Jupyter contents API the app does not expose, hence the captured shortcut
- Restart starts a new kernel of the same spec only when the kernel is dead or the server does not know it; any other failure keeps the kernel and its variables, shows the error and reconnects
- A chosen kernel is recorded as `kernelspec` metadata in the notebook once it started and reaches the disk with the next save

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](NotebookToolbar.tsx.md)
- [`src/frontend/features/notebook/notebook-theme.css`](notebook-theme.css.md)
- [`src/frontend/features/notebook/notebookSync.ts`](notebookSync.ts.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)
- [`src/frontend/features/notebook/outputRenderers.tsx`](outputRenderers.tsx.md)
- [`src/frontend/features/notebook/serviceManager.ts`](serviceManager.ts.md)
- [`src/frontend/features/notebook/syntaxHighlight.ts`](syntaxHighlight.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](useNotebookFile.ts.md)
- [`src/frontend/features/notebook/useNotebookKernel.ts`](useNotebookKernel.ts.md)
- [`src/frontend/features/notebook/webpackGlobals.ts`](webpackGlobals.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useFileOpening.ts`](../../hooks/useFileOpening.ts.md)
- [`src/frontend/hooks/usePaletteKey.ts`](../../hooks/usePaletteKey.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookDocument.tsx`](NotebookDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookEditor`](#interface-NotebookEditor) | function | ×0 | ×0 | The editor of the notebook at `path`, bound into `textStore` while it is loaded. | `src/frontend/features/notebook/NotebookEditor.tsx:85-186` |

<a id="interface-NotebookEditor"></a>

**`NotebookEditor`** · `src/frontend/features/notebook/NotebookEditor.tsx:85-186` · function · ×0 files · ×0 uses

```tsx
export function NotebookEditor({ path, textStore }: { path: string; textStore: NotebookTextStore })
```

The editor of the notebook at `path`, bound into `textStore` while it is loaded.
