# `src/frontend/features/notebook`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`turbopack/`](notebook/turbopack.md)                      | ? |
| [`NotebookDocument.tsx`](notebook/NotebookDocument.tsx.md) | The notebook editor's mount point for the notebook workbench and the file panel, keyed so a rename keeps the editor. |
| [`NotebookEditor.tsx`](notebook/NotebookEditor.tsx.md)     | ? |
| [`NotebookToolbar.tsx`](notebook/NotebookToolbar.tsx.md)   | ? |
| [`empty.css`](notebook/empty.css.md)                       | Stand-in for stylesheets of the Jupyter packages the notebook editor does not use, see next.config.mjs. |
| [`markdownRenderer.tsx`](notebook/markdownRenderer.tsx.md) | ? |
| [`notebook-theme.css`](notebook/notebook-theme.css.md)     | gigachad-bot look for the notebook editor. Maps the app role tokens (--ink, --paper, --surface, --divider ...) onto… |
| [`notebookSync.ts`](notebook/notebookSync.ts.md)           | Pure notebook file logic: nbformat text to and from the editor's content, and the merge of a change written on disk… |
| [`notebookText.ts`](notebook/notebookText.ts.md)           | The notebook as one plain text in the percent format (`# %%` markers), what Neovim edits, and the way back to the model. |
| [`notebookTextStore.ts`](notebook/notebookTextStore.ts.md) | The notebook as one plain text (percent format, `notebookText.ts`) for Neovim, held per Neovim session. |
| [`serviceManager.ts`](notebook/serviceManager.ts.md)       | `@jupyterlab/services` pointed at the backend's Jupyter proxy; the real token stays on the backend. |
| [`syntaxHighlight.ts`](notebook/syntaxHighlight.ts.md)     | ? |
| [`useKernelShutdown.ts`](notebook/useKernelShutdown.ts.md) | Shuts a notebook's kernel down when its last tab lets go of it; mounted once for the app. |
| [`useNotebookFile.ts`](notebook/useNotebookFile.ts.md)     | Loads, saves and follows one notebook file, with debounced saves of the editor's shared model. |
| [`useNotebookKernel.ts`](notebook/useNotebookKernel.ts.md) | The kernel of a notebook: lists environments and starts the default one, or reuses the backend's running kernel. |
| [`webpackGlobals.ts`](notebook/webpackGlobals.ts.md)       | `@datalayer/jupyter-react` assigns webpack's `__webpack_public_path__`, which only webpack declares. Under Turbopack it… |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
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
