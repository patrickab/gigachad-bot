# `src/frontend/features/notebook/NotebookEditor.tsx`

?

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](NotebookToolbar.tsx.md)
- [`src/frontend/features/notebook/markdownRenderer.tsx`](markdownRenderer.tsx.md)
- [`src/frontend/features/notebook/notebook-theme.css`](notebook-theme.css.md)
- [`src/frontend/features/notebook/notebookSync.ts`](notebookSync.ts.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)
- [`src/frontend/features/notebook/serviceManager.ts`](serviceManager.ts.md)
- [`src/frontend/features/notebook/syntaxHighlight.ts`](syntaxHighlight.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](useNotebookFile.ts.md)
- [`src/frontend/features/notebook/useNotebookKernel.ts`](useNotebookKernel.ts.md)
- [`src/frontend/features/notebook/webpackGlobals.ts`](webpackGlobals.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookDocument.tsx`](NotebookDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookEditor`](#interface-NotebookEditor) | function | ×0 | ×0 | One notebook of the file at `path`, shown by the tab `tabId`: JupyterLab's notebook panel on this app's file, kernel… | `src/frontend/features/notebook/NotebookEditor.tsx:60-147` |

<a id="interface-NotebookEditor"></a>

**`NotebookEditor`** · `src/frontend/features/notebook/NotebookEditor.tsx:60-147` · function · ×0 files · ×0 uses

```tsx
export function NotebookEditor({ path, tabId, textStore }: { path: string; tabId: string; textStore: NotebookTextStore })
```

One notebook of the file at `path`, shown by the tab `tabId`: JupyterLab's notebook panel on this app's file, kernel and theme. Its model is bound into `textStore` for Neovim.
