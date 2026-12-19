# `src/frontend/features/notebook/NotebookDocument.tsx`

The notebook editor's mount point for the notebook workbench and the file panel, keyed so a rename keeps the editor.

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)
- [`src/frontend/lib/backend/fileEvents.ts`](../../lib/backend/fileEvents.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](../editor/RootFileView.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../workbench/NotebookWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookDocument`](#interface-NotebookDocument) | function | ×2 | ×2 | A notebook (`.ipynb`) of the file `editor` (`useEditorPath`), shown by the tab `tabId`. Keyed by the tab and the… | `src/frontend/features/notebook/NotebookDocument.tsx:37-40` |
| [`useEditorPath`](#interface-useEditorPath) | function | ×2 | ×2 | The path the open editor follows. A rename (a file move whose source is the shown path) moves it along and keeps the… | `src/frontend/features/notebook/NotebookDocument.tsx:22-31` |
| [`EditorPath`](#interface-EditorPath) | interface | ×0 | ×0 | The file a notebook tab shows: `generation` counts the other files opened in the tab, a rename keeps it. | `src/frontend/features/notebook/NotebookDocument.tsx:16-19` |

<a id="interface-NotebookDocument"></a>

**`NotebookDocument`** · `src/frontend/features/notebook/NotebookDocument.tsx:37-40` · function · ×2 files · ×2 uses

```tsx
export function NotebookDocument({ editor, tabId, textStore }: { editor: EditorPath; tabId: string; textStore: NotebookTextStore })
```

A notebook (`.ipynb`) of the file `editor` (`useEditorPath`), shown by the tab `tabId`. Keyed by the tab and the generation, so a rename never remounts the editor and
another file gets a fresh one. Its model is bound into `textStore` while it is loaded.

<a id="interface-useEditorPath"></a>

**`useEditorPath`** · `src/frontend/features/notebook/NotebookDocument.tsx:22-31` · function · ×2 files · ×2 uses

```tsx
export function useEditorPath(path: string): EditorPath
```

The path the open editor follows. A rename (a file move whose source is the shown path) moves it along and keeps the editor, any other path (another file opened in the tab) starts a fresh editor.

<a id="interface-EditorPath"></a>

**`EditorPath`** · `src/frontend/features/notebook/NotebookDocument.tsx:16-19` · interface · ×0 files · ×0 uses

```tsx
export interface EditorPath
```

The file a notebook tab shows: `generation` counts the other files opened in the tab, a rename keeps it.
