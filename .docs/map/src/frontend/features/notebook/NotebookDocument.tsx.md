# `src/frontend/features/notebook/NotebookDocument.tsx`

Mount point of the notebook editor in a tab: loads it on demand and keeps it alive when the file is renamed.

The notebook workbench and the file panel show a Jupyter notebook through this component. It decides when an open editor survives a path change (a rename) and when it is replaced (another file opened in the same tab). Where the platform does not host Jupyter it shows a notice instead.

Consumes:
- File move events from the client data layer: they are the only evidence that a new path is a rename
- The platform's `jupyter` feature flag

Provides:
- An editor path with a generation counter, which hosts compute once and pass in as `editor`
- The boundary behind which the heavy notebook libraries are loaded, client-side only

Invariants:
- The React key is tab id plus generation, never the path: a path in the key would remount the editor on rename
- A path change counts as a rename only when a recorded move goes from the shown path to exactly the new one

State:
- The shown path, its generation and the last 20 file moves, in React state of the hook

Facts:
- The notebook libraries touch `document` while loading, so a static import of the editor breaks server rendering

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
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
