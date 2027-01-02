# `src/frontend/features/notebook/NotebookDocument.tsx`

Mount point of the notebook editor in a tab: loads it on demand and keeps it alive when the file is renamed.

The notebook workbench and the file panel show a Jupyter notebook through this component. The host follows the notebook's path with `useEditorPath`, so that the open editor survives a rename and a fresh one replaces it for another file.

Consumes:
- The editor path with its generation counter from `hooks/useEditorPath`, which hosts compute once and pass in as `editor`

Provides:
- The boundary behind which the heavy notebook libraries are loaded, client-side only

Invariants:
- The React key is tab id plus generation, never the path: a path in the key would remount the editor on rename

Facts:
- The notebook libraries touch `document` while loading, so a static import of the editor breaks server rendering

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)
- [`src/frontend/hooks/useEditorPath.ts`](../../hooks/useEditorPath.ts.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](../editor/RootFileView.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../workbench/NotebookWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookDocument`](#interface-NotebookDocument) | function | ×2 | ×2 | The editor of the notebook `editor` (from `useEditorPath`), a fresh one for another file. It is bound into `textStore`… | `src/frontend/features/notebook/NotebookDocument.tsx:13-15` |

<a id="interface-NotebookDocument"></a>

**`NotebookDocument`** · `src/frontend/features/notebook/NotebookDocument.tsx:13-15` · function · ×2 files · ×2 uses

```tsx
export function NotebookDocument({ editor, tabId, textStore }: { editor: EditorPath; tabId: string; textStore: NotebookTextStore })
```

The editor of the notebook `editor` (from `useEditorPath`), a fresh one for another file. It is bound into `textStore` while loaded.
