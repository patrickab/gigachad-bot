# `src/frontend/features/editor/openDocuments.ts`

Saves an open editor's unsaved text before its document moves out of its tab or window.

Consumes:
- A save function from each open editor, which answers false and tells the user why when it could not store

Provides:
- Saving a path runs all its open editors and answers false when one failed; the document then has to stay where it is

Invariants:
- `saveOpenDocument` is called before a document is taken out of its tab or window, because the editor there reads the stored text

State:
- A module-wide map from document path to the save functions of its open editors

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](diff/useDiffNeovim.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`saveOpenDocument`](#interface-saveOpenDocument) | function | ×6 | ×7 | Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is. | `src/frontend/features/editor/openDocuments.ts:21-24` |
| [`useSavesOnMove`](#interface-useSavesOnMove) | function | ×6 | ×6 | Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored and tells the user why. | `src/frontend/features/editor/openDocuments.ts:7-18` |

<a id="interface-saveOpenDocument"></a>

**`saveOpenDocument`** · `src/frontend/features/editor/openDocuments.ts:21-24` · function · ×6 files · ×7 uses

```ts
export async function saveOpenDocument(path: string): Promise<boolean>
```

Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is.

<a id="interface-useSavesOnMove"></a>

**`useSavesOnMove`** · `src/frontend/features/editor/openDocuments.ts:7-18` · function · ×6 files · ×6 uses

```ts
export function useSavesOnMove(path: string, save: () => Promise<boolean>)
```

Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored and tells the user why.
