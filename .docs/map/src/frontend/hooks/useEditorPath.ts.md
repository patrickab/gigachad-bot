# `src/frontend/hooks/useEditorPath.ts`

Tells whether an editor's new path is its file renamed or moved on this device, which keeps the editor, or another…

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/editor/DocumentEditor.tsx`](../features/editor/DocumentEditor.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../features/notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../features/workbench/NotebookWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useEditorPath`](#interface-useEditorPath) | function | ×3 | ×3 | Follow `path` through renames. Each move counts once: another file that later takes one of its names is another file. | `src/frontend/hooks/useEditorPath.ts:25-36` |
| [`EditorPath`](#interface-EditorPath) | interface | ×1 | ×1 | The file an editor shows: `generation` counts the other files opened there, a rename keeps it. Use it as the editor's… | `src/frontend/hooks/useEditorPath.ts:8-11` |

<a id="interface-useEditorPath"></a>

**`useEditorPath`** · `src/frontend/hooks/useEditorPath.ts:25-36` · function · ×3 files · ×3 uses

```ts
export function useEditorPath(path: string): EditorPath
```

Follow `path` through renames. Each move counts once: another file that later takes one of its names is another file.

<a id="interface-EditorPath"></a>

**`EditorPath`** · `src/frontend/hooks/useEditorPath.ts:8-11` · interface · ×1 files · ×1 uses

```ts
export interface EditorPath
```

The file an editor shows: `generation` counts the other files opened there, a rename keeps it. Use it as the editor's key.
