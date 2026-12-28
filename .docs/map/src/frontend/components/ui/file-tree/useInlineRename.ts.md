# `src/frontend/components/ui/file-tree/useInlineRename.ts`

Tracks which tree row is being renamed in place, one at a time.

Consumes:
- A key per row and the caller's function that performs the rename

Provides:
- The rename ability a tree row takes, and a way to start a rename from a shortcut or menu

Invariants:
- Keys must be unique across all trees sharing the hook, else two rows open their input
- The rename function must reject with a readable reason: the row shows it and stays open

State:
- The key of the row being renamed, in the calling component

## Directory

- [`src/frontend/components/ui/file-tree/`](../file-tree.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](FileTree.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../../features/navigation/workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useInlineRename`](#interface-useInlineRename) | function | ×2 | ×2 | Renames one row at a time: `renameOf` gives the row with a unique `key` its `rename`, `start` begins with the row of… | `src/frontend/components/ui/file-tree/useInlineRename.ts:17-27` |
| [`InlineRename`](#interface-InlineRename) | interface | ×1 | ×2 | A row's inline rename; `submit` rejects with the reason to show. | `src/frontend/components/ui/file-tree/useInlineRename.ts:7-14` |

<a id="interface-useInlineRename"></a>

**`useInlineRename`** · `src/frontend/components/ui/file-tree/useInlineRename.ts:17-27` · function · ×2 files · ×2 uses

```ts
export function useInlineRename()
```

Renames one row at a time: `renameOf` gives the row with a unique `key` its `rename`, `start` begins with the row of that key.

<a id="interface-InlineRename"></a>

**`InlineRename`** · `src/frontend/components/ui/file-tree/useInlineRename.ts:7-14` · interface · ×1 files · ×2 uses

```ts
export interface InlineRename
```

A row's inline rename; `submit` rejects with the reason to show.
