# `src/frontend/components/ui/file-tree/useInlineRename.ts`

?

## Directory

- [`src/frontend/components/ui/file-tree/`](../file-tree.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](FileTree.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../../../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../../features/navigation/workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useInlineRename`](#interface-useInlineRename) | function | ×3 | ×3 | Which row of a tree is being renamed: one at a time, by a `key` unique across the trees showing it. | `src/frontend/components/ui/file-tree/useInlineRename.ts:20-30` |
| [`InlineRename`](#interface-InlineRename) | interface | ×1 | ×2 | A row's inline rename: `editing` swaps its label for an input, `submit` rejects with the reason to show under it. | `src/frontend/components/ui/file-tree/useInlineRename.ts:6-13` |

<a id="interface-useInlineRename"></a>

**`useInlineRename`** · `src/frontend/components/ui/file-tree/useInlineRename.ts:20-30` · function · ×3 files · ×3 uses

```ts
export function useInlineRename()
```

Which row of a tree is being renamed: one at a time, by a `key` unique across the trees showing it.

- `renameOf` gives a row's `FileTreeItem.rename`, `start` begins a rename from outside (F2, a menu)

<a id="interface-InlineRename"></a>

**`InlineRename`** · `src/frontend/components/ui/file-tree/useInlineRename.ts:6-13` · interface · ×1 files · ×2 uses

```ts
export interface InlineRename
```

A row's inline rename: `editing` swaps its label for an input, `submit` rejects with the reason to show under it.
