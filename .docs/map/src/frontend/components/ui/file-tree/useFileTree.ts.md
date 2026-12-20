# `src/frontend/components/ui/file-tree/useFileTree.ts`

?

## Directory

- [`src/frontend/components/ui/file-tree/`](../file-tree.md)

## Imports

- [`src/frontend/hooks/useStoredString.ts`](../../../hooks/useStoredString.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](FileTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../../../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../../../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../../features/pi/RepoWiki.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFileTree`](#interface-useFileTree) | function | ×3 | ×3 | Share persisted expansion across mounted tabs without activating their contents. | `src/frontend/components/ui/file-tree/useFileTree.ts:25-49` |
| [`usePathTree`](#interface-usePathTree) | function | ×3 | ×3 | Expansion for path-keyed trees: everything starts collapsed, and collapsing a folder collapses its contents. With… | `src/frontend/components/ui/file-tree/useFileTree.ts:64-84` |
| [`FileBranchController`](#interface-FileBranchController) | interface | ×1 | ×2 |  | `src/frontend/components/ui/file-tree/useFileTree.ts:7-13` |

<a id="interface-useFileTree"></a>

**`useFileTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:25-49` · function · ×3 files · ×3 uses

```ts
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController
```

Share persisted expansion across mounted tabs without activating their contents.

<a id="interface-usePathTree"></a>

**`usePathTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:64-84` · function · ×3 files · ×3 uses

```ts
export function usePathTree(storageKey?: string): FileBranchController
```

Expansion for path-keyed trees: everything starts collapsed, and collapsing a folder collapses its contents.
With `storageKey` the open folders are kept in `localStorage` (a device setting, `lib/settings/deviceSettings.ts`).

<a id="interface-FileBranchController"></a>

**`FileBranchController`** · `src/frontend/components/ui/file-tree/useFileTree.ts:7-13` · interface · ×1 files · ×2 uses

```ts
export interface FileBranchController
```
