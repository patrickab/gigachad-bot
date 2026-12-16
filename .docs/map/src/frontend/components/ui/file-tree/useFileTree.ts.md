# `src/frontend/components/ui/file-tree/useFileTree.ts`

?

## Directory

- [`src/frontend/components/ui/file-tree/`](../file-tree.md)

## Imports

- [`src/frontend/hooks/useStoredString.ts`](../../../hooks/useStoredString.ts.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](FileTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../../../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../../../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/pi/FactoryDocs.tsx`](../../../features/pi/FactoryDocs.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../../features/pi/RepoWiki.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePathTree`](#interface-usePathTree) | function | ×4 | ×4 | Unpersisted expansion for path-keyed trees: everything starts collapsed, and collapsing a folder collapses its contents. | `src/frontend/components/ui/file-tree/useFileTree.ts:51-64` |
| [`useFileTree`](#interface-useFileTree) | function | ×3 | ×3 | Share persisted expansion across mounted tabs without activating their contents. | `src/frontend/components/ui/file-tree/useFileTree.ts:24-48` |
| [`FileBranchController`](#interface-FileBranchController) | interface | ×1 | ×2 |  | `src/frontend/components/ui/file-tree/useFileTree.ts:6-12` |

<a id="interface-usePathTree"></a>

**`usePathTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:51-64` · function · ×4 files · ×4 uses

```ts
export function usePathTree(): FileBranchController
```

Unpersisted expansion for path-keyed trees: everything starts collapsed, and collapsing a folder collapses its contents.

<a id="interface-useFileTree"></a>

**`useFileTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:24-48` · function · ×3 files · ×3 uses

```ts
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController
```

Share persisted expansion across mounted tabs without activating their contents.

<a id="interface-FileBranchController"></a>

**`FileBranchController`** · `src/frontend/components/ui/file-tree/useFileTree.ts:6-12` · interface · ×1 files · ×2 uses

```ts
export interface FileBranchController
```
