# `src/frontend/components/ui/file-tree`

The shared tree widget for projects, files, sessions and diffs, with its open branches and in-place renaming.

The navigation sidebar, the agent sessions, the diff view and the architecture view all show nested rows. This one widget gives them the same indentation, selection, drag and drop, menus and inline forms, while each caller keeps the meaning of its rows.

A caller passes its rows as data with optional callbacks; an action without a callback is not shown. It also passes a controller from `useFileTree.ts`, which holds the open branches; given a storage key, it keeps them in browser storage so that trees with the same key stay in step across tabs and reloads. Selection and the open create form live in the tree itself; which row is being renamed is kept by the caller (`useInlineRename.ts`). When a create, move or rename callback fails, the tree shows the reason: at the open form, or below the rows when there is none. New `items` render only the rows whose item is another object, so a caller that keeps the unchanged ones pays for the changes alone, while a new `renderBeforeItem` function renders every row again (`FileTree.tsx`).

## Boundaries

- The widget knows nothing of projects or sessions, and of files only their git state and that rows dragged together are file paths: what a row does belongs in the caller's callbacks
- Row ids must be unique across a tree, and must be file paths where rows can be selected together or the tree is keyed by path

## Where to change

- Give rows a new ability, menu entry or drop behaviour: `src/frontend/components/ui/file-tree/FileTree.tsx`
- Change how open branches are remembered: `src/frontend/components/ui/file-tree/useFileTree.ts`

## Parent

- [`src/frontend/components/ui/`](../ui.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`FileTree.tsx`](file-tree/FileTree.tsx.md)             | The app's shared tree of projects, files, sessions and diffs, with drag, rename, create and row menus. |
| [`useFileTree.ts`](file-tree/useFileTree.ts.md)         | Remembers which branches of a file tree are open, across tabs and reloads. |
| [`useInlineRename.ts`](file-tree/useInlineRename.ts.md) | Tracks which tree row is being renamed in place, one at a time. |

## Imports from

- [`src/frontend/components/ui/`](../ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/architecture/`](../../features/editor/architecture.md)
- [`src/frontend/features/editor/diff/`](../../features/editor/diff.md)
- [`src/frontend/features/factory/panel/`](../../features/factory/panel.md)
- [`src/frontend/features/navigation/`](../../features/navigation.md)
- [`src/frontend/features/pi/`](../../features/pi.md)
- [`src/frontend/features/pi/repo-map/`](../../features/pi/repo-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileTreeItem`](file-tree/FileTree.tsx.md#interface-FileTreeItem) | interface | ×8 | ×33 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:50-106` |
| [`FileTree`](file-tree/FileTree.tsx.md#interface-FileTree) | function | ×4 | ×7 | Shows `items` as a tree. A failed create, move or rename shows its reason in the tree. | `src/frontend/components/ui/file-tree/FileTree.tsx:482-511` |
| [`useFileTree`](file-tree/useFileTree.ts.md#interface-useFileTree) | function | ×3 | ×3 | Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key. | `src/frontend/components/ui/file-tree/useFileTree.ts:26-50` |
| [`useInlineRename`](file-tree/useInlineRename.ts.md#interface-useInlineRename) | function | ×2 | ×2 | Renames one row at a time: `renameOf` gives the row with a unique `key` its `rename`, `start` begins with the row of… | `src/frontend/components/ui/file-tree/useInlineRename.ts:17-27` |
| [`usePathTree`](file-tree/useFileTree.ts.md#interface-usePathTree) | function | ×2 | ×2 | Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are… | `src/frontend/components/ui/file-tree/useFileTree.ts:62-82` |
| [`DEFAULT_DRAG_KIND`](file-tree/FileTree.tsx.md#interface-DEFAULT_DRAG_KIND) | constant | ×1 | ×1 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:125` |
| [`FileTreeCreateChoice`](file-tree/FileTree.tsx.md#interface-FileTreeCreateChoice) | interface | ×1 | ×1 | A second input of a create form, e.g. the branch a new worktree starts from. | `src/frontend/components/ui/file-tree/FileTree.tsx:25-35` |
| [`TreeActionButton`](file-tree/FileTree.tsx.md#interface-TreeActionButton) | function | ×1 | ×4 | A row's small icon button. | `src/frontend/components/ui/file-tree/FileTree.tsx:146-157` |

**`FileTreeItem`** · `src/frontend/components/ui/file-tree/FileTree.tsx:50-106` · interface · ×8 files · ×33 uses

```tsx
export interface FileTreeItem<T = unknown>
```

**`FileTree`** · `src/frontend/components/ui/file-tree/FileTree.tsx:482-511` · function · ×4 files · ×7 uses

```tsx
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel }: FileTreeProps<T>)
```

Shows `items` as a tree. A failed create, move or rename shows its reason in the tree.

**`useFileTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:26-50` · function · ×3 files · ×3 uses

```ts
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController
```

Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key.

**`useInlineRename`** · `src/frontend/components/ui/file-tree/useInlineRename.ts:17-27` · function · ×2 files · ×2 uses

```ts
export function useInlineRename()
```

Renames one row at a time: `renameOf` gives the row with a unique `key` its `rename`, `start` begins with the row of that key.

**`usePathTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:62-82` · function · ×2 files · ×2 uses

```ts
export function usePathTree(storageKey?: string): FileBranchController & { expanded: ReadonlySet<string> }
```

Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are remembered on this device.

**`DEFAULT_DRAG_KIND`** · `src/frontend/components/ui/file-tree/FileTree.tsx:125` · constant · ×1 files · ×1 uses

```tsx
export const DEFAULT_DRAG_KIND
```

**`FileTreeCreateChoice`** · `src/frontend/components/ui/file-tree/FileTree.tsx:25-35` · interface · ×1 files · ×1 uses

```tsx
export interface FileTreeCreateChoice
```

A second input of a create form, e.g. the branch a new worktree starts from.

**`TreeActionButton`** · `src/frontend/components/ui/file-tree/FileTree.tsx:146-157` · function · ×1 files · ×4 uses

```tsx
export function TreeActionButton({ icon: Icon, label, onClick, disabled, danger }: {
  icon: ElementType
  label: string
  onClick: () => void
  disabled?: boolean
  danger?: boolean
})
```

A row's small icon button.
