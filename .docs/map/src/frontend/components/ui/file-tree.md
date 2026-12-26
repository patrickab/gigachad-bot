# `src/frontend/components/ui/file-tree`

The shared tree widget for projects, files, sessions and diffs, with its open branches and in-place renaming.

The navigation sidebar, the agent sessions, the diff view and the architecture view all show nested rows. This one widget gives them the same indentation, selection, drag and drop, menus and inline forms, while each caller keeps the meaning of its rows.

A caller passes its rows as data with optional callbacks; an action without a callback is not shown. It also passes a controller from `useFileTree.ts`, which holds the open branches; given a storage key, it keeps them in browser storage so that trees with the same key stay in step across tabs and reloads. Selection and the open create form live in the tree itself; which row is being renamed is kept by the caller (`useInlineRename.ts`). When a create, move or rename callback fails, the tree shows the reason: at the open form, or below the rows when there is none.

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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileTreeItem`](file-tree/FileTree.tsx.md#interface-FileTreeItem) | interface | ×6 | ×26 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:45-102` |
| [`FileTree`](file-tree/FileTree.tsx.md#interface-FileTree) | function | ×4 | ×6 | Render every hierarchy level with the same indentation, disclosure, selection and action rules. | `src/frontend/components/ui/file-tree/FileTree.tsx:200-468` |
| [`useFileTree`](file-tree/useFileTree.ts.md#interface-useFileTree) | function | ×3 | ×3 | Share persisted expansion across mounted tabs without activating their contents. | `src/frontend/components/ui/file-tree/useFileTree.ts:25-49` |
| [`useInlineRename`](file-tree/useInlineRename.ts.md#interface-useInlineRename) | function | ×2 | ×2 | Which row of a tree is being renamed: one at a time, by a `key` unique across the trees showing it. | `src/frontend/components/ui/file-tree/useInlineRename.ts:20-30` |
| [`usePathTree`](file-tree/useFileTree.ts.md#interface-usePathTree) | function | ×2 | ×2 | Expansion for path-keyed trees: everything starts collapsed, and collapsing a folder collapses its contents. With… | `src/frontend/components/ui/file-tree/useFileTree.ts:64-84` |
| [`DEFAULT_DRAG_KIND`](file-tree/FileTree.tsx.md#interface-DEFAULT_DRAG_KIND) | constant | ×1 | ×1 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:122` |
| [`FileTreeCreateChoice`](file-tree/FileTree.tsx.md#interface-FileTreeCreateChoice) | interface | ×1 | ×1 | A second input of a create form, e.g. the branch a new worktree starts from. | `src/frontend/components/ui/file-tree/FileTree.tsx:22-30` |
| [`TreeActionButton`](file-tree/FileTree.tsx.md#interface-TreeActionButton) | function | ×1 | ×5 | A sidebar row's small icon action: faint ink, brighter on hover, red on hover when `danger`. | `src/frontend/components/ui/file-tree/FileTree.tsx:139-151` |

**`FileTreeItem`** · `src/frontend/components/ui/file-tree/FileTree.tsx:45-102` · interface · ×6 files · ×26 uses

```tsx
export interface FileTreeItem<T = unknown>
```

**`FileTree`** · `src/frontend/components/ui/file-tree/FileTree.tsx:200-468` · function · ×4 files · ×6 uses

```tsx
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel, labelAction }: FileTreeProps<T>)
```

Render every hierarchy level with the same indentation, disclosure, selection and action rules.

**`useFileTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:25-49` · function · ×3 files · ×3 uses

```ts
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController
```

Share persisted expansion across mounted tabs without activating their contents.

**`useInlineRename`** · `src/frontend/components/ui/file-tree/useInlineRename.ts:20-30` · function · ×2 files · ×2 uses

```ts
export function useInlineRename()
```

Which row of a tree is being renamed: one at a time, by a `key` unique across the trees showing it.

- `renameOf` gives a row's `FileTreeItem.rename`, `start` begins a rename from outside (F2, a menu)

**`usePathTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:64-84` · function · ×2 files · ×2 uses

```ts
export function usePathTree(storageKey?: string): FileBranchController & { expanded: ReadonlySet<string> }
```

Expansion for path-keyed trees: everything starts collapsed, and collapsing a folder collapses its contents.
With `storageKey` the open folders are kept in `localStorage` (a device setting, `lib/settings/deviceSettings.ts`).

**`DEFAULT_DRAG_KIND`** · `src/frontend/components/ui/file-tree/FileTree.tsx:122` · constant · ×1 files · ×1 uses

```tsx
export const DEFAULT_DRAG_KIND
```

**`FileTreeCreateChoice`** · `src/frontend/components/ui/file-tree/FileTree.tsx:22-30` · interface · ×1 files · ×1 uses

```tsx
export interface FileTreeCreateChoice
```

A second input of a create form, e.g. the branch a new worktree starts from.

**`TreeActionButton`** · `src/frontend/components/ui/file-tree/FileTree.tsx:139-151` · function · ×1 files · ×5 uses

```tsx
export function TreeActionButton({ icon: Icon, label, onClick, disabled, danger }: {
  icon: ElementType
  /** Accessible name, the button has no visible text. */
  label: string
  onClick: () => void
  disabled?: boolean
  danger?: boolean
})
```

A sidebar row's small icon action: faint ink, brighter on hover, red on hover when `danger`.
