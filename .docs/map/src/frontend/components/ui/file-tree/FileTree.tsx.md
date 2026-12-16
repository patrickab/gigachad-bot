# `src/frontend/components/ui/file-tree/FileTree.tsx`

?

## Directory

- [`src/frontend/components/ui/file-tree/`](../file-tree.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../Collapse.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../FloatingWindow.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../MenuPopover.tsx.md)
- [`src/frontend/components/ui/Skeleton.tsx`](../Skeleton.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../StyledSelect.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](useFileTree.ts.md)
- [`src/frontend/components/ui/file-tree/useInlineRename.ts`](useInlineRename.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../../../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../../../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](../../../features/pi/BrainstormCards.tsx.md)
- [`src/frontend/features/pi/FactoryDocs.tsx`](../../../features/pi/FactoryDocs.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../../features/pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileTreeItem`](#interface-FileTreeItem) | interface | ×8 | ×38 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:45-102` |
| [`FileTree`](#interface-FileTree) | function | ×6 | ×8 | Render every hierarchy level with the same indentation, disclosure, selection and action rules. | `src/frontend/components/ui/file-tree/FileTree.tsx:198-466` |
| [`DEFAULT_DRAG_KIND`](#interface-DEFAULT_DRAG_KIND) | constant | ×1 | ×1 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:120` |
| [`FileTreeCreateChoice`](#interface-FileTreeCreateChoice) | interface | ×1 | ×1 | A second input of a create form, e.g. the branch a new worktree starts from. | `src/frontend/components/ui/file-tree/FileTree.tsx:22-30` |
| [`TreeActionButton`](#interface-TreeActionButton) | function | ×1 | ×5 | A sidebar row's small icon action: faint ink, brighter on hover, red on hover when `danger`. | `src/frontend/components/ui/file-tree/FileTree.tsx:137-149` |

<a id="interface-FileTreeItem"></a>

**`FileTreeItem`** · `src/frontend/components/ui/file-tree/FileTree.tsx:45-102` · interface · ×8 files · ×38 uses

```tsx
export interface FileTreeItem<T = unknown>
```

<a id="interface-FileTree"></a>

**`FileTree`** · `src/frontend/components/ui/file-tree/FileTree.tsx:198-466` · function · ×6 files · ×8 uses

```tsx
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, labelAction }: FileTreeProps<T>)
```

Render every hierarchy level with the same indentation, disclosure, selection and action rules.

<a id="interface-DEFAULT_DRAG_KIND"></a>

**`DEFAULT_DRAG_KIND`** · `src/frontend/components/ui/file-tree/FileTree.tsx:120` · constant · ×1 files · ×1 uses

```tsx
export const DEFAULT_DRAG_KIND
```

<a id="interface-FileTreeCreateChoice"></a>

**`FileTreeCreateChoice`** · `src/frontend/components/ui/file-tree/FileTree.tsx:22-30` · interface · ×1 files · ×1 uses

```tsx
export interface FileTreeCreateChoice
```

A second input of a create form, e.g. the branch a new worktree starts from.

<a id="interface-TreeActionButton"></a>

**`TreeActionButton`** · `src/frontend/components/ui/file-tree/FileTree.tsx:137-149` · function · ×1 files · ×5 uses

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
