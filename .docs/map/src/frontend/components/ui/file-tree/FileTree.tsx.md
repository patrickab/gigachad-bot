# `src/frontend/components/ui/file-tree/FileTree.tsx`

The app's shared tree of projects, files, sessions and diffs, with drag, rename, create and row menus.

Callers describe their rows as data and this file draws every level by the same rules, so project, code and session trees behave alike. What a row does (open, move, rename, delete) stays with the caller's callbacks.

Consumes:
- Rows as nested items with optional abilities; an ability not given is not shown
- An expansion controller that knows which branches are open
- Per-row rename state from the inline rename hook

Provides:
- Ctrl and Shift multi-selection, dragged together as file paths
- Rows and sections as drop targets for the drag kinds they accept
- Inline creation with an optional second choice, which may open a follow-up choice
- Section strips above a branch's children, one section open at a time
- Failures of create, move and rename shown inside the tree

Invariants:
- Row ids are unique across the tree: selection, expansion and drop marks go by id
- Multi-selectable rows need ids that are file paths: those ids reach the drop callback as paths

State:
- Selection, open create form, uncapped branches and errors are local; expansion belongs to the controller

Facts:
- Drag data is unreadable before the drop, so the kind travels in the data type's name
- An item appearing among its own ancestors is skipped, which stops cyclic data from recursing
- The choice window is portaled, because the sidebar would contain and squeeze a fixed overlay
- A create form's choice window takes its keys from the window, since its list never has the focus
- The create form's name field takes the focus once no choice window is open
- Leaving a rename after the same name was refused drops it instead of asking again
- Branches over their child limit still show a later child holding the active row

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
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../../features/factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../../features/pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileTreeItem`](#interface-FileTreeItem) | interface | ×6 | ×26 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:44-101` |
| [`FileTree`](#interface-FileTree) | function | ×4 | ×6 | Render every hierarchy level with the same indentation, disclosure, selection and action rules. | `src/frontend/components/ui/file-tree/FileTree.tsx:199-466` |
| [`DEFAULT_DRAG_KIND`](#interface-DEFAULT_DRAG_KIND) | constant | ×1 | ×1 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:121` |
| [`FileTreeCreateChoice`](#interface-FileTreeCreateChoice) | interface | ×1 | ×1 | A second input of a create form, e.g. the branch a new worktree starts from. | `src/frontend/components/ui/file-tree/FileTree.tsx:21-29` |
| [`TreeActionButton`](#interface-TreeActionButton) | function | ×1 | ×5 | A sidebar row's small icon action: faint ink, brighter on hover, red on hover when `danger`. | `src/frontend/components/ui/file-tree/FileTree.tsx:138-150` |

<a id="interface-FileTreeItem"></a>

**`FileTreeItem`** · `src/frontend/components/ui/file-tree/FileTree.tsx:44-101` · interface · ×6 files · ×26 uses

```tsx
export interface FileTreeItem<T = unknown>
```

<a id="interface-FileTree"></a>

**`FileTree`** · `src/frontend/components/ui/file-tree/FileTree.tsx:199-466` · function · ×4 files · ×6 uses

```tsx
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel, labelAction }: FileTreeProps<T>)
```

Render every hierarchy level with the same indentation, disclosure, selection and action rules.

<a id="interface-DEFAULT_DRAG_KIND"></a>

**`DEFAULT_DRAG_KIND`** · `src/frontend/components/ui/file-tree/FileTree.tsx:121` · constant · ×1 files · ×1 uses

```tsx
export const DEFAULT_DRAG_KIND
```

<a id="interface-FileTreeCreateChoice"></a>

**`FileTreeCreateChoice`** · `src/frontend/components/ui/file-tree/FileTree.tsx:21-29` · interface · ×1 files · ×1 uses

```tsx
export interface FileTreeCreateChoice
```

A second input of a create form, e.g. the branch a new worktree starts from.

<a id="interface-TreeActionButton"></a>

**`TreeActionButton`** · `src/frontend/components/ui/file-tree/FileTree.tsx:138-150` · function · ×1 files · ×5 uses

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
