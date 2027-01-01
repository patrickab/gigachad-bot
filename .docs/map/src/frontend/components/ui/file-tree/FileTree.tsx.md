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
- Given new items, renders only the rows whose item is another object, so a caller that keeps the unchanged ones pays for the changes alone

Invariants:
- Row ids are unique across the tree: selection, expansion and drop marks go by id
- Multi-selectable rows need ids that are file paths: those ids reach the drop callback as paths
- Rows are memoised on their item: whatever a row or one below it shows differently needs a new item object for it and its ancestors, not a mutation

State:
- Selection, open create form, uncapped branches and errors are local; expansion belongs to the controller

Facts:
- A new `controller` or `renderBeforeItem` function renders every row again, so callers should keep both steady
- The shared row state reaches rows through a context that new items leave unchanged; Shift selection therefore reads the current items from a ref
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
- [`src/frontend/components/ui/TreeGuides.tsx`](../TreeGuides.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](useFileTree.ts.md)
- [`src/frontend/components/ui/file-tree/useInlineRename.ts`](useInlineRename.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useRequiredContext.ts`](../../../hooks/useRequiredContext.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../../../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](../../../features/factory/panel/BrainstormRecords.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../../../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../../features/pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileTreeItem`](#interface-FileTreeItem) | interface | ×8 | ×31 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:50-106` |
| [`FileTree`](#interface-FileTree) | function | ×4 | ×7 | Shows `items` as a tree. A failed create, move or rename shows its reason in the tree. | `src/frontend/components/ui/file-tree/FileTree.tsx:492-521` |
| [`DEFAULT_DRAG_KIND`](#interface-DEFAULT_DRAG_KIND) | constant | ×1 | ×1 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:125` |
| [`FileTreeCreateChoice`](#interface-FileTreeCreateChoice) | interface | ×1 | ×1 | A second input of a create form, e.g. the branch a new worktree starts from. | `src/frontend/components/ui/file-tree/FileTree.tsx:25-35` |
| [`TreeActionButton`](#interface-TreeActionButton) | function | ×1 | ×4 | A row's small icon button. | `src/frontend/components/ui/file-tree/FileTree.tsx:146-157` |

<a id="interface-FileTreeItem"></a>

**`FileTreeItem`** · `src/frontend/components/ui/file-tree/FileTree.tsx:50-106` · interface · ×8 files · ×31 uses

```tsx
export interface FileTreeItem<T = unknown>
```

<a id="interface-FileTree"></a>

**`FileTree`** · `src/frontend/components/ui/file-tree/FileTree.tsx:492-521` · function · ×4 files · ×7 uses

```tsx
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel }: FileTreeProps<T>)
```

Shows `items` as a tree. A failed create, move or rename shows its reason in the tree.

<a id="interface-DEFAULT_DRAG_KIND"></a>

**`DEFAULT_DRAG_KIND`** · `src/frontend/components/ui/file-tree/FileTree.tsx:125` · constant · ×1 files · ×1 uses

```tsx
export const DEFAULT_DRAG_KIND
```

<a id="interface-FileTreeCreateChoice"></a>

**`FileTreeCreateChoice`** · `src/frontend/components/ui/file-tree/FileTree.tsx:25-35` · interface · ×1 files · ×1 uses

```tsx
export interface FileTreeCreateChoice
```

A second input of a create form, e.g. the branch a new worktree starts from.

<a id="interface-TreeActionButton"></a>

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
