# `src/frontend/features/navigation/useWorktrees.tsx`

Lists, switches, creates and removes the git worktrees of each mounted clone for the sidebar's Worktrees folder.

Concerns the file tree (which checkout a mount shows), not session grouping. A worktree row appears only for the clone, the shown checkout, the default branch and worktrees mounted on their own, so agent worktrees stay hidden.

Consumes:
- worktreesResource(mount) (`is_clone`, `worktrees`, `default_branch`), createWorktree, removeWorktree, deleteWorktreeBranch, openDefaultWorktree
- stored `active_worktrees` (mount -> worktree path)

Provides:
- useWorktrees(mounts): activeWorktrees (paths the file tree shows in place of clones) and folder(mount)

Invariants:
- The mount keeps its registered clone path as id; only the shown tree switches to the worktree
- Never maps threads to worktrees

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/WorktreesIcon.tsx`](../../components/ui/WorktreesIcon.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](../../hooks/useStoredJson.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWorktrees`](#interface-useWorktrees) | function | ×1 | ×1 | Worktrees of every clone mount: which one each mount shows, and its sidebar "Worktrees" folder. Every tab shares the… | `src/frontend/features/navigation/useWorktrees.tsx:65-191` |

<a id="interface-useWorktrees"></a>

**`useWorktrees`** · `src/frontend/features/navigation/useWorktrees.tsx:65-191` · function · ×1 files · ×1 uses

```tsx
export function useWorktrees(mounts: string[])
```

Worktrees of every clone mount: which one each mount shows, and its sidebar "Worktrees" folder. Every tab shares the lists.
