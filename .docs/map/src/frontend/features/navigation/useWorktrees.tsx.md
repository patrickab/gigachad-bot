# `src/frontend/features/navigation/useWorktrees.tsx`

Lets the user see, pick, create and remove the git worktrees of a mounted repository in the sidebar.

A worktree is a second checkout of the same repository. Each mounted clone gets a "Worktrees" folder; picking an entry makes the mount show that checkout's files instead of the clone's.

Consumes:
- The shared worktree list per mount, with branches, default branch and change counts
- Backend calls that create and remove worktrees and delete branches; status 409 means a confirmation is needed

Provides:
- The "Worktrees" folder row of a mount, or null when it is no clone or its list failed to load
- The worktree paths shown instead of their clones, which select the file tree to request

Invariants:
- Only one removal runs at a time: other rows offer no delete meanwhile
- The clone's row offers no removal, and selecting it clears the stored choice

State:
- The picked worktree per mount in stored JSON under `active_worktrees`
- The running removal with its open question, in memory

Facts:
- Removal asks in steps: force when there are uncommitted changes, then, for a worktree on a branch, whether to delete the branch, then force when it has unmerged commits
- A stored worktree that no longer exists falls back to the clone in the folder, but its path is still in the paths for the tree request
- Only the clone, the default branch's checkout, the shown one and separately mounted worktrees are listed, since agent worktrees would bury them
- When no listed worktree has the default branch checked out, an extra row asks the backend for that checkout and selects the path it returns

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
