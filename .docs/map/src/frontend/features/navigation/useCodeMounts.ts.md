# `src/frontend/features/navigation/useCodeMounts.ts`

Data hook of the sidebar's Code section: mounts, worktrees, git status, archive state and each workspace's Pi sessions.

It does not map sessions to worktrees itself: `usePiSidebar` resolves each session's checkout, `useWorktrees` lists a mount's git worktrees for the Worktrees folder, and this hook only joins them with the mounts and the repository list.

Consumes:
- usePiSidebar, usePiRepositories (features/pi)
- useWorktrees(mounts)
- root tree and mount resources of lib/client

Provides:
- sessions (directoryCode, directoryActions, unmountedWorkspaces)
- mounts, rootTreeData, unmounted (checkouts holding sessions outside every mount), unused (never-mounted repositories without sessions)
- mountRepository, removeMount, folder (Worktrees section)

Invariants:
- `unmounted` and `unused` are decided by `isInside(repository.path, mount)`, so a worktree cwd outside any repository path stays out of both

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../factory/items.ts.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../factory/useFactoryRepos.ts.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](SidebarContext.tsx.md)
- [`src/frontend/features/navigation/useArchivedDirectories.ts`](useArchivedDirectories.ts.md)
- [`src/frontend/features/navigation/useGitStatus.ts`](useGitStatus.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](useWorktrees.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCodeMounts`](#interface-useCodeMounts) | function | ×2 | ×2 | File mounts of the Code section: their tree, worktrees, Pi sessions and archive state. Every tab shares the tree and… | `src/frontend/features/navigation/useCodeMounts.ts:35-98` |

<a id="interface-useCodeMounts"></a>

**`useCodeMounts`** · `src/frontend/features/navigation/useCodeMounts.ts:35-98` · function · ×2 files · ×2 uses

```ts
export function useCodeMounts({ onItemOpen }: CodeMountsOptions)
```

File mounts of the Code section: their tree, worktrees, Pi sessions and archive state. Every tab shares the tree and worktrees.
