# `src/frontend/features/navigation/useCodeMounts.ts`

The Code section's data: the file mounts' tree, worktrees, git status and archive state, and each workspace's Pi…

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
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../lib/backend/resources.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCodeMounts`](#interface-useCodeMounts) | function | ×2 | ×2 | File mounts of the Code section: their tree, worktrees, Pi sessions and archive state. Every tab shares the tree and… | `src/frontend/features/navigation/useCodeMounts.ts:33-96` |

<a id="interface-useCodeMounts"></a>

**`useCodeMounts`** · `src/frontend/features/navigation/useCodeMounts.ts:33-96` · function · ×2 files · ×2 uses

```ts
export function useCodeMounts({ onItemOpen }: CodeMountsOptions)
```

File mounts of the Code section: their tree, worktrees, Pi sessions and archive state. Every tab shares the tree and worktrees.
