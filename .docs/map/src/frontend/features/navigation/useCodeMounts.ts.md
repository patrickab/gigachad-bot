# `src/frontend/features/navigation/useCodeMounts.ts`

Collects what the sidebar shows about code folders: files, git worktrees, git status and agent sessions.

A mount is a folder on the backend's disk added to the sidebar. Besides mounts it finds checkouts that hold agent (Pi) sessions without being mounted, and known repositories not used yet. The sidebar's tree builder turns the result into rows.

Consumes:
- The shared mount tree resource, keyed by the worktrees currently shown in place of their clones
- Agent sessions and known repositories from the Pi sidebar data
- Host access, which gates the action to open a folder's agent factory

Provides:
- Mounted, unmounted-with-sessions and unused checkouts as separate groups
- Mounting that also refreshes the tree and the file picker's availability, and removal with undo

Invariants:
- The tree and worktrees are re-read on tab switch only while the sidebar is open; opening it reads them again

State:
- The last loaded tree, kept on screen until the tree for a newly picked worktree arrives, so the section never empties

Facts:
- No event reports changes on disk or in a worktree's status, so bringing a tab to the front triggers a re-read shared by every tab
- The first read of the tree and worktrees happens even while the sidebar is collapsed
- The effect that retries failed reads of the whole data layer on a tab switch lives here, so it runs only while the sidebar component is mounted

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
