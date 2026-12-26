# `src/frontend/features/navigation/useCodeMounts.ts`

Collects what the sidebar shows about code folders: files, git worktrees, git status and agent sessions.

A mount is a folder on the backend's disk added to the sidebar. Besides mounts it finds checkouts that hold agent sessions without being mounted, and known repositories not used yet; the sidebar's tree builder turns the result into rows. It also holds the re-reads a tab switch triggers.

Consumes:
- The shared mount tree resource, keyed by the shown worktrees and the open folders
- The file watch's notices of changed git checkouts
- Agent sessions from the Pi sidebar data and known repositories

Provides:
- Mounted, unmounted-with-sessions and unused checkouts as separate groups
- Mounting that also refreshes the tree and the file picker's availability, and removal with undo
- The re-read of disk-backed values once per tab switch

Invariants:
- The tab-switch re-read is called from the always mounted frame: it covers the whole data layer, not only the sidebar

State:
- The last loaded tree, kept on screen until the tree for other worktrees or open folders arrives

Facts:
- Every tab switch re-reads every loaded mount tree and worktree list, besides the disk-backed project lists, architectures and plugins
- While the page is visible each shown root's checkout is watched, and a change re-reads the trees and that mount's worktrees
- The watch cannot tell changes in a mount without git, of ignored files or to a worktree not shown, hence the tab-switch re-reads
- The tree of folders open before is forgotten, so returning to them reads the disk

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../factory/items.ts.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../factory/useFactoryRepos.ts.md)
- [`src/frontend/features/navigation/useArchivedDirectories.ts`](useArchivedDirectories.ts.md)
- [`src/frontend/features/navigation/useGitStatus.ts`](useGitStatus.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](useWorktrees.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCodeMounts`](#interface-useCodeMounts) | function | ×2 | ×2 | File mounts of the Code section: their tree, worktrees, Pi sessions and archive state. Every tab shares the tree and… | `src/frontend/features/navigation/useCodeMounts.ts:53-124` |
| [`mountThen`](#interface-mountThen) | function | ×1 | ×2 | Run `add`, then read the tree again; the file picker's availability may change with it. | `src/frontend/features/navigation/useCodeMounts.ts:40-44` |
| [`useActivationReads`](#interface-useActivationReads) | function | ×1 | ×1 | Read again what changes without an event, and every failed read of the data layer, whenever another tab comes to the… | `src/frontend/features/navigation/useCodeMounts.ts:33-37` |

<a id="interface-useCodeMounts"></a>

**`useCodeMounts`** · `src/frontend/features/navigation/useCodeMounts.ts:53-124` · function · ×2 files · ×2 uses

```ts
export function useCodeMounts({ expandedFolders, onItemOpen }: CodeMountsOptions)
```

File mounts of the Code section: their tree, worktrees, Pi sessions and archive state. Every tab shares the tree and worktrees.

<a id="interface-mountThen"></a>

**`mountThen`** · `src/frontend/features/navigation/useCodeMounts.ts:40-44` · function · ×1 files · ×2 uses

```ts
export async function mountThen(add: () => Promise<unknown>)
```

Run `add`, then read the tree again; the file picker's availability may change with it.

<a id="interface-useActivationReads"></a>

**`useActivationReads`** · `src/frontend/features/navigation/useCodeMounts.ts:33-37` · function · ×1 files · ×1 uses

```ts
export function useActivationReads(tabId: string)
```

Read again what changes without an event, and every failed read of the data layer, whenever another tab comes to the front.
