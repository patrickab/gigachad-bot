# `src/frontend/features/navigation/useWorktrees.tsx`

Lets the user see, pick, create and remove the git worktrees of a mounted repository in the sidebar.

A worktree is a second checkout of the same repository. Each mounted clone gets a "Worktrees" folder; picking an entry makes the mount show that checkout's files instead of the clone's.

Consumes:
- The shared worktree list per mount and selected checkout, with branches, default branch and the change counts of the shown worktrees
- Backend calls that create and remove worktrees and delete branches; status 409 means a confirmation is needed
- From the caller, whether each mount's folder is shown

Provides:
- The "Worktrees" folder row of a mount; null for one that is no clone, or while no list of it was read
- All stored worktree selections, which key the file tree request

Invariants:
- Only one removal runs at a time: rows offer no delete meanwhile
- The clone's row offers no removal, and selecting it clears the stored choice
- The selections for the tree request must not be filtered by `mounts`: the mounts are known only from the tree's answer, so the first request would name no worktree

State:
- The picked worktree per mount in stored JSON under `active_worktrees`
- The last list shown per mount, in memory
- The running removal with its open question, in memory
- The last removed worktree, in memory until the shown list of its mount lacks it

Facts:
- Every mount's list is read once; from then on only shown mounts subscribe, so a closed one's list is not re-read after a change and shows outdated at first when opened
- Until every mount has a list all stay subscribed, because a mount leaving the set would abort the first reads of the others
- The list is read quietly: a failed read shows no error beside a list already shown
- The list is keyed by mount and selected checkout, so picking another one reads it again; the previous list stays shown until the new one arrives, or for good while that read fails
- Creating a worktree and opening the default branch read the new checkout's list before selecting it, since the shown list may not hold it
- Removal asks in steps: force when there are uncommitted changes, then, for a worktree on a branch, whether to delete the branch, then force when it has unmerged commits
- Mount trees and worktree lists are invalidated when a removal ends, and already when the folder is gone and the branch question opens
- The row being removed stays listed at its earlier place until the removal ends, even when a list read meanwhile lacks it, so its question or error stays visible
- A removed worktree's row offers no selection and no removal, since the shown list may still hold it
- A stored worktree that no longer exists falls back to the clone in the folder, but its path is still in the paths for the tree request
- Selections of folders no longer mounted are sent with the tree request too
- Only the clone, the default branch's checkout, the shown one, the one being removed and separately mounted worktrees are listed, since agent worktrees would bury them
- When neither a listed worktree nor the one being removed has the default branch checked out, an extra row asks the backend for that checkout and selects the path it returns

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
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
| [`useWorktrees`](#interface-useWorktrees) | function | ×1 | ×1 | The selected worktrees and the sidebar's "Worktrees" folder of each of the `mounts`. | `src/frontend/features/navigation/useWorktrees.tsx:82-240` |

<a id="interface-useWorktrees"></a>

**`useWorktrees`** · `src/frontend/features/navigation/useWorktrees.tsx:82-240` · function · ×1 files · ×1 uses

```tsx
export function useWorktrees(mounts: string[], isShown: (mount: string) => boolean)
```

The selected worktrees and the sidebar's "Worktrees" folder of each of the `mounts`.

- Every list is read once. From then on only the lists of mounts whose folder `isShown` are read again
- A list outdated meanwhile shows at once with its folder, until the new one arrives
