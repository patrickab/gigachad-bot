# `src/frontend/features/pi/usePiSidebar.tsx`

Builds the sidebar's Sessions folders and does what archiving or deleting a session in a desktop list does.

Turns the shared session list into the tree rows of the workspace sidebar, under the checkout each session belongs to. It also provides the status dots of the desktop's session lists and the removal hook the sidebar, the session picker and the session inbox share.

Consumes:
- The shared list of session rows and their live statuses
- The checkout and worktree rules of `threads/sessionCheckouts`
- The check and question for unmerged work (`useUnmergedConfirmation`)
- A function that reads the tab in front at the time of the call
- The id of a session's sidebar row, defined with the thread types

Provides:
- A Sessions folder per directory, without archived sessions, with forks nested under their parent and actions to pin, delete and start a session
- Rows without a mark for the session in front: the sidebar marks it by the row id
- The checkouts that hold unarchived sessions but lie outside every mounted folder
- The status and unread marks of a session or a group of them
- A removal hook that archives, deletes or restores a session, hiding its row meanwhile and keeping the error; archive and delete ask before unmerged work goes and send the front tab to the start page if it still shows that session

State:
- Rows being removed or restored are hidden in the hook's component state and shown again when the change ends; pins change the shared list itself

Facts:
- The sidebar hook takes the tab through a stable read function instead of reading it while rendering, so it does not render on a tab switch
- Pressing the row of the session in front does not reopen it but is handed to the factory view (`pressSessionInFront`)
- Each session's checkout is resolved once per list refresh, not once per directory
- A second removal of a row whose removal or question is under way does nothing
- The composer draft is removed with a deleted session, else it would stay in `localStorage` for good
- The front tab is read after the removal, since the user may have opened another session in it meanwhile
- The caller must render the returned `dialog`, else the question for unmerged work never shows
- Sessions outside every known checkout are left out of the unmounted groups

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/SessionDot.tsx`](../../components/ui/SessionDot.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/sessionStandings.ts`](../threads/sessionStandings.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](../navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiStatusDot`](#interface-PiStatusDot) | function | ×3 | ×3 | Turns cold on screen when the session's cache does; `progress` of its merge shows as an arc around it. | `src/frontend/features/pi/usePiSidebar.tsx:55-58` |
| [`useReadFront`](#interface-useReadFront) | function | ×3 | ×3 | A stable function: those who only get it do not render on a tab switch. | `src/frontend/features/pi/usePiSidebar.tsx:69-74` |
| [`ReadFront`](#interface-ReadFront) | type | ×2 | ×2 | The tab in front at the time of the call. | `src/frontend/features/pi/usePiSidebar.tsx:66` |
| [`useSessionRemoval`](#interface-useSessionRemoval) | function | ×2 | ×2 | Archives, deletes and restores the sessions of one list, hiding each row while its change runs. The caller leaves out… | `src/frontend/features/pi/usePiSidebar.tsx:93-135` |
| [`usePiSidebar`](#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for agent sessions: worktree sessions under their main checkout, forks under their parent. The caller… | `src/frontend/features/pi/usePiSidebar.tsx:149-213` |
| [`PiSessionsDot`](#interface-PiSessionsDot) | function | ×0 | ×0 | The most pressing dot of `statuses`. | `src/frontend/features/pi/usePiSidebar.tsx:61-63` |
| [`PiWorkspaceGroup`](#interface-PiWorkspaceGroup) | interface | ×0 | ×0 |  | `src/frontend/features/pi/usePiSidebar.tsx:31-35` |
| [`unmountedPiWorkspaces`](#interface-unmountedPiWorkspaces) | function | ×0 | ×0 | Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out. | `src/frontend/features/pi/usePiSidebar.tsx:38-48` |

<a id="interface-PiStatusDot"></a>

**`PiStatusDot`** · `src/frontend/features/pi/usePiSidebar.tsx:55-58` · function · ×3 files · ×3 uses

```tsx
export function PiStatusDot({ status, isSupervisor, progress = null }: { status: SessionStatus; isSupervisor?: boolean; progress?: GateProgress | null })
```

Turns cold on screen when the session's cache does; `progress` of its merge shows as an arc around it.

<a id="interface-useReadFront"></a>

**`useReadFront`** · `src/frontend/features/pi/usePiSidebar.tsx:69-74` · function · ×3 files · ×3 uses

```tsx
export function useReadFront(): ReadFront
```

A stable function: those who only get it do not render on a tab switch.

<a id="interface-ReadFront"></a>

**`ReadFront`** · `src/frontend/features/pi/usePiSidebar.tsx:66` · type · ×2 files · ×2 uses

```tsx
export type ReadFront
```

The tab in front at the time of the call.

<a id="interface-useSessionRemoval"></a>

**`useSessionRemoval`** · `src/frontend/features/pi/usePiSidebar.tsx:93-135` · function · ×2 files · ×2 uses

```tsx
export function useSessionRemoval(readFront: ReadFront)
```

Archives, deletes and restores the sessions of one list, hiding each row while its change runs.
The caller leaves out the `hidden` rows, shows `error` and renders `dialog`, which asks before unmerged work goes.

<a id="interface-usePiSidebar"></a>

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:149-213` · function · ×1 files · ×1 uses

```tsx
export function usePiSidebar({ readFront, onOpen, workspaceActions }: {
  readFront: ReadFront
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
})
```

Sidebar rows for agent sessions: worktree sessions under their main checkout, forks under their parent.
The caller renders `dialog`, which asks before unmerged work is deleted, and marks the row of the session in front.

<a id="interface-PiSessionsDot"></a>

**`PiSessionsDot`** · `src/frontend/features/pi/usePiSidebar.tsx:61-63` · function · ×0 files · ×0 uses

```tsx
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] })
```

The most pressing dot of `statuses`.

<a id="interface-PiWorkspaceGroup"></a>

**`PiWorkspaceGroup`** · `src/frontend/features/pi/usePiSidebar.tsx:31-35` · interface · ×0 files · ×0 uses

```tsx
export interface PiWorkspaceGroup
```

<a id="interface-unmountedPiWorkspaces"></a>

**`unmountedPiWorkspaces`** · `src/frontend/features/pi/usePiSidebar.tsx:38-48` · function · ×0 files · ×0 uses

```tsx
export function unmountedPiWorkspaces(rows: readonly SessionRow[], repositoryOf: (row: SessionRow) => PiRepository | undefined, mounts: readonly string[]): PiWorkspaceGroup[]
```

Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out.
