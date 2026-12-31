# `src/frontend/features/pi/usePiSidebar.tsx`

Builds the sidebar's Sessions folders with status, pins and deletes, and says what deleting a session does

Turns the shared session list into the tree rows of the workspace sidebar, under the checkout each session belongs to. It also provides the status dots that the session picker, inbox and tab picker show, and the delete step the sidebar and the session picker share.

Consumes:
- The shared list of session rows and their live statuses
- The checkout and worktree rules of `threads/sessionCheckouts`
- From the caller of the sidebar hook, a function that reads the tab in front at the time of the call

Provides:
- A Sessions folder per directory, without archived sessions, with forks nested under their parent and an action to start a session
- The row id of a session: the sidebar hook does not mark the session in front, its caller does that by this id
- The checkouts that hold unarchived sessions but lie outside every mounted folder
- The status and unread marks of a session or a group of them
- A delete that removes the session and its composer draft and sends the front tab to the start page if it shows that session once the delete is done

State:
- Deleted rows are hidden in the component while their delete runs and shown again when it is refused or fails; pins change the shared list itself

Facts:
- The sidebar hook takes the tab through a stable read function instead of reading it while rendering, so it does not render on a tab switch
- Pressing the row of the session in front does not reopen it but is handed to the factory view (`pressSessionInFront`)
- Each session's checkout is resolved once per list refresh, not once per directory
- A delete in the sidebar first asks before unmerged work goes; the shared delete step does not ask
- The composer draft is removed with the session, else it would stay in `localStorage` for good
- The front tab is read after the delete, since the user may have opened another session in it meanwhile
- Sessions outside every known checkout are left out of the unmounted groups

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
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
| [`PiStatusDot`](#interface-PiStatusDot) | function | ×2 | ×2 | Turns cold on screen when the session's cache does; `progress` of its merge shows as an arc around it. | `src/frontend/features/pi/usePiSidebar.tsx:53-56` |
| [`ReadFront`](#interface-ReadFront) | type | ×2 | ×2 | The tab in front at the time of the call. | `src/frontend/features/pi/usePiSidebar.tsx:68` |
| [`sessionRowId`](#interface-sessionRowId) | constant | ×1 | ×1 | Id of a session's sidebar row. | `src/frontend/features/pi/usePiSidebar.tsx:95` |
| [`usePiSidebar`](#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for agent sessions: worktree sessions under their main checkout, forks under their parent. The caller… | `src/frontend/features/pi/usePiSidebar.tsx:109-187` |
| [`usePiThreadUnread`](#interface-usePiThreadUnread) | function | ×1 | ×1 |  | `src/frontend/features/pi/usePiSidebar.tsx:58-60` |
| [`useReadFront`](#interface-useReadFront) | function | ×1 | ×1 | A stable function: those who only get it do not render on a tab switch. | `src/frontend/features/pi/usePiSidebar.tsx:71-76` |
| [`useSessionDelete`](#interface-useSessionDelete) | function | ×1 | ×1 | `deleteSession` for the enclosing tab, in the app's chrome the tab in front. | `src/frontend/features/pi/usePiSidebar.tsx:89-92` |
| [`PiSessionsDot`](#interface-PiSessionsDot) | function | ×0 | ×0 | The most pressing dot of `statuses`. | `src/frontend/features/pi/usePiSidebar.tsx:63-65` |
| [`PiWorkspaceGroup`](#interface-PiWorkspaceGroup) | interface | ×0 | ×0 |  | `src/frontend/features/pi/usePiSidebar.tsx:29-33` |
| [`unmountedPiWorkspaces`](#interface-unmountedPiWorkspaces) | function | ×0 | ×0 | Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out. | `src/frontend/features/pi/usePiSidebar.tsx:36-46` |

<a id="interface-PiStatusDot"></a>

**`PiStatusDot`** · `src/frontend/features/pi/usePiSidebar.tsx:53-56` · function · ×2 files · ×2 uses

```tsx
export function PiStatusDot({ status, isSupervisor, progress = null }: { status: SessionStatus; isSupervisor?: boolean; progress?: GateProgress | null })
```

Turns cold on screen when the session's cache does; `progress` of its merge shows as an arc around it.

<a id="interface-ReadFront"></a>

**`ReadFront`** · `src/frontend/features/pi/usePiSidebar.tsx:68` · type · ×2 files · ×2 uses

```tsx
export type ReadFront
```

The tab in front at the time of the call.

<a id="interface-sessionRowId"></a>

**`sessionRowId`** · `src/frontend/features/pi/usePiSidebar.tsx:95` · constant · ×1 files · ×1 uses

```tsx
export const sessionRowId
```

Id of a session's sidebar row.

<a id="interface-usePiSidebar"></a>

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:109-187` · function · ×1 files · ×1 uses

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

<a id="interface-usePiThreadUnread"></a>

**`usePiThreadUnread`** · `src/frontend/features/pi/usePiSidebar.tsx:58-60` · function · ×1 files · ×1 uses

```tsx
export function usePiThreadUnread(threadId: string | null): boolean
```

<a id="interface-useReadFront"></a>

**`useReadFront`** · `src/frontend/features/pi/usePiSidebar.tsx:71-76` · function · ×1 files · ×1 uses

```tsx
export function useReadFront(): ReadFront
```

A stable function: those who only get it do not render on a tab switch.

<a id="interface-useSessionDelete"></a>

**`useSessionDelete`** · `src/frontend/features/pi/usePiSidebar.tsx:89-92` · function · ×1 files · ×1 uses

```tsx
export function useSessionDelete(): (row: SessionRow) => Promise<void>
```

`deleteSession` for the enclosing tab, in the app's chrome the tab in front.

<a id="interface-PiSessionsDot"></a>

**`PiSessionsDot`** · `src/frontend/features/pi/usePiSidebar.tsx:63-65` · function · ×0 files · ×0 uses

```tsx
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] })
```

The most pressing dot of `statuses`.

<a id="interface-PiWorkspaceGroup"></a>

**`PiWorkspaceGroup`** · `src/frontend/features/pi/usePiSidebar.tsx:29-33` · interface · ×0 files · ×0 uses

```tsx
export interface PiWorkspaceGroup
```

<a id="interface-unmountedPiWorkspaces"></a>

**`unmountedPiWorkspaces`** · `src/frontend/features/pi/usePiSidebar.tsx:36-46` · function · ×0 files · ×0 uses

```tsx
export function unmountedPiWorkspaces(rows: readonly SessionRow[], repositoryOf: (row: SessionRow) => PiRepository | undefined, mounts: readonly string[]): PiWorkspaceGroup[]
```

Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out.
