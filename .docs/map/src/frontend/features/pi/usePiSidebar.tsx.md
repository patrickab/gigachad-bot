# `src/frontend/features/pi/usePiSidebar.tsx`

Builds the sidebar's Sessions folders: which agent sessions belong to a repository, their status, pins and deletes.

Sessions often run in worktrees (extra checkouts of a repository), so their folder alone does not tell where they belong. This file maps each session to its main checkout, groups and nests the rows for the workspace sidebar, and shares the same lookup, status dots and repository list with the session, workspace and tab pickers.

Consumes:
- The shared list of session rows and their live statuses
- The folders a session may start in, from `/api/pi/repos`: those directly under `~/git` and `~/dev`, Git checkouts elsewhere under the home folder and folders added to the stored list, without `~/git/worktrees`
- The worktree layout `<parent folder of the checkout>/worktrees/<repository>/<branch>`; the backend creates its worktrees under `~/git/worktrees`, which is that place only for a checkout directly under `~/git`

Provides:
- A Sessions folder per directory, without archived sessions, with forks nested under their parent and an action to start a session
- The checkouts that hold unarchived sessions but lie outside every mounted folder
- The checkout, worktree name and display folder of any session

Invariants:
- The worktree path rule must match where the backend puts worktrees, else their sessions lose their repository
- The deepest matching checkout wins, so a checkout at `~` never takes the sessions of `~/git/x`

State:
- Deleted rows and changed pins are held in the component and shown before the list is read again; a failed call reverts them

Facts:
- Worktrees named `slot-<n>` or `read-<n>` are the factory's reusable ones; their name says nothing about a session and is not shown
- Deleting a session also removes its composer draft, which would otherwise stay in `localStorage`
- Sessions outside every known checkout are left out of the unmounted groups; the session picker still lists and opens them

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](../mobile/sessions/sessionEntries.ts.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](RepoWiki.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePiRepositories`](#interface-usePiRepositories) | function | ×8 | ×9 | The checkouts under `~/git`, empty until read. | `src/frontend/features/pi/usePiSidebar.tsx:37-39` |
| [`piSessionRepository`](#interface-piSessionRepository) | function | ×7 | ×8 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/pi/usePiSidebar.tsx:47-55` |
| [`PiStatusDot`](#interface-PiStatusDot) | function | ×2 | ×2 | The dot of `status` (`sessionStatusMark`), turning cold on screen when its cache does; larger for a session that… | `src/frontend/features/pi/usePiSidebar.tsx:111-113` |
| [`piSessionFolder`](#interface-piSessionFolder) | function | ×2 | ×3 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/pi/usePiSidebar.tsx:72-75` |
| [`usePiRepositoriesRead`](#interface-usePiRepositoriesRead) | function | ×2 | ×2 | The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed. | `src/frontend/features/pi/usePiSidebar.tsx:31-34` |
| [`piSessionWorktree`](#interface-piSessionWorktree) | function | ×1 | ×1 | Branch folder of a session that ran in a worktree of its own name, else null. | `src/frontend/features/pi/usePiSidebar.tsx:66-69` |
| [`piSessionsInside`](#interface-piSessionsInside) | function | ×1 | ×1 | Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. | `src/frontend/features/pi/usePiSidebar.tsx:83-85` |
| [`usePiSidebar`](#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:142-227` |
| [`usePiThreadUnread`](#interface-usePiThreadUnread) | function | ×1 | ×1 | Whether thread `threadId` changed since the user last read it; false for null. | `src/frontend/features/pi/usePiSidebar.tsx:116-118` |
| [`PiSessionsDot`](#interface-PiSessionsDot) | function | ×0 | ×0 | The most pressing dot of `statuses` (`sessionGroupMark`), e.g. on a Sessions section. | `src/frontend/features/pi/usePiSidebar.tsx:121-123` |
| [`PiWorkspaceGroup`](#interface-PiWorkspaceGroup) | interface | ×0 | ×0 |  | `src/frontend/features/pi/usePiSidebar.tsx:87-91` |
| [`unmountedPiWorkspaces`](#interface-unmountedPiWorkspaces) | function | ×0 | ×0 | Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out. | `src/frontend/features/pi/usePiSidebar.tsx:94-104` |

<a id="interface-usePiRepositories"></a>

**`usePiRepositories`** · `src/frontend/features/pi/usePiSidebar.tsx:37-39` · function · ×8 files · ×9 uses

```tsx
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git`, empty until read.

<a id="interface-piSessionRepository"></a>

**`piSessionRepository`** · `src/frontend/features/pi/usePiSidebar.tsx:47-55` · function · ×7 files · ×8 uses

```tsx
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

<a id="interface-PiStatusDot"></a>

**`PiStatusDot`** · `src/frontend/features/pi/usePiSidebar.tsx:111-113` · function · ×2 files · ×2 uses

```tsx
export function PiStatusDot({ status, isSupervisor }: { status: SessionStatus; isSupervisor?: boolean })
```

The dot of `status` (`sessionStatusMark`), turning cold on screen when its cache does; larger for a session that started a factory wave.

<a id="interface-piSessionFolder"></a>

**`piSessionFolder`** · `src/frontend/features/pi/usePiSidebar.tsx:72-75` · function · ×2 files · ×3 uses

```tsx
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

<a id="interface-usePiRepositoriesRead"></a>

**`usePiRepositoriesRead`** · `src/frontend/features/pi/usePiSidebar.tsx:31-34` · function · ×2 files · ×2 uses

```tsx
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean }
```

The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed.

<a id="interface-piSessionWorktree"></a>

**`piSessionWorktree`** · `src/frontend/features/pi/usePiSidebar.tsx:66-69` · function · ×1 files · ×1 uses

```tsx
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null
```

Branch folder of a session that ran in a worktree of its own name, else null.

<a id="interface-piSessionsInside"></a>

**`piSessionsInside`** · `src/frontend/features/pi/usePiSidebar.tsx:83-85` · function · ×1 files · ×1 uses

```tsx
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[]
```

Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it.

<a id="interface-usePiSidebar"></a>

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:142-227` · function · ×1 files · ×1 uses

```tsx
export function usePiSidebar({ onOpen, workspaceActions }: {
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
})
```

Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5).

- Each mount and each checkout outside the mounts gets a Sessions folder, worktree sessions sit under their main checkout
- Forks nest under their parent, a row shows its worktree, pin and running/waiting/unread dot
- A row opens its thread (a file's row imports it first), or switches to the tab already showing it; `+` starts a thread in a new tab
- Sessions pin from their row's menu and delete with its trash button

<a id="interface-usePiThreadUnread"></a>

**`usePiThreadUnread`** · `src/frontend/features/pi/usePiSidebar.tsx:116-118` · function · ×1 files · ×1 uses

```tsx
export function usePiThreadUnread(threadId: string | null): boolean
```

Whether thread `threadId` changed since the user last read it; false for null.

<a id="interface-PiSessionsDot"></a>

**`PiSessionsDot`** · `src/frontend/features/pi/usePiSidebar.tsx:121-123` · function · ×0 files · ×0 uses

```tsx
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] })
```

The most pressing dot of `statuses` (`sessionGroupMark`), e.g. on a Sessions section.

<a id="interface-PiWorkspaceGroup"></a>

**`PiWorkspaceGroup`** · `src/frontend/features/pi/usePiSidebar.tsx:87-91` · interface · ×0 files · ×0 uses

```tsx
export interface PiWorkspaceGroup
```

<a id="interface-unmountedPiWorkspaces"></a>

**`unmountedPiWorkspaces`** · `src/frontend/features/pi/usePiSidebar.tsx:94-104` · function · ×0 files · ×0 uses

```tsx
export function unmountedPiWorkspaces(rows: readonly SessionRow[], repositoryOf: (row: SessionRow) => PiRepository | undefined, mounts: readonly string[]): PiWorkspaceGroup[]
```

Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out.
