# `src/frontend/features/pi/usePiSidebar.tsx`

Resolves each Pi session to its checkout; builds the sidebar Sessions folders the pickers share.

The one place that maps a thread's `cwd` to a repository (`piSessionRepository`). It has worktree-aware handling, but only for worktrees under `<git home>/worktrees/<repo>/<branch>` (git home = the parent of the clone), matched by path, not by asking git.

Consumes:
- `GET /api/pi/repos` (PiRepository list: name, path), never worktrees, read through useResourceOnMount (reloads on every mount)
- session rows (threads only) from `useSessionRows`

Provides:
- usePiRepositories
- piSessionRepository(session, repositories): deepest repository whose path or `<git home>/worktrees/<repo>` holds the cwd
- piSessionWorktree: first folder under the worktree home, shown as a branch label
- piSessionsInside, unmountedPiWorkspaces, usePiSidebar (directoryCode, unmountedWorkspaces)
- PiStatusDot, PiSessionsDot, usePiThreadUnread

Invariants:
- A cwd under neither a repository path nor its worktree home resolves to no repository: it has no Sessions folder (unmounted workspaces drop it) and its row falls back to its own cwd
- A cwd elsewhere, e.g. a worktree in another folder, is not recognised as a worktree

Facts:
- Sessions folder of a mount lists rows whose resolved checkout lies inside the mount, forks nested under their parent
- Opening a row opens its thread directly; pin and delete act on the row's thread and show failures in the section's error line
- The backend's `/api/pi/repos` leaves out anything under `~/git/worktrees`, so a worktree is never a repository on its own here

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

- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](RepoWiki.tsx.md)
- [`src/frontend/features/pi/SessionCard.tsx`](SessionCard.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePiRepositories`](#interface-usePiRepositories) | function | ×7 | ×8 | The checkouts under `~/git` (`/api/pi/repos`), empty until read. | `src/frontend/features/pi/usePiSidebar.tsx:31-33` |
| [`piSessionRepository`](#interface-piSessionRepository) | function | ×4 | ×4 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/pi/usePiSidebar.tsx:41-49` |
| [`piSessionFolder`](#interface-piSessionFolder) | function | ×3 | ×4 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/pi/usePiSidebar.tsx:66-69` |
| [`PiStatusDot`](#interface-PiStatusDot) | function | ×1 | ×1 | The dot of `status` (`sessionStatusMark`), turning cold on screen when its cache does. | `src/frontend/features/pi/usePiSidebar.tsx:105-107` |
| [`piSessionWorktree`](#interface-piSessionWorktree) | function | ×1 | ×1 | Branch folder of a session that ran in a worktree of its own name, else null. | `src/frontend/features/pi/usePiSidebar.tsx:60-63` |
| [`piSessionsInside`](#interface-piSessionsInside) | function | ×1 | ×1 | Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. | `src/frontend/features/pi/usePiSidebar.tsx:77-79` |
| [`usePiSidebar`](#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:136-221` |
| [`usePiThreadUnread`](#interface-usePiThreadUnread) | function | ×1 | ×1 | Whether thread `threadId` changed since the user last read it; false for null. | `src/frontend/features/pi/usePiSidebar.tsx:110-112` |
| [`PiSessionsDot`](#interface-PiSessionsDot) | function | ×0 | ×0 | The most pressing dot of `statuses` (`sessionGroupMark`), e.g. on a Sessions section. | `src/frontend/features/pi/usePiSidebar.tsx:115-117` |
| [`PiWorkspaceGroup`](#interface-PiWorkspaceGroup) | interface | ×0 | ×0 |  | `src/frontend/features/pi/usePiSidebar.tsx:81-85` |
| [`unmountedPiWorkspaces`](#interface-unmountedPiWorkspaces) | function | ×0 | ×0 | Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out. | `src/frontend/features/pi/usePiSidebar.tsx:88-98` |

<a id="interface-usePiRepositories"></a>

**`usePiRepositories`** · `src/frontend/features/pi/usePiSidebar.tsx:31-33` · function · ×7 files · ×8 uses

```tsx
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git` (`/api/pi/repos`), empty until read.

<a id="interface-piSessionRepository"></a>

**`piSessionRepository`** · `src/frontend/features/pi/usePiSidebar.tsx:41-49` · function · ×4 files · ×4 uses

```tsx
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

<a id="interface-piSessionFolder"></a>

**`piSessionFolder`** · `src/frontend/features/pi/usePiSidebar.tsx:66-69` · function · ×3 files · ×4 uses

```tsx
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

<a id="interface-PiStatusDot"></a>

**`PiStatusDot`** · `src/frontend/features/pi/usePiSidebar.tsx:105-107` · function · ×1 files · ×1 uses

```tsx
export function PiStatusDot({ status }: { status: SessionStatus })
```

The dot of `status` (`sessionStatusMark`), turning cold on screen when its cache does.

<a id="interface-piSessionWorktree"></a>

**`piSessionWorktree`** · `src/frontend/features/pi/usePiSidebar.tsx:60-63` · function · ×1 files · ×1 uses

```tsx
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null
```

Branch folder of a session that ran in a worktree of its own name, else null.

<a id="interface-piSessionsInside"></a>

**`piSessionsInside`** · `src/frontend/features/pi/usePiSidebar.tsx:77-79` · function · ×1 files · ×1 uses

```tsx
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[]
```

Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it.

<a id="interface-usePiSidebar"></a>

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:136-221` · function · ×1 files · ×1 uses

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

**`usePiThreadUnread`** · `src/frontend/features/pi/usePiSidebar.tsx:110-112` · function · ×1 files · ×1 uses

```tsx
export function usePiThreadUnread(threadId: string | null): boolean
```

Whether thread `threadId` changed since the user last read it; false for null.

<a id="interface-PiSessionsDot"></a>

**`PiSessionsDot`** · `src/frontend/features/pi/usePiSidebar.tsx:115-117` · function · ×0 files · ×0 uses

```tsx
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] })
```

The most pressing dot of `statuses` (`sessionGroupMark`), e.g. on a Sessions section.

<a id="interface-PiWorkspaceGroup"></a>

**`PiWorkspaceGroup`** · `src/frontend/features/pi/usePiSidebar.tsx:81-85` · interface · ×0 files · ×0 uses

```tsx
export interface PiWorkspaceGroup
```

<a id="interface-unmountedPiWorkspaces"></a>

**`unmountedPiWorkspaces`** · `src/frontend/features/pi/usePiSidebar.tsx:88-98` · function · ×0 files · ×0 uses

```tsx
export function unmountedPiWorkspaces(rows: readonly SessionRow[], repositoryOf: (row: SessionRow) => PiRepository | undefined, mounts: readonly string[]): PiWorkspaceGroup[]
```

Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out.
