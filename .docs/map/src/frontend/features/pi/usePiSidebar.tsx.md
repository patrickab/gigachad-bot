# `src/frontend/features/pi/usePiSidebar.tsx`

Resolves each Pi session to its checkout; builds the sidebar Sessions folders the pickers share.

The one place that maps a thread's `cwd` to a repository (`piSessionRepository`). It has worktree-aware handling, but only for worktrees under `<git home>/worktrees/<repo>/<branch>` (git home = the parent of the clone), matched by path, not by asking git.

Consumes:
- `GET /api/pi/repos` (PiRepository list: name, path), never worktrees
- session rows from `useSessionRows`

Provides:
- usePiRepositories
- piSessionRepository(session, repositories): deepest repository whose path or `<git home>/worktrees/<repo>` holds the cwd
- piSessionWorktree: first folder under the worktree home, shown as a branch label
- piSessionsInside, unmountedPiWorkspaces, usePiSidebar (directoryCode, unmountedWorkspaces)
- PiStatusDot, PiSessionDot, PiSessionsDot, usePiThreadUnread

Invariants:
- A cwd under neither a repository path nor its worktree home resolves to no repository: it has no Sessions folder (unmounted workspaces drop it) and its row falls back to its own cwd
- A cwd elsewhere, e.g. a worktree in another folder, is not recognised as a worktree

Facts:
- Sessions folder of a mount lists rows whose resolved checkout lies inside the mount, forks nested under their parent
- The backend's `/api/pi/repos` leaves out anything under `~/git/worktrees`, so a worktree is never a repository on its own here

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/useResource.ts`](../threads/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](RepoWiki.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePiRepositories`](#interface-usePiRepositories) | function | ×5 | ×5 | The checkouts under `~/git` (`/api/pi/repos`), empty until read. | `src/frontend/features/pi/usePiSidebar.tsx:32-34` |
| [`piSessionRepository`](#interface-piSessionRepository) | function | ×3 | ×4 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/pi/usePiSidebar.tsx:42-50` |
| [`PiStatusDot`](#interface-PiStatusDot) | function | ×1 | ×1 | The dot of `status` (`sessionStatusMark`), turning cold on screen when its cache does. | `src/frontend/features/pi/usePiSidebar.tsx:92-94` |
| [`piSessionWorktree`](#interface-piSessionWorktree) | function | ×1 | ×1 | Branch folder of a session that ran in a worktree, else null. | `src/frontend/features/pi/usePiSidebar.tsx:53-56` |
| [`piSessionsInside`](#interface-piSessionsInside) | function | ×1 | ×1 | Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. | `src/frontend/features/pi/usePiSidebar.tsx:64-66` |
| [`usePiSidebar`](#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:128-217` |
| [`usePiThreadUnread`](#interface-usePiThreadUnread) | function | ×1 | ×1 | Whether thread `threadId` changed since the user last read it; false for null. | `src/frontend/features/pi/usePiSidebar.tsx:102-104` |
| [`PiSessionDot`](#interface-PiSessionDot) | function | ×0 | ×0 | The live dot of thread `threadId` (`sessionStatusMark`). | `src/frontend/features/pi/usePiSidebar.tsx:97-99` |
| [`PiSessionsDot`](#interface-PiSessionsDot) | function | ×0 | ×0 | The most pressing dot of `statuses` (`sessionGroupMark`), e.g. on a Sessions section. | `src/frontend/features/pi/usePiSidebar.tsx:107-109` |
| [`PiWorkspaceGroup`](#interface-PiWorkspaceGroup) | interface | ×0 | ×0 |  | `src/frontend/features/pi/usePiSidebar.tsx:68-72` |
| [`unmountedPiWorkspaces`](#interface-unmountedPiWorkspaces) | function | ×0 | ×0 | Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out. | `src/frontend/features/pi/usePiSidebar.tsx:75-85` |

<a id="interface-usePiRepositories"></a>

**`usePiRepositories`** · `src/frontend/features/pi/usePiSidebar.tsx:32-34` · function · ×5 files · ×5 uses

```tsx
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git` (`/api/pi/repos`), empty until read.

<a id="interface-piSessionRepository"></a>

**`piSessionRepository`** · `src/frontend/features/pi/usePiSidebar.tsx:42-50` · function · ×3 files · ×4 uses

```tsx
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

<a id="interface-PiStatusDot"></a>

**`PiStatusDot`** · `src/frontend/features/pi/usePiSidebar.tsx:92-94` · function · ×1 files · ×1 uses

```tsx
export function PiStatusDot({ status }: { status: SessionStatus })
```

The dot of `status` (`sessionStatusMark`), turning cold on screen when its cache does.

<a id="interface-piSessionWorktree"></a>

**`piSessionWorktree`** · `src/frontend/features/pi/usePiSidebar.tsx:53-56` · function · ×1 files · ×1 uses

```tsx
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null
```

Branch folder of a session that ran in a worktree, else null.

<a id="interface-piSessionsInside"></a>

**`piSessionsInside`** · `src/frontend/features/pi/usePiSidebar.tsx:64-66` · function · ×1 files · ×1 uses

```tsx
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[]
```

Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it.

<a id="interface-usePiSidebar"></a>

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:128-217` · function · ×1 files · ×1 uses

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

**`usePiThreadUnread`** · `src/frontend/features/pi/usePiSidebar.tsx:102-104` · function · ×1 files · ×1 uses

```tsx
export function usePiThreadUnread(threadId: string | null): boolean
```

Whether thread `threadId` changed since the user last read it; false for null.

<a id="interface-PiSessionDot"></a>

**`PiSessionDot`** · `src/frontend/features/pi/usePiSidebar.tsx:97-99` · function · ×0 files · ×0 uses

```tsx
export function PiSessionDot({ threadId }: { threadId: string })
```

The live dot of thread `threadId` (`sessionStatusMark`).

<a id="interface-PiSessionsDot"></a>

**`PiSessionsDot`** · `src/frontend/features/pi/usePiSidebar.tsx:107-109` · function · ×0 files · ×0 uses

```tsx
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] })
```

The most pressing dot of `statuses` (`sessionGroupMark`), e.g. on a Sessions section.

<a id="interface-PiWorkspaceGroup"></a>

**`PiWorkspaceGroup`** · `src/frontend/features/pi/usePiSidebar.tsx:68-72` · interface · ×0 files · ×0 uses

```tsx
export interface PiWorkspaceGroup
```

<a id="interface-unmountedPiWorkspaces"></a>

**`unmountedPiWorkspaces`** · `src/frontend/features/pi/usePiSidebar.tsx:75-85` · function · ×0 files · ×0 uses

```tsx
export function unmountedPiWorkspaces(rows: readonly SessionRow[], repositoryOf: (row: SessionRow) => PiRepository | undefined, mounts: readonly string[]): PiWorkspaceGroup[]
```

Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out.
