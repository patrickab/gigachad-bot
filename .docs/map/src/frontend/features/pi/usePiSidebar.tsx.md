# `src/frontend/features/pi/usePiSidebar.tsx`

The Pi sessions shown in the workspace sidebar: each repository's Sessions folder with its rows, pins and deletes, plus…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/useResource.ts`](../threads/useResource.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/resource.ts`](../../lib/resource.ts.md)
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
| [`usePiRepositories`](#interface-usePiRepositories) | function | ×4 | ×4 | The checkouts under `~/git` (`/api/pi/repos`), empty until read. | `src/frontend/features/pi/usePiSidebar.tsx:31-33` |
| [`piSessionRepository`](#interface-piSessionRepository) | function | ×2 | ×3 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/pi/usePiSidebar.tsx:41-49` |
| [`PiStatusDot`](#interface-PiStatusDot) | function | ×1 | ×1 | The dot of `status` (`piStatusMark`), turning cold on screen when its cache does. | `src/frontend/features/pi/usePiSidebar.tsx:136-138` |
| [`piSessionWorktree`](#interface-piSessionWorktree) | function | ×1 | ×1 | Branch folder of a session that ran in a worktree, else null. | `src/frontend/features/pi/usePiSidebar.tsx:52-55` |
| [`piSessionsInside`](#interface-piSessionsInside) | function | ×1 | ×1 | Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. | `src/frontend/features/pi/usePiSidebar.tsx:63-65` |
| [`usePiSidebar`](#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:172-261` |
| [`usePiThreadUnread`](#interface-usePiThreadUnread) | function | ×1 | ×1 | Whether thread `threadId` changed since the user last read it; false for null. | `src/frontend/features/pi/usePiSidebar.tsx:146-148` |
| [`PiSessionDot`](#interface-PiSessionDot) | function | ×0 | ×0 | The live dot of thread `threadId` (`piStatusMark`). | `src/frontend/features/pi/usePiSidebar.tsx:141-143` |
| [`PiSessionsDot`](#interface-PiSessionsDot) | function | ×0 | ×0 | The most pressing dot of `statuses` (`piGroupMark`), e.g. on a Sessions section. | `src/frontend/features/pi/usePiSidebar.tsx:151-153` |
| [`PiStatusMark`](#interface-PiStatusMark) | interface | ×0 | ×0 | A session's dot: its tone, whether only its ring shows, and its accessible name. | `src/frontend/features/pi/usePiSidebar.tsx:87-91` |
| [`PiWorkspaceGroup`](#interface-PiWorkspaceGroup) | interface | ×0 | ×0 |  | `src/frontend/features/pi/usePiSidebar.tsx:67-71` |
| [`piGroupMark`](#interface-piGroupMark) | function | ×0 | ×0 | The most pressing mark of `statuses` at `now`, null when none has one. | `src/frontend/features/pi/usePiSidebar.tsx:114-117` |
| [`piStatusMark`](#interface-piStatusMark) | function | ×0 | ×0 | The dot of a session's state at `now`, null while idle, read and cold. | `src/frontend/features/pi/usePiSidebar.tsx:101-108` |
| [`unmountedPiWorkspaces`](#interface-unmountedPiWorkspaces) | function | ×0 | ×0 | Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out. | `src/frontend/features/pi/usePiSidebar.tsx:74-84` |
| [`useNowUntil`](#interface-useNowUntil) | function | ×0 | ×0 | The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen. | `src/frontend/features/pi/usePiSidebar.tsx:120-129` |

<a id="interface-usePiRepositories"></a>

**`usePiRepositories`** · `src/frontend/features/pi/usePiSidebar.tsx:31-33` · function · ×4 files · ×4 uses

```tsx
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git` (`/api/pi/repos`), empty until read.

<a id="interface-piSessionRepository"></a>

**`piSessionRepository`** · `src/frontend/features/pi/usePiSidebar.tsx:41-49` · function · ×2 files · ×3 uses

```tsx
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

<a id="interface-PiStatusDot"></a>

**`PiStatusDot`** · `src/frontend/features/pi/usePiSidebar.tsx:136-138` · function · ×1 files · ×1 uses

```tsx
export function PiStatusDot({ status }: { status: SessionStatus })
```

The dot of `status` (`piStatusMark`), turning cold on screen when its cache does.

<a id="interface-piSessionWorktree"></a>

**`piSessionWorktree`** · `src/frontend/features/pi/usePiSidebar.tsx:52-55` · function · ×1 files · ×1 uses

```tsx
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null
```

Branch folder of a session that ran in a worktree, else null.

<a id="interface-piSessionsInside"></a>

**`piSessionsInside`** · `src/frontend/features/pi/usePiSidebar.tsx:63-65` · function · ×1 files · ×1 uses

```tsx
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[]
```

Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it.

<a id="interface-usePiSidebar"></a>

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:172-261` · function · ×1 files · ×1 uses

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

**`usePiThreadUnread`** · `src/frontend/features/pi/usePiSidebar.tsx:146-148` · function · ×1 files · ×1 uses

```tsx
export function usePiThreadUnread(threadId: string | null): boolean
```

Whether thread `threadId` changed since the user last read it; false for null.

<a id="interface-PiSessionDot"></a>

**`PiSessionDot`** · `src/frontend/features/pi/usePiSidebar.tsx:141-143` · function · ×0 files · ×0 uses

```tsx
export function PiSessionDot({ threadId }: { threadId: string })
```

The live dot of thread `threadId` (`piStatusMark`).

<a id="interface-PiSessionsDot"></a>

**`PiSessionsDot`** · `src/frontend/features/pi/usePiSidebar.tsx:151-153` · function · ×0 files · ×0 uses

```tsx
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] })
```

The most pressing dot of `statuses` (`piGroupMark`), e.g. on a Sessions section.

<a id="interface-PiStatusMark"></a>

**`PiStatusMark`** · `src/frontend/features/pi/usePiSidebar.tsx:87-91` · interface · ×0 files · ×0 uses

```tsx
export interface PiStatusMark
```

A session's dot: its tone, whether only its ring shows, and its accessible name.

<a id="interface-PiWorkspaceGroup"></a>

**`PiWorkspaceGroup`** · `src/frontend/features/pi/usePiSidebar.tsx:67-71` · interface · ×0 files · ×0 uses

```tsx
export interface PiWorkspaceGroup
```

<a id="interface-piGroupMark"></a>

**`piGroupMark`** · `src/frontend/features/pi/usePiSidebar.tsx:114-117` · function · ×0 files · ×0 uses

```tsx
export function piGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): PiStatusMark | null
```

The most pressing mark of `statuses` at `now`, null when none has one.

<a id="interface-piStatusMark"></a>

**`piStatusMark`** · `src/frontend/features/pi/usePiSidebar.tsx:101-108` · function · ×0 files · ×0 uses

```tsx
export function piStatusMark(status: MarkedStatus, now = Date.now()): PiStatusMark | null
```

The dot of a session's state at `now`, null while idle, read and cold.

- Waiting, running (pulsing) and failed win
- Otherwise filled means unread, hollow read; green means ready: the prompt cache is warm, so going on is cheap

<a id="interface-unmountedPiWorkspaces"></a>

**`unmountedPiWorkspaces`** · `src/frontend/features/pi/usePiSidebar.tsx:74-84` · function · ×0 files · ×0 uses

```tsx
export function unmountedPiWorkspaces(rows: readonly SessionRow[], repositoryOf: (row: SessionRow) => PiRepository | undefined, mounts: readonly string[]): PiWorkspaceGroup[]
```

Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out.

<a id="interface-useNowUntil"></a>

**`useNowUntil`** · `src/frontend/features/pi/usePiSidebar.tsx:120-129` · function · ×0 files · ×0 uses

```tsx
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen.
